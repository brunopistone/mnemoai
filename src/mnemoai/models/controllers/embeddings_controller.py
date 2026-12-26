import hashlib
import json
import time
from typing import TYPE_CHECKING, Any, List, Optional, cast

import numpy as np

from mnemoai.models.controllers.base_model_controller import BaseModelController
from mnemoai.models.provider_params import DEFAULT_OLLAMA_NUM_BATCH, extra_params
from mnemoai.models.providers import gemini, nebius
from mnemoai.utils.config import config
from mnemoai.utils.logger import logger
from mnemoai.utils.tokenization import count_tokens

# Conservative token ceiling when the embed model's context can't be resolved.
# Fits common embedding models (OpenAI text-embedding-3 ~8191, Bedrock Titan v2
# 8192, nomic/qwen3 ≥ 8192); a smaller-context model just truncates a bit early.
_DEFAULT_EMBED_TOKEN_LIMIT = 8192

# Floor for the adaptive shrink: never truncate an embed input below this many
# tokens (every real embedding model handles at least this much; going lower
# would mangle the text more than it helps).
_MIN_EMBED_TOKEN_LIMIT = 256

# Substrings that mark an "input too big" embed failure — retrying the IDENTICAL
# input can't help, but a SHORTER input can, so on these we shrink-and-retry
# (adaptive) rather than resend or spam retries. Kept provider-agnostic AND
# runner-agnostic: besides the explicit "context/too long" phrasings, an Ollama/
# llama.cpp embedding runner rejects an over-length batch by dropping the socket
# — surfacing as a bare "EOF" / "status code: 400" / connection error with no
# helpful text — so those count as probable-overflow too. Shrinking can recover
# an oversized input; retries of the identical input cannot.
_OVERFLOW_ERROR_MARKERS = (
    "context length",
    "context window",
    "input length exceeds",
    "maximum context",
    "too large",
    "too long",
    "eof",
    "status code: 400",
    "broken pipe",
    "connection reset",
    "connection aborted",
)

# Learned per-(provider, model, host) embedding token limit, discovered at
# runtime by the adaptive shrink: the largest budget observed to succeed / the
# budget we shrank to after a failure. Shared across controller instances so the
# limit is learned ONCE per process, not re-discovered on every new controller.
_LEARNED_EMBED_LIMITS: dict = {}


if TYPE_CHECKING:
    from litellm.types.utils import EmbeddingResponse


class EmbeddingsController(BaseModelController):
    """Controller for embedding model operations across different providers.

    Inherits the provider dispatch table only, not ``_init_model_config``: the
    embedding config lives at ``RAG.EMBED_MODEL_ID``, is injectable for tests,
    uses its own attribute names, and tolerates a missing NAME/TYPE (the other
    controllers require them), so the shared reads don't apply.
    """

    PROVIDERS = (
        "ollama",
        "bedrock",
        "openai",
        "sagemaker",
        "litellm",
        "mlx",
        "nebius",
        "gemini",
    )
    PROVIDER_METHOD_TEMPLATE = "_embed_{provider}"
    PROVIDER_LABEL = "embedding model"

    def __init__(self, embed_model_config: dict | None = None) -> None:
        self.embed_model_config = embed_model_config or config.get("RAG", {}).get(
            "EMBED_MODEL_ID", {}
        )
        self.embed_model_type = self.embed_model_config.get("TYPE", "ollama")
        self.embed_model_name = self.embed_model_config.get("NAME", "mxbai-embed-large")
        if self.embed_model_type == "gemini":
            self.embed_model_name = self.embed_model_config.get(
                "NAME", gemini.DEFAULT_EMBED_MODEL
            ).removeprefix("models/")
        self.num_batch = self.embed_model_config.get("NUM_BATCH")
        if self.embed_model_type == "ollama":
            if self.num_batch is None:
                self.num_batch = DEFAULT_OLLAMA_NUM_BATCH
            if type(self.num_batch) is not int or self.num_batch <= 0:
                raise ValueError("NUM_BATCH must be a positive integer")
        self.region = self.embed_model_config.get("REGION", "us-east-1")
        # Optional OpenAI-compatible connection (API_BASE, alias ENDPOINT_URL, +
        # API_KEY) so a local server can serve embeddings.
        self.api_base = self.embed_model_config.get(
            "API_BASE"
        ) or self.embed_model_config.get("ENDPOINT_URL")
        self.api_key = self.embed_model_config.get("API_KEY")
        if self.embed_model_type == "nebius":
            self.api_base = nebius.base_url(self.embed_model_config)

        # ``DIMENSION`` has two roles: (1) the empty-result shape
        # (always), and (2) the REQUESTED output size for providers that support a
        # configurable embedding dimension (Cohere v4 → ``output_dimension``,
        # Titan v2 → ``dimensions``). ``_configured_dim`` is the user's explicit
        # value (or None); we only send it to the provider when explicitly set, so
        # a model without a resize knob isn't forced to one. ``self.dim`` always
        # has a concrete value for the empty shape (explicit → known-model
        # lookup → 1024).
        model_dims = {
            "mxbai-embed-large": 1024,
            "nomic-embed-text": 768,
            "all-minilm": 384,
            "qwen3-embedding": 1024,
            "qwen3-embedding:0.6b": 1024,
        }
        if self.embed_model_type == "gemini":
            model_dims.update(
                {"gemini-embedding-001": 3072, "gemini-embedding-2": 3072}
            )
        cfg_dim = self.embed_model_config.get("DIMENSION")
        self._configured_dim = int(cfg_dim) if cfg_dim is not None else None
        if self._configured_dim is not None:
            self.dim = self._configured_dim
        else:
            self.dim = model_dims.get(self.embed_model_name, 1024)

        embeddings_config = config.get("RAG", {}).get("EMBEDDINGS", {})
        # Legacy FALLBACK_ENABLED / FALLBACK_TYPE remain accepted config keys,
        # but are deliberately inert: provider failures must never invent data.
        self.cache_enabled = embeddings_config.get("CACHE_ENABLED", True)
        self.cache_size = embeddings_config.get("CACHE_SIZE", 1000)
        # Cap per-text input as defensive hygiene against a genuinely huge text
        # OOM-ing the embed runner. The model-specific /params value overrides
        # the legacy RAG.EMBEDDINGS setting; 0 disables only the character cap.
        # Generous — transient runner EOFs are handled by retry below.
        cfg_chars = self.embed_model_config.get("MAX_INPUT_CHARS")
        self.max_input_chars = int(
            cfg_chars
            if cfg_chars is not None
            else embeddings_config.get("MAX_INPUT_CHARS", 200000)
        )
        # Token cap: the real guard against overflowing the embed model's context
        # (chars alone can't bound tokens). Provider-agnostic — applied in the
        # shared truncate before dispatch. Explicit MAX_INPUT_TOKENS config wins;
        # else a conservative default that the adaptive shrink lowers at runtime
        # to the model's REAL limit the first time an over-length input is
        # rejected (we don't trust a model's reported generation context — an
        # embed runner often accepts far less than the model advertises).
        cfg_tokens = self.embed_model_config.get("MAX_INPUT_TOKENS")
        self._max_input_tokens: Optional[int] = (
            int(cfg_tokens) if cfg_tokens is not None else None
        )
        self._token_limit_resolved = self._max_input_tokens is not None
        # Retry a transient embed-runner failure before raising.
        self._embed_retries = int(embeddings_config.get("RETRIES", 3))
        self._embed_retry_delay = float(embeddings_config.get("RETRY_DELAY", 0.5))
        self._embedding_cache = {}  # {cache_key: embedding_vector}
        self._cache_order = []  # LRU tracking

        if self.cache_enabled:
            logger.debug(f"Embedding cache enabled with max size: {self.cache_size}")

        self._runtime_dim: Optional[int] = None  # cached real dimension (probed)

    def runtime_dimension(self) -> Optional[int]:
        """The ACTUAL embedding dimension this model produces, cached.

        When ``DIMENSION`` is configured we trust it (no call). Otherwise we make
        ONE real embed call and measure the vector length — the only reliable way,
        since a model's advertised size can differ from what it returns (and some
        providers resize). A failed probe raises; an unverified dimension must
        never be stamped into a persisted model fingerprint."""
        if self._runtime_dim is not None:
            return self._runtime_dim
        if self._configured_dim is not None:
            self._runtime_dim = self._configured_dim
            return self._runtime_dim
        vec = self.embed(["dimension probe"])
        if vec.ndim != 2 or not vec.shape[0] or not vec.shape[1]:
            raise ValueError("Embedding dimension probe returned no vector")
        self._runtime_dim = int(vec.shape[1])
        return self._runtime_dim

    def fingerprint(self) -> str:
        """A stable identity for (provider, model, endpoint, dimension) — the key
        an episodic store records so it can detect an embedding-model change.

        Includes the DIMENSION so a resize also triggers migration; includes the
        endpoint so the same model name served by different backends is
        distinguished. Crucially it keys on the MODEL, not just the dimension: two
        different 1024-dim models (e.g. Ollama qwen3-embedding vs Cohere v4 @1024)
        produce incompatible vectors that a dimension-only check would miss."""
        return "|".join(
            [
                str(self.embed_model_type),
                str(self.embed_model_name),
                str(self.api_base or ""),
                str(self.embed_model_config.get("HOST", "")),
                str(self.embed_model_config.get("PORT", "")),
                str(self.runtime_dimension()),
            ]
        )

    def _learned_key(self) -> str:
        """Cache key for the runtime-learned embed token limit (per provider+model
        +endpoint, since the same model name can be served by runners with
        different real limits)."""
        return "|".join(
            [
                str(self.embed_model_type),
                str(self.embed_model_name),
                str(self.api_base or ""),
                str(self.embed_model_config.get("HOST", "")),
                str(self.embed_model_config.get("PORT", "")),
            ]
        )

    def _resolve_token_limit(self) -> Optional[int]:
        """The per-text token ceiling, resolved once and cached.

        Order: a runtime-**learned** limit (discovered by the adaptive shrink when
        a real embed call rejected an over-length input) → explicit
        ``MAX_INPUT_TOKENS`` config → a conservative default. NOTE we deliberately
        do NOT trust a model's reported *generation* context here: a model can
        advertise 32k while its embedding runner EOFs at a few thousand tokens
        (the reported number is the base-model context, not the embedder's), so a
        probe would over-cap and skip truncation. The learned limit is the only
        model-specific number we trust — and it's provider-agnostic (any runner
        that rejects over-length input teaches us its real limit by failing once).
        """
        if self._token_limit_resolved:
            return self._max_input_tokens

        learned = _LEARNED_EMBED_LIMITS.get(self._learned_key())
        limit = learned or _DEFAULT_EMBED_TOKEN_LIMIT

        self._max_input_tokens = limit
        self._token_limit_resolved = True
        logger.debug(
            "Embed token limit resolved to %d%s",
            limit,
            " (learned)" if learned else " (default)",
        )
        return limit

    def _lower_learned_limit(self, new_limit: int) -> None:
        """Record a smaller working/ceiling embed token limit, learned from a
        failure, so future inputs truncate proactively instead of failing again.
        Shrinks the process-wide cache and this instance's active cap."""
        new_limit = max(_MIN_EMBED_TOKEN_LIMIT, int(new_limit))
        key = self._learned_key()
        current = _LEARNED_EMBED_LIMITS.get(key)
        if current is None or new_limit < current:
            _LEARNED_EMBED_LIMITS[key] = new_limit
        self._max_input_tokens = _LEARNED_EMBED_LIMITS[key]
        self._token_limit_resolved = True

    def _truncate(self, text: str) -> str:
        """Cap a text so it can't overrun the embed model's context (all providers).

        Two guards: a token cap (the real limit — resolved from config/model/default)
        and the coarse char cap (cheap hygiene, ``MAX_INPUT_CHARS``, 0 disables).
        Warns once per oversized text."""
        # Token cap first — it's the guard that actually matches the model.
        limit = self._resolve_token_limit()
        if limit and count_tokens(text) > limit:
            # Trim by chars proportionally to the token overage, then verify.
            approx_chars = max(1, int(len(text) * limit / max(1, count_tokens(text))))
            trimmed = text[:approx_chars]
            while count_tokens(trimmed) > limit and len(trimmed) > 1:
                trimmed = trimmed[: int(len(trimmed) * 0.9)]
            logger.debug(
                "Embed input ~%d tokens > limit %d; truncating to fit the model context.",
                count_tokens(text),
                limit,
            )
            text = trimmed

        if self.max_input_chars and len(text) > self.max_input_chars:
            logger.debug(
                "Embed input %d chars > cap %d; truncating.",
                len(text),
                self.max_input_chars,
            )
            return text[: self.max_input_chars]
        return text

    @staticmethod
    def _is_overflow_error(exc: Exception) -> bool:
        """True if the error means the input was too big for the model context
        (deterministic — not worth retrying the identical input)."""
        msg = str(exc).lower()
        return any(marker in msg for marker in _OVERFLOW_ERROR_MARKERS)

    def _cache_key(self, text: str) -> str:
        """MD5 cache key for a text."""
        return hashlib.md5(text.encode()).hexdigest()

    def _update_cache(self, text: str, embedding: np.ndarray) -> None:
        """Add an embedding to the cache with LRU eviction."""
        key = self._cache_key(text)
        self._embedding_cache[key] = embedding

        if key in self._cache_order:
            self._cache_order.remove(key)
        self._cache_order.append(key)

        while len(self._embedding_cache) > self.cache_size:
            oldest_key = self._cache_order.pop(0)
            if oldest_key in self._embedding_cache:
                del self._embedding_cache[oldest_key]

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts via the configured provider (with optional caching);
        returns an ``(n, dim)`` array."""
        logger.debug(
            f"Embedding {len(texts)} texts using {self.embed_model_type} model '{self.embed_model_name}'"
        )
        if not texts:
            logger.warning("Empty text list provided to embed()")
            return np.array([], dtype=np.float32).reshape(0, self.dim or 768)

        texts = [self._truncate(t) for t in texts]

        if not self.cache_enabled:
            return self._embed_uncached(texts)

        cached_embeddings = []
        uncached_texts = []
        uncached_indices = []

        for i, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self._embedding_cache:
                cached_embeddings.append((i, self._embedding_cache[key]))
                if key in self._cache_order:
                    self._cache_order.remove(key)
                    self._cache_order.append(key)
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)

        if cached_embeddings:
            logger.debug(f"Cache hit: {len(cached_embeddings)}/{len(texts)} embeddings")

        if not uncached_texts:
            return np.vstack([emb for _, emb in sorted(cached_embeddings)])

        new_embeddings = self._embed_uncached(uncached_texts)
        for text, embedding in zip(uncached_texts, new_embeddings):
            self._update_cache(text, embedding)

        # Reassemble in original order.
        results = dict(cached_embeddings)
        for i, idx in enumerate(uncached_indices):
            results[idx] = new_embeddings[i]

        return np.vstack([results[i] for i in range(len(texts))])

    def _embed_uncached(self, texts: List[str]) -> np.ndarray:
        """Embed ``texts`` with a provider-agnostic retry / shrink loop.

        This is the single place ALL providers go through, so the recovery
        behavior is identical for every model:

        1. Truncate each text to the current token limit (learned or default).
        2. Call the raw provider embed once.
        3. On an **overflow-type** failure (input too big — including a bare
           runner ``EOF``/400 with no message, which llama.cpp uses to reject an
           over-length batch): HALVE the token limit, remember it (so future
           inputs truncate proactively), re-truncate, and retry. This discovers
           any model's real embedding limit at runtime — no per-model table — so
           it works for every provider and model, exactly the requirement.
        4. On a **transient** failure (a genuine hiccup — first call after a
           (re)load, momentary socket error on normal-size input): brief backoff
           and retry the same input.
        5. After exhausting the budget, raise without returning or caching data.

        Retry logging is DEBUG (expected, self-healing). The caller reports the
        final failure or a read-only degradation, so a normal recovery is silent.
        """
        attempts = max(1, self._embed_retries)
        last_exc = None
        for attempt in range(attempts):
            capped = [self._truncate(t) for t in texts]
            try:
                emb = self._embed_raw(capped)
                # Success: this size works — remember it as a safe ceiling so a
                # later bigger input truncates to it proactively.
                if self._max_input_tokens:
                    _LEARNED_EMBED_LIMITS.setdefault(
                        self._learned_key(), self._max_input_tokens
                    )
                return emb
            except Exception as e:
                last_exc = e
                is_last = attempt == attempts - 1
                if self._is_overflow_error(e):
                    # Input too big for this runner (or a bare EOF/400 that almost
                    # always means that). Shrink the limit and retry a smaller
                    # input — this is how we learn the model's real ceiling.
                    prev = self._max_input_tokens or _DEFAULT_EMBED_TOKEN_LIMIT
                    if prev > _MIN_EMBED_TOKEN_LIMIT and not is_last:
                        self._lower_learned_limit(prev // 2)
                        logger.debug(
                            "Embed rejected input (%s); shrinking token limit to "
                            "%d and retrying.",
                            type(e).__name__,
                            self._max_input_tokens,
                        )
                        continue
                    # Can't shrink further (already at floor) or out of attempts.
                    break
                if not is_last:
                    logger.debug(
                        "Embed attempt %d/%d failed (%s); retrying",
                        attempt + 1,
                        attempts,
                        type(e).__name__,
                    )
                    time.sleep(self._embed_retry_delay * (attempt + 1))
        # Synthetic vectors are not in the provider's embedding space. Never
        # cache or persist them under the real model's fingerprint.
        raise RuntimeError(
            f"Embedding failed after {attempts} attempts; no vectors were stored."
        ) from last_exc

    def _embed_raw(self, texts: List[str]) -> np.ndarray:
        """One provider embed attempt with NO retry — raises on failure.

        The generic loop in :meth:`_embed_uncached` owns recovery, so each
        provider method just makes the call and lets exceptions propagate."""
        vectors = self._dispatch_provider(self.embed_model_type, texts)
        if not isinstance(vectors, np.ndarray):
            raise TypeError("Embedding provider must return a NumPy array")
        return vectors

    def _embed_ollama(self, texts: List[str]) -> np.ndarray:
        """One Ollama embed call at the configured HOST/PORT; raises on failure.

        Recovery (retry/shrink) is handled generically by the caller."""
        import ollama

        # Honor HOST/PORT instead of letting bare ollama.embed() fall back to
        # $OLLAMA_HOST (which could hijack the call to a different server).
        host = "http://{}:{}".format(
            self.embed_model_config.get("HOST", "localhost"),
            self.embed_model_config.get("PORT", 11434),
        )
        client = ollama.Client(host=host)
        # truncate=True asks the runner to clamp to context as a backstop; inputs
        # are already token-capped in _truncate (some runners honor this, some
        # EOF instead — the caller's shrink loop covers the latter).
        resp = client.embed(
            model=self.embed_model_name,
            input=texts,
            truncate=True,
            options={"num_batch": self.num_batch},
        )
        emb = self._extract_embeddings_from_response(resp)
        return np.array(emb, dtype=np.float32)

    def _embed_bedrock(self, texts: List[str]) -> np.ndarray:
        """One AWS Bedrock embed call; raises on failure (caller handles recovery).

        Bedrock embedding models have NO shared request/response schema — each
        provider family differs — so this dispatches on the model id (all schemas
        verified live against Bedrock). A wrong schema surfaces as
        ``ValidationException: Malformed request``, which is what broke a
        non-Titan embed model before this dispatch existed:

          - **Cohere** (``cohere.embed-*`` incl. ``embed-v4``): batched —
            ``{"texts":[…], "input_type":"search_document",
            "embedding_types":["float"]}`` → ``{"embeddings":{"float":[[…],…]}}``.
          - **Amazon Nova Multimodal** (``…nova-…multimodal-embed…``): per-text —
            ``{"taskType":"SINGLE_EMBEDDING","singleEmbeddingParams":{…,"text":
            {"truncationMode":"END","value":text}}}`` →
            ``{"embeddings":[{"embeddingType":"TEXT","embedding":[…]}]}``.
          - **Amazon Titan** (``amazon.titan-embed-*``) and anything else: per-text
            ``{"inputText":text}`` → ``{"embedding":[…]}`` (the widest default).
        """
        import boto3

        client = boto3.client("bedrock-runtime", region_name=self.region)
        name = (self.embed_model_name or "").lower()

        # --- Cohere: one batched call for all texts ---
        if "cohere.embed" in name or ".cohere.embed" in name:
            body = {
                "texts": list(texts),
                "input_type": "search_document",
                "embedding_types": ["float"],
            }
            # Cohere v4 supports a configurable output size via `output_dimension`
            # (default 1536; also 1024/256). Only sent when the user set DIMENSION,
            # so the returned vectors match the configured/collection dimension.
            if self._configured_dim is not None:
                body["output_dimension"] = self._configured_dim
            result = self._bedrock_invoke_json(client, body)
            emb = result.get("embeddings", {})
            # v3/v4 nest under "float"; tolerate an older flat list too.
            vectors = emb.get("float", emb) if isinstance(emb, dict) else emb
            return np.array(vectors, dtype=np.float32)

        # --- Amazon Nova Multimodal: per-text task-shaped request ---
        if "nova" in name and "multimodal-embed" in name:
            vectors = []
            for text in texts:
                body = {
                    "taskType": "SINGLE_EMBEDDING",
                    "singleEmbeddingParams": {
                        "embeddingPurpose": "GENERIC_INDEX",
                        "text": {"truncationMode": "END", "value": text},
                    },
                }
                result = self._bedrock_invoke_json(client, body)
                items = result.get("embeddings", [])
                # Each item: {"embeddingType": "TEXT", "embedding": [...]}.
                vectors.append(items[0].get("embedding", []) if items else [])
            return np.array(vectors, dtype=np.float32)

        # --- Amazon Titan (and default): one text per request ---
        # Titan v2 supports a configurable output size via `dimensions` (default
        # 1024; also 512/256); only sent when DIMENSION is set. Titan v1/g1 ignore
        # it, but they're per-text with the same {"inputText"} schema either way.
        titan_extra = {}
        if self._configured_dim is not None and "titan-embed-text-v2" in name:
            titan_extra["dimensions"] = self._configured_dim
        embeddings = []
        for text in texts:
            result = self._bedrock_invoke_json(
                client, {"inputText": text, **titan_extra}
            )
            embeddings.append(result.get("embedding", []))
        return np.array(embeddings, dtype=np.float32)

    def _bedrock_invoke_json(self, client, body: dict) -> dict:
        """Invoke a Bedrock model with a JSON body and parse the JSON response."""
        response = client.invoke_model(
            modelId=self.embed_model_name, body=json.dumps(body)
        )
        return json.loads(response["body"].read())

    def _embed_gemini(self, texts: List[str]) -> np.ndarray:
        values = gemini.embeddings(
            self.embed_model_config,
            texts,
            self._configured_dim,
            float((config.get("LLM", {}) or {}).get("REQUEST_TIMEOUT", 600)),
        )
        return np.asarray(values, dtype=np.float32)

    def _embed_nebius(self, texts: List[str]) -> np.ndarray:
        """Create real Nebius embeddings; generic retry/outage handling stays above."""
        kwargs = {
            "model": self.embed_model_name,
            "input": texts,
            "encoding_format": "float",
        }
        if self._configured_dim is not None:
            kwargs["dimensions"] = self._configured_dim
        extra = extra_params(self.embed_model_config)
        if extra:
            kwargs["extra_body"] = extra
        from openai import OpenAI

        with OpenAI(
            base_url=self.api_base,
            api_key=nebius.api_key(self.embed_model_config),
            max_retries=0,
            timeout=float((config.get("LLM", {}) or {}).get("REQUEST_TIMEOUT", 600)),
        ) as client:
            client.organization = None
            client.project = None
            response = client.embeddings.create(**kwargs)
        return np.asarray(
            [
                item.embedding
                for item in sorted(response.data, key=lambda item: item.index)
            ],
            dtype=np.float32,
        )

    def _embed_openai(self, texts: List[str]) -> np.ndarray:
        """One OpenAI / OpenAI-compatible embed call; raises on failure.

        Honors ``API_BASE`` (alias ``ENDPOINT_URL``) + ``API_KEY`` for a local
        server; falls back to the OpenAI API (``OPENAI_API_KEY``). Recovery is
        handled by the generic caller."""
        client_kwargs = {}
        if self.api_base:
            client_kwargs["base_url"] = self.api_base
        if self.api_key:
            client_kwargs["api_key"] = self.api_key
        elif self.api_base:
            # Local servers ignore auth; placeholder key so the client builds.
            client_kwargs["api_key"] = "sk-local"
        from openai import OpenAI

        client = OpenAI(**client_kwargs)
        response = client.embeddings.create(model=self.embed_model_name, input=texts)
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings, dtype=np.float32)

    def _embed_mlx(self, texts: List[str]) -> np.ndarray:
        """One embed call against a local MLX server; raises on failure.

        Its ``/v1/embeddings`` surface is OpenAI-shaped, so this reuses the same
        client. Connection is ``HOST``/``PORT`` (default ``127.0.0.1:8000``) so no
        one has to hand-write the ``/v1`` suffix; ``API_BASE`` still wins when set.
        ``KEEP_ALIVE`` rides in ``extra_body`` — the server reads it as how long to
        keep the embedding worker resident after the call. Recovery is handled by
        the generic caller."""
        base_url = self.api_base
        if not base_url:
            host = self.embed_model_config.get("HOST", "127.0.0.1")
            port = self.embed_model_config.get("PORT", 8000)
            base_url = f"http://{host}:{port}/v1"
        # The server ignores auth; a placeholder key keeps OPENAI_API_KEY from
        # the environment out of the picture.
        from openai import OpenAI

        client = OpenAI(base_url=base_url, api_key=self.api_key or "sk-local")

        kwargs = {"model": self.embed_model_name, "input": texts}
        keep_alive = self.embed_model_config.get("KEEP_ALIVE")
        if keep_alive is not None:
            kwargs["extra_body"] = {"keep_alive": keep_alive}

        response = client.embeddings.create(**kwargs)
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings, dtype=np.float32)

    def _embed_sagemaker(self, texts: List[str]) -> np.ndarray:
        """One AWS SageMaker embed call; raises on failure (caller handles recovery)."""
        import boto3

        client = boto3.client("sagemaker-runtime", region_name=self.region)
        response = client.invoke_endpoint(
            EndpointName=self.embed_model_name,
            ContentType="application/json",
            Body=json.dumps({"inputs": texts}),
        )
        result = json.loads(response["Body"].read())
        embeddings = result.get("embeddings", result)
        return np.array(embeddings, dtype=np.float32)

    def _embed_litellm(self, texts: List[str]) -> np.ndarray:
        """One LiteLLM embed call (OpenAI-shaped response); raises on failure.

        API_BASE/API_KEY optional, else the provider's own env vars. Recovery is
        handled by the generic caller."""
        from litellm import embedding as litellm_embedding

        kwargs = {"model": self.embed_model_name, "input": texts}
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key

        # The synchronous API returns a response when aembedding is omitted.
        response = cast("EmbeddingResponse", litellm_embedding(**kwargs))
        # response.data is ordered by input index; sort defensively.
        items = sorted(response.data, key=lambda d: d.get("index", 0))
        embeddings = [item["embedding"] for item in items]
        return np.array(embeddings, dtype=np.float32)

    def _extract_embeddings_from_response(self, resp: Any) -> List[List[float]]:
        """Extract embedding vectors from an Ollama response (dict or object)."""
        if isinstance(resp, dict):
            if "embeddings" in resp:
                return resp["embeddings"]
            elif "embedding" in resp:
                emb = resp["embedding"]
                return [emb] if isinstance(emb[0], (int, float)) else emb

        if hasattr(resp, "embeddings"):
            raw = getattr(resp, "embeddings")
            if isinstance(raw, list):
                return raw
        elif hasattr(resp, "embedding"):
            raw = getattr(resp, "embedding")
            if isinstance(raw, list):
                return [raw] if isinstance(raw[0], (int, float)) else raw

        raise ValueError(f"Failed to extract embeddings from response: {type(resp)}")
