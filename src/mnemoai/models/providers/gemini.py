"""Google AI Studio credentials and the Gemini Developer API."""

import os
from pathlib import Path
from urllib.parse import quote

import httpx

ORIGIN = "https://generativelanguage.googleapis.com"
MODELS_URL = f"{ORIGIN}/v1beta/models"
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBED_MODEL = "gemini-embedding-2"


def api_key(settings: dict) -> str:
    """An explicit key or key file belongs to this model's connection."""
    key = settings.get("API_KEY")
    if settings.get("API_KEY_FILE"):
        try:
            key = (
                Path(settings["API_KEY_FILE"]).expanduser().read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, TypeError) as exc:
            raise ValueError("Could not read the Gemini API_KEY_FILE.") from exc
    elif not key:
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not isinstance(key, str) or len(key.split()) != 1:
        raise ValueError(
            "Set GEMINI_API_KEY, GOOGLE_API_KEY, API_KEY_FILE, or API_KEY for Gemini."
        )
    return key.strip()


def model_resource(name: str) -> str:
    return "models/" + name.removeprefix("models/")


def model_url(name: str) -> str:
    return MODELS_URL + "/" + quote(name.removeprefix("models/"), safe="")


def build_model(
    settings, params, *, streaming=False, callbacks=None, timeout: float = 600
):
    from pydantic import SecretStr

    from mnemoai.models.chat_models.chat_gemini import ChatGemini
    from mnemoai.models.provider_params import extra_params

    extra = extra_params(settings)
    native = {"include_thoughts": bool(settings.get("REASONING")), **params}
    for key in ("thinking_budget", "reasoning_effort", "thinking_level", "include_thoughts"):
        if key in extra:
            # thinking_level is the SDK alias for reasoning_effort.
            native["reasoning_effort" if key == "thinking_level" else key] = extra.pop(key)
    return ChatGemini(
        model=settings["NAME"].removeprefix("models/"),
        api_key=SecretStr(api_key(settings)),
        vertexai=False,
        client_options=ORIGIN,
        api_version="v1beta",
        use_interactions_api=False,
        disable_streaming=not streaming,
        callbacks=callbacks,
        request_timeout=timeout,
        retries=1,  # The Google SDK counts the initial attempt.
        model_kwargs=extra,
        **native,
    )


def embeddings(settings, texts, dimension, timeout):
    """Keep one vector per input, including for multimodal embedding models."""
    name = settings.get("NAME") or DEFAULT_EMBED_MODEL
    from mnemoai.models.provider_params import extra_params

    options = extra_params(settings)
    vectors = []
    with httpx.Client(
        headers={"x-goog-api-key": api_key(settings)}, timeout=timeout
    ) as client:
        for start in range(0, len(texts), 100):
            batch = texts[start : start + 100]
            requests = [
                {
                    **options,
                    "model": model_resource(name),
                    "content": {"parts": [{"text": text}]},
                }
                for text in batch
            ]
            if dimension is not None:
                for request in requests:
                    request["outputDimensionality"] = dimension
            response = client.post(
                model_url(name) + ":batchEmbedContents", json={"requests": requests}
            )
            response.raise_for_status()
            rows = response.json()["embeddings"]
            if len(rows) != len(batch):
                raise ValueError(
                    "Gemini returned a different number of embeddings than inputs."
                )
            for row in rows:
                values = row["values"]
                if not values or (dimension is not None and len(values) != dimension):
                    raise ValueError("Unexpected Gemini embedding dimension.")
                vectors.append(values)
    return vectors
