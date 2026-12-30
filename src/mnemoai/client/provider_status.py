"""On-demand, provider-specific discovery without speculative prices or limits."""

import os
import re
from dataclasses import dataclass

import httpx

from mnemoai.utils.console import tone


def parameters(settings, *, conversation_window=None):
    from mnemoai.models.provider_params import tunable_params

    kind = str(settings.get("TYPE", "ollama")).lower()
    keys = tunable_params("MODEL_ID", kind) or ()
    rows = [f"{kind} settings for {settings.get('NAME', '(unknown model)')}"]
    if conversation_window is not None:
        rows.append(f"  MAX_CONVERSATION_TOKENS  {conversation_window} (conversation window)")
    for key in sorted(keys):
        value = settings.get(key)
        if value is None:
            value = "(provider default)" if key == "MAX_TOKENS" else "(default)"
        elif not isinstance(value, (bool, float, int)) and key != "REASONING_EFFORT":
            value = "(configured)"
        label = " (per reply)" if key == "MAX_TOKENS" else ""
        rows.append(f"  {key}  {value}{label}")
    return "\n".join(rows)


@dataclass(frozen=True)
class CatalogModel:
    name: str
    capabilities: frozenset[str] | None = None
    context: int | None = None
    thinking_values: tuple[str | bool, ...] = ()
    thinking_default: str | bool | None = None

    def supports(self, section):
        capability = {"EMBED_MODEL_ID": "embedding", "VISION_MODEL_ID": "vision"}.get(
            section, "completion"
        )
        if self.capabilities is None:
            return True
        if section == "VISION_MODEL_ID":
            return {"vision", "completion"} <= self.capabilities
        return capability in self.capabilities

    def label(self):
        if self.capabilities is None:
            capabilities = tone("capabilities unknown", "warning")
        else:
            capabilities = (
                ", ".join(
                    tone(
                        cap,
                        (
                            "capability"
                            if cap in {"vision", "thinking", "embedding"}
                            else "ready"
                        ),
                    )
                    for cap in sorted(self.capabilities)
                )
                or "no advertised capabilities"
            )
        limit = f" · advertised context {self.context:,}" if self.context else ""
        return f"{tone(self.name, 'identifier')} · {capabilities}{limit}"


def effective_settings(document, section="MODEL_ID"):
    from mnemoai.models.area_models import AREAS, merged_settings

    chat = document.get("MODEL_ID") or {}
    if section == "EMBED_MODEL_ID":
        return dict((document.get("RAG") or {}).get(section) or {})
    if section not in AREAS:
        return dict(document.get(section) or {})
    areas = document.get("AREA_MODELS") or {}
    override = next((v for k, v in areas.items() if str(k).upper() == section), {})
    if isinstance(override, str):
        override = {"NAME": override}
    return merged_settings(chat, override, str(chat.get("TYPE") or "ollama"))


def endpoint_label(settings):
    from urllib.parse import urlsplit

    kind = str(settings.get("TYPE") or "ollama").lower()
    if kind == "gemini":
        return "generativelanguage.googleapis.com"
    if kind in {"bedrock", "mantle", "sagemaker"}:
        return str(settings.get("REGION") or "AWS default region")
    url = settings.get("API_BASE") or settings.get("ENDPOINT_URL")
    if url:
        # Userinfo, query parameters and endpoint paths can contain credentials.
        return urlsplit(str(url)).hostname or "configured endpoint"
    if kind in {"ollama", "mlx"}:
        return f"{settings.get('HOST', 'localhost')}:{settings.get('PORT', 11434 if kind == 'ollama' else 8000)}"
    return f"{kind} default endpoint"


def _ollama_base(settings):
    return f"http://{settings.get('HOST', 'localhost')}:{settings.get('PORT', 11434)}"


def _gemini_model(row):
    name = row["name"].removeprefix("models/")
    methods = row.get("supportedGenerationMethods") or []
    capabilities = set()
    if "embedContent" in methods:
        capabilities.add("embedding")
    if "generateContent" in methods:
        # The Developer API lists specialised media generators alongside chat.
        # Its general-purpose Gemini Flash and Pro models accept image input.
        if name.startswith(("gemini-", "gemma-")) and not any(
            part in name
            for part in ("-image", "-tts", "-audio", "-robotics", "-computer-use")
        ):
            capabilities.add("completion")
            if re.match(r"gemini-(?:[0-9.]+-)?(?:flash|pro)(?:-|$)", name):
                capabilities.add("vision")
        if row.get("thinking"):
            capabilities.add("thinking")
    limit = row.get("inputTokenLimit")
    return CatalogModel(
        name,
        frozenset(capabilities),
        limit if type(limit) is int and limit > 0 else None,
    )


def describe_model(settings, model):
    if str(settings.get("TYPE", "")).lower() == "gemini":
        from mnemoai.models.providers import gemini

        response = httpx.get(
            gemini.model_url(model.name),
            headers={"x-goog-api-key": gemini.api_key(settings)},
            timeout=5,
        )
        response.raise_for_status()
        return _gemini_model(response.json())
    if str(settings.get("TYPE") or "ollama").lower() != "ollama":
        return model
    response = httpx.post(
        _ollama_base(settings) + "/api/show", json={"model": model.name}, timeout=5
    )
    response.raise_for_status()
    doc = response.json()
    raw = doc.get("capabilities")
    caps = (
        frozenset(v for v in raw if isinstance(v, str))
        if isinstance(raw, list)
        else None
    )
    info = doc.get("model_info") or {}
    limit = info.get(str(info.get("general.architecture")) + ".context_length")
    thinking = doc.get("thinking")
    values = thinking.get("values") if isinstance(thinking, dict) else None
    levels = (
        tuple(
            value
            for value in values
            if isinstance(value, bool)
            or (isinstance(value, str) and value and value.isprintable())
        )
        if isinstance(values, list)
        else ()
    )
    default = thinking.get("default") if isinstance(thinking, dict) else None
    return CatalogModel(
        model.name,
        caps,
        limit if type(limit) is int and limit > 0 else None,
        levels,
        default if default in levels else None,
    )


def catalog(settings):
    """Explicit lookup. A provider that only lists IDs leaves capabilities unknown."""
    kind = str(settings.get("TYPE") or "ollama").lower()
    result = {}
    if kind == "gemini":
        from mnemoai.models.providers import gemini

        headers = {"x-goog-api-key": gemini.api_key(settings)}
        params = {"pageSize": "100"}
        seen = set()
        while True:
            response = httpx.get(
                gemini.MODELS_URL,
                headers=headers,
                params=params,
                timeout=10,
                follow_redirects=False,
            )
            response.raise_for_status()
            doc = response.json()
            for row in doc.get("models", []):
                if isinstance(row.get("name"), str) and row["name"].isprintable():
                    model = _gemini_model(row)
                    result[model.name] = model
            token = doc.get("nextPageToken")
            if not token:
                break
            if token in seen or len(seen) >= 99:
                raise ValueError("Invalid Gemini model catalog pagination")
            seen.add(token)
            params["pageToken"] = token
        return sorted(result.values(), key=lambda item: item.name.casefold())
    if kind == "bedrock":
        import boto3
        from botocore.exceptions import ClientError

        client = boto3.client("bedrock", region_name=settings.get("REGION"))
        try:
            foundations = client.list_foundation_models()["modelSummaries"]
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "AccessDeniedException":
                raise
            foundations = []
        for row in foundations:
            caps = set()
            if "TEXT" in row.get("outputModalities", []):
                caps.add("completion")
            if "IMAGE" in row.get("inputModalities", []):
                caps.add("vision")
            if "EMBEDDING" in row.get("outputModalities", []):
                caps.add("embedding")
            result[row["modelId"]] = CatalogModel(row["modelId"], frozenset(caps))
        try:
            for page in client.get_paginator("list_inference_profiles").paginate():
                for row in page.get("inferenceProfileSummaries", []):
                    if row.get("status") == "ACTIVE":
                        name = row["inferenceProfileId"]
                        result[name] = CatalogModel(name)
        except ClientError:
            if not result:
                raise
    else:
        auth = {}
        base = settings.get("API_BASE") or settings.get("ENDPOINT_URL")
        if kind == "ollama":
            endpoint = _ollama_base(settings) + "/api/tags"
        elif kind in {"openai", "mlx", "nebius"}:
            key = settings.get("API_KEY")
            if kind == "nebius":
                from mnemoai.models.providers import nebius

                base, key = nebius.base_url(settings), nebius.api_key(settings)
            elif kind == "mlx":
                base = (
                    base
                    or f"http://{settings.get('HOST', 'localhost')}:{settings.get('PORT', 8000)}/v1"
                )
            elif not base:
                base = "https://api.openai.com/v1"
                key = key or os.environ.get("OPENAI_API_KEY")
            if key:
                auth["Authorization"] = f"Bearer {key}"
            endpoint = base.rstrip("/") + "/models"
        else:
            return []
        params = {}
        for _ in range(100):
            response = httpx.get(
                endpoint,
                headers=auth,
                params=params,
                timeout=10,
                follow_redirects=False,
            )
            response.raise_for_status()
            doc = response.json()
            for row in doc.get("models" if kind == "ollama" else "data", []):
                name = row.get("name" if kind == "ollama" else "id")
                if isinstance(name, str) and name and name.isprintable():
                    result[name] = CatalogModel(name)
            if not doc.get("has_more"):
                break
            cursor = doc.get("last_id")
            if not cursor or cursor == params.get("after"):
                raise ValueError("Invalid model catalog pagination")
            params = {"after": cursor}
        else:
            raise ValueError("Too many model catalog pages")
    return sorted(result.values(), key=lambda item: item.name.casefold())


def models(settings):
    rows = catalog(settings)
    return (
        "\n".join(row.label() for row in rows)
        or "No catalog available. Enter a model ID manually."
    )


def model_preferences(settings, *, favorite=None):
    """Return favorite IDs for this profile and endpoint. Only a digest identifies the connection."""
    import hashlib
    import json

    from mnemoai.utils.atomic_write import atomic_write_json
    from mnemoai.utils.file_lock import file_lock
    from mnemoai.utils.paths import profile_dir

    identity = [
        settings.get(k)
        for k in ("TYPE", "REGION", "HOST", "PORT", "API_BASE", "ENDPOINT_URL")
    ]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    path = profile_dir() / "model-favorites.json"
    with file_lock(path.with_suffix(".lock")):
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            data = {}
        values = data.get(key, [])
        if favorite is not None:
            values = (
                [v for v in values if v != favorite]
                if favorite in values
                else [favorite, *values]
            )
            data[key] = values[:100]
            atomic_write_json(str(path), data)
        return values


def model_inspection(document, section="MODEL_ID", *, discover=True):
    from mnemoai.models.area_models import AREAS
    from mnemoai.utils.config import Config, conversation_window

    settings = effective_settings(document, section)
    kind = str(settings.get("TYPE") or "ollama")
    model = CatalogModel(str(settings.get("NAME") or "(unnamed)"))
    source = section
    if section in AREAS:
        override = next(
            (
                v
                for k, v in (document.get("AREA_MODELS") or {}).items()
                if str(k).upper() == section
            ),
            {},
        )
        explicit = {"NAME"} if isinstance(override, str) else set(override or {})
        source += " · model from " + (
            f"AREA_MODELS.{section}" if "NAME" in explicit else "MODEL_ID"
        )
        source += " · connection from " + (
            f"AREA_MODELS.{section}"
            if explicit
            & {"TYPE", "HOST", "API_BASE", "ENDPOINT_URL", "REGION", "API_KEY_FILE"}
            else "MODEL_ID"
        )
    if discover and settings.get("NAME"):
        try:
            model = describe_model(settings, model)
        except (httpx.HTTPError, ValueError):
            pass  # The effective configuration is still useful when discovery is offline.
    lines = [
        f"{source} · {kind} · {endpoint_label(settings)}",
        model.label(),
        f"Configuration: {Config._resolve_config_path() or '(defaults)'}",
        f"Protocol: {settings.get('API_PROTOCOL', '(provider default)')}",
        f"Configured conversation context: {conversation_window(document)} · output limit: {settings.get('MAX_TOKENS') if settings.get('MAX_TOKENS') is not None else '(provider default)'}",
    ]
    if model.thinking_values:
        levels = ", ".join(str(value) for value in model.thinking_values)
        default = (
            f" (default {model.thinking_default})"
            if model.thinking_default is not None
            else ""
        )
        lines.append(f"Reasoning effort: {levels}{default}")
    if kind == "gemini":
        from mnemoai.models.providers import gemini

        try:
            gemini.api_key(settings)
            lines.append("Gemini API key: configured")
        except ValueError as exc:
            lines.append(str(exc))
    elif settings.get("API_KEY"):
        lines.append("API key: configured")
    elif kind in {"nebius", "openai"}:
        key = "NEBIUS_API_KEY" if kind == "nebius" else "OPENAI_API_KEY"
        lines.append(f"{key}: {'set' if os.environ.get(key) else 'unset'}")
    return "\n".join(lines)


def rate_limits(response):
    meta = getattr(response, "response_metadata", {}) or {}
    headers = meta.get("headers") or meta.get("response_headers") or {}
    if not hasattr(headers, "items"):
        return {}
    return {
        str(k).lower(): str(v)[:80]
        for k, v in headers.items()
        if re.fullmatch(
            r"(?:x-ratelimit|anthropic-ratelimit)-(?:limit|remaining|reset)-(?:requests|tokens)|anthropic-ratelimit-(?:requests|tokens)-(?:limit|remaining|reset)",
            str(k).lower(),
        )
        and re.fullmatch(r"[a-zA-Z0-9:.+ -]{1,80}", str(v))
    }
