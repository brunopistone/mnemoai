"""On-demand, provider-specific discovery without speculative prices or limits."""

import os
import re

import httpx


def parameters(settings):
    from mnemoai.models.provider_params import tunable_params

    kind = str(settings.get("TYPE", "ollama")).lower()
    keys = tunable_params("MODEL_ID", kind) or ()
    rows = [f"{kind} settings for {settings.get('NAME', '(unknown model)')}"]
    for key in sorted(keys):
        value = settings.get(key)
        if value is None:
            value = "(default)"
        elif not isinstance(value, (bool, float, int)) and key != "REASONING_EFFORT":
            value = "(configured)"
        rows.append(f"  {key}  {value}")
    return "\n".join(rows)


def models(settings):
    kind = str(settings.get("TYPE", "ollama")).lower()
    auth = {}
    base = settings.get("API_BASE") or settings.get("ENDPOINT_URL")
    if kind == "bedrock":
        import boto3

        client = boto3.client("bedrock", region_name=settings.get("REGION"))
        rows = client.list_foundation_models(byOutputModality="TEXT")["modelSummaries"]
        return (
            "\n".join(sorted(row["modelId"] for row in rows))
            or "Provider returned an empty catalog."
        )
    if kind == "ollama":
        endpoint = f"http://{settings.get('HOST', 'localhost')}:{settings.get('PORT', 11434)}/api/tags"
    elif kind in ("openai", "mlx", "nebius"):
        key = settings.get("API_KEY")
        if kind == "nebius":
            from mnemoai.models import nebius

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
            auth["Authorization"] = "Bearer " + key
        endpoint = base.rstrip("/") + "/models"
    else:
        return f"Configured model: {settings.get('NAME', 'unknown')} ({kind}). Catalog discovery unavailable."
    response = httpx.get(endpoint, headers=auth, timeout=10, follow_redirects=False)
    response.raise_for_status()
    doc = response.json()
    names = (
        [x["name"] for x in doc.get("models", [])]
        if kind == "ollama"
        else [x["id"] for x in doc.get("data", [])]
    )
    return "\n".join(sorted(set(names))) or "Provider returned an empty catalog."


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
