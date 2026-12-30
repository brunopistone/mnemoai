"""Resolve image reasoning independently from the chat model's settings."""

from copy import deepcopy
from urllib.parse import urlsplit

import httpx

from mnemoai.models.provider_params import extra_params, tunable_params

REASONING_KEYS = {"REASONING", "REASONING_EFFORT", "THINKING_TOKENS"}

_NATIVE_KEYS = {
    "think",
    "thinking",
    "reasoning",
    "reasoning_effort",
    "enable_thinking",
    "thinking_budget",
    "thinking_budget_tokens",
    "thinking_level",
    "include_thoughts",
    "reasoning_config",
    "thinking_config",
    "reasoningConfig",
    "thinkingConfig",
    "thinkingBudget",
    "thinkingLevel",
    "includeThoughts",
}
_CONTAINERS = {
    "additional_model_request_fields",
    "extra_body",
    "model_kwargs",
    "chat_template_kwargs",
    "generation_config",
    "generationConfig",
    "options",
    "output_config",
    "outputConfig",
}


def independent_extras(chat: dict, vision: dict, *, parent: str = "") -> dict:
    """Copy ordinary chat options and retain only vision's own reasoning options."""
    result = {}
    for key in dict.fromkeys((*chat, *vision)):
        if key in _NATIVE_KEYS or (
            parent in ("output_config", "outputConfig") and key == "effort"
        ):
            if key in vision:
                result[key] = deepcopy(vision[key])
        elif (
            key in _CONTAINERS
            and isinstance(chat.get(key, {}), dict)
            and isinstance(vision.get(key, {}), dict)
        ):
            nested = independent_extras(
                chat.get(key, {}), vision.get(key, {}), parent=key
            )
            if nested:
                result[key] = nested
        elif key in chat:
            result[key] = deepcopy(chat[key])
    return result


def lowest_effort(values):
    """Return a native off/effort value only if that exact value is supported."""
    if isinstance(values, (list, tuple)):
        for level in (
            False,
            "none",
            "off",
            "disabled",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ):
            if level in values:
                return level
    return None


def ollama_details(settings: dict, name: str) -> dict:
    base = f"http://{settings.get('HOST', 'localhost')}:{settings.get('PORT', 11434)}"
    response = httpx.post(base + "/api/show", json={"model": name}, timeout=5)
    response.raise_for_status()
    details = response.json()
    return details if isinstance(details, dict) else {}


def thinking_values(details: dict) -> tuple[str | bool, ...]:
    thinking = details.get("thinking")
    values = thinking.get("values") if isinstance(thinking, dict) else None
    if not isinstance(values, list):
        return ()
    return tuple(
        v
        for v in values
        if isinstance(v, bool) or (isinstance(v, str) and v and v.isprintable())
    )


def automatic_options(settings: dict, model) -> dict:
    """SDK defaults for a known vision model. Unknown endpoints keep their defaults."""
    kind, name = settings["TYPE"], settings["NAME"]
    tunable = tunable_params("VISION_MODEL_ID", kind) or set()
    extras = extra_params(settings)
    if kind == "gemini" and not extras.get("include_thoughts"):
        # Hiding a thought summary does not reduce the model's thinking budget.
        extras.pop("include_thoughts", None)
    if (
        ("REASONING_EFFORT" in tunable and settings.get("REASONING_EFFORT") is not None)
        or ("REASONING" in tunable and settings.get("REASONING"))
        or independent_extras({}, extras)
    ):
        return {}
    if kind == "ollama":
        try:
            details = ollama_details(settings, name)
        except (httpx.HTTPError, ValueError):
            return {}
        caps = details.get("capabilities")
        if isinstance(caps, list) and "thinking" not in caps:
            return {}
        level = lowest_effort(thinking_values(details))
        return {"reasoning": level} if level is not None else {}

    if kind == "nebius":
        from mnemoai.models.providers import nebius

        # Token Factory's Nemotron VL accepts an explicit template switch. Other
        # deployments may use the same model ID with a different template.
        if (
            nebius.base_url(settings) == nebius.DEFAULT_BASE_URL
            and name == "nvidia/Nemotron-3.5-Super-VL"
        ):
            body = dict(model.extra_body or {})
            template = dict(body.get("chat_template_kwargs") or {})
            return {
                "extra_body": {
                    **body,
                    "chat_template_kwargs": {**template, "enable_thinking": False},
                }
            }
        return {}

    profile = getattr(model, "profile", None)
    mantle_messages = kind == "mantle" and settings.get("API_PROTOCOL") == "anthropic"
    if mantle_messages:
        if settings.get("ENDPOINT_URL"):
            return {}
        # Mantle uses AWS IDs, which the direct Anthropic SDK profile won't match.
        try:
            from langchain_aws.data._profiles import _PROFILES
        except ImportError:
            return {}
        profile = _PROFILES.get(name)
    if (
        not isinstance(profile, dict)
        or not profile.get("image_inputs")
        or not profile.get("reasoning_output")
    ):
        return {}
    if kind == "openai":
        # A compatible server can give an unrelated local model an OpenAI name.
        client = getattr(model, "root_client", None)
        if urlsplit(str(getattr(client, "base_url", ""))).hostname != "api.openai.com":
            return {}
    if kind in {"gemini", "openai"}:
        level = lowest_effort(profile.get("reasoning_effort_levels"))
        return {"reasoning_effort": level} if level is not None else {}
    if kind == "anthropic" or mantle_messages:
        if (
            kind == "anthropic"
            and urlsplit(str(model._client.base_url)).hostname != "api.anthropic.com"
        ):
            return {}
        if name.removeprefix("anthropic.").startswith(
            ("claude-opus-", "claude-sonnet-", "claude-haiku-", "claude-3-7-")
        ):
            return {"thinking": {"type": "disabled"}}
        level = lowest_effort(profile.get("reasoning_effort_levels"))
        return {"reasoning_effort": level} if level else {}
    if kind == "bedrock" and not settings.get("ENDPOINT_URL"):
        host = urlsplit(str(model.client.meta.endpoint_url)).hostname or ""
        if not host.endswith((".amazonaws.com", ".amazonaws.com.cn", ".api.aws")):
            return {}
        if any(
            f"anthropic.claude-{family}-" in name
            for family in ("opus", "sonnet", "haiku", "3-7")
        ):
            fields = getattr(model, "additional_model_request_fields", None) or {}
            return {
                "additional_model_request_fields": {
                    **fields,
                    "thinking": {"type": "disabled"},
                }
            }
    return {}


def rejected_automatic_option(exc: Exception) -> bool:
    """Only retry a rejected reasoning parameter, before a successful generation."""
    from mnemoai.client.agent.stream_policy import _provider_http_status

    status = _provider_http_status(exc)
    if status is None and exc.__cause__ is not None:
        status = _provider_http_status(exc.__cause__)
    if status not in (400, 422):
        return False
    message = str(exc).lower()
    return any(word in message for word in ("think", "reasoning", "effort")) and any(
        word in message
        for word in (
            "support",
            "invalid",
            "unknown",
            "not allowed",
            "permitted",
            "unrecognized",
        )
    )
