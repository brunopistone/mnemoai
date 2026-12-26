"""Count Bedrock Converse requests through the supported same-region AWS API."""


def count_converse_input(model, messages, binding):
    """Count the same Converse input, including tool schemas and cache points."""
    from langchain_aws.chat_models.bedrock_converse import (
        _messages_to_bedrock,
        _snake_to_camel_keys,
    )

    blocks, system = _messages_to_bedrock(messages, model.system)
    if model.raw_blocks is not None:
        blocks, system = model.raw_blocks, []
    elif model.guard_last_turn_only:
        model._apply_guard_last_turn_only(blocks)
    options = dict(binding)
    cache = options.pop("cache_control", None)
    options.pop("disable_streaming", None)
    params = model._converse_params(
        **_snake_to_camel_keys(
            options, excluded_keys={"inputSchema", "properties", "thinking"}
        )
    )
    model._apply_cache_points(cache, system, blocks, params)
    request = {"messages": blocks}
    if system:
        request["system"] = system
    for key in ("toolConfig", "additionalModelRequestFields"):
        if key in params:
            request[key] = params[key]
    response = model.client.count_tokens(
        modelId=model._get_base_model(), input={"converse": request}
    )
    return response["inputTokens"]


def count_mantle_input(model, messages, tools):
    """AWS's count-only Messages endpoint for Claude models unavailable on CountTokens."""
    import json

    import httpx
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    from langchain_anthropic.chat_models import (
        _format_messages,
        convert_to_anthropic_tool,
    )

    client = model.client
    region = client.meta.region_name
    name = model._get_base_model()
    if not name.startswith("anthropic.claude-") or client.meta.endpoint_url.rstrip(
        "/"
    ) not in {
        f"https://bedrock-runtime.{region}.amazonaws.com",
        f"https://bedrock-runtime.{region}.api.aws",
    }:
        return None  # Respect private/custom Bedrock endpoints.
    system, body = _format_messages(messages)
    data = {"model": name, "messages": body}
    if system:
        data["system"] = system
    if tools:
        data["tools"] = [convert_to_anthropic_tool(t) for t in tools]
    extra = model.additional_model_request_fields or {}
    if "thinking" in extra:
        data["thinking"] = extra["thinking"]
    payload = json.dumps(data).encode()
    url = f"https://bedrock-mantle.{region}.api.aws/anthropic/v1/messages/count_tokens"
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if model.bedrock_api_key:
        headers["x-api-key"] = model.bedrock_api_key.get_secret_value()
    else:
        credentials = client._request_signer._credentials
        if credentials is None:
            return None
        request = AWSRequest(method="POST", url=url, data=payload, headers=headers)
        SigV4Auth(
            credentials.get_frozen_credentials(), "bedrock-mantle", region
        ).add_auth(request)
        headers = dict(request.headers)
    response = httpx.post(url, headers=headers, content=payload, timeout=8)
    response.raise_for_status()
    return response.json()["input_tokens"]
