"""Image requests through the actual SDKs, with only the network replaced."""

import base64
import io
import json
from urllib.parse import urlsplit

import httpx
import pytest
import yaml
from botocore.awsrequest import AWSResponse
from botocore.httpsession import URLLib3Session
from PIL import Image
from urllib3.response import HTTPResponse

from mnemoai.models.controllers.vision_model_controller import VisionModelController
from mnemoai.models.providers import vision_reasoning
from mnemoai.utils import configurator
from mnemoai.utils.config import config

# Expected automatic and explicit provider-native controls on an image request.
CASES = [
    ("ollama", "local", {"think": "low"}, {"reasoning": "high"}, {"think": "high"}),
    (
        "openai",
        "gpt-5.4",
        {"reasoning_effort": "none"},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "high"},
    ),
    (
        "anthropic",
        "claude-sonnet-5",
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "adaptive"}},
        {"thinking": {"type": "adaptive"}},
    ),
    (
        "bedrock",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        {"thinking": {"type": "disabled"}},
        {
            "additional_model_request_fields": {
                "thinking": {"type": "enabled", "budget_tokens": 1024}
            }
        },
        {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    ),
    (
        "mantle:anthropic",
        "anthropic.claude-sonnet-4-5-20250929-v1:0",
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    ),
    (
        "mantle:responses",
        "endpoint",
        {},
        {"reasoning": {"effort": "high"}},
        {"reasoning": {"effort": "high"}},
    ),
    (
        "mantle:chat_completions",
        "endpoint",
        {},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "high"},
    ),
    (
        "mlx",
        "local",
        {},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"enable_thinking": True},
    ),
    (
        "litellm",
        "openai/gpt-5.4",
        {},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "high"},
    ),
    (
        "sagemaker",
        "vision-endpoint",
        {},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "high"},
    ),
    (
        "nebius",
        "nvidia/Nemotron-3.5-Super-VL",
        {"enable_thinking": False},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "high"},
    ),
    (
        "gemini",
        "gemini-3.5-flash",
        {"thinking_level": "MINIMAL", "include_thoughts": False},
        {"thinking_level": "high"},
        {"thinking_level": "HIGH", "include_thoughts": False},
    ),
]


@pytest.fixture
def image_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def ollama_replies():
    return {}


@pytest.fixture
def image_wire(monkeypatch, sdk_http_modules, ollama_replies):
    wire = []
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fixture")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fixture")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    for key in (
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "ANTHROPIC_BASE_URL",
        "AWS_ENDPOINT_URL",
        "AWS_ENDPOINT_URL_BEDROCK_RUNTIME",
    ):
        monkeypatch.delenv(key, raising=False)

    def reply(path, body):
        wire.append((path, body))
        if path.endswith("/api/show"):
            return {
                "capabilities": ["vision", "thinking"],
                "thinking": {"values": ["high", "low"], "default": "high"},
            }
        if path.endswith("/api/chat"):
            return {
                "model": "local",
                "message": {"role": "assistant", "content": "red"},
                "done": True,
            }
        if path.endswith("/converse"):
            return {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": "red"}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 1, "totalTokens": 11},
                "metrics": {"latencyMs": 1},
            }
        if path.endswith("/messages"):
            return {
                "id": "msg_1",
                "type": "message",
                "model": "fixture",
                "role": "assistant",
                "content": [{"type": "text", "text": "red"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 1},
            }
        if path.endswith("/responses"):
            return {
                "id": "resp_1",
                "object": "response",
                "model": "fixture",
                "created_at": 1,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "msg_1",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "red", "annotations": []}
                        ],
                    }
                ],
            }
        if path.endswith(":generateContent"):
            return {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "red"}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        assert path.endswith(("/invocations", "/chat/completions")), path
        return {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 1,
            "model": "fixture",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "red"},
                    "finish_reason": "stop",
                }
            ],
        }

    for backend in sdk_http_modules:

        def send(self, request, *args, _http=backend, **kwargs):
            body = json.loads(request.content)
            path = request.url.path
            result = reply(path, body)
            if path.endswith("/api/show") and "show" in ollama_replies:
                status, result = ollama_replies["show"]
                return _http.Response(status, request=request, json=result)
            if (
                path.endswith("/api/chat")
                and "think" in body
                and "reject" in ollama_replies
            ):
                status, error = ollama_replies["reject"]
                return _http.Response(status, request=request, json={"error": error})
            return _http.Response(200, request=request, json=result)

        monkeypatch.setattr(backend.Client, "send", send)

    def aws_send(self, request):
        result = reply(urlsplit(request.url).path, json.loads(request.body))
        data = json.dumps(result).encode()
        return AWSResponse(
            request.url,
            200,
            {"content-type": "application/json", "content-length": str(len(data))},
            HTTPResponse(body=io.BytesIO(data), preload_content=False),
        )

    monkeypatch.setattr(URLLib3Session, "send", aws_send)
    return wire


def reasoning_fields(body):
    """Collect flags independently of the provider's envelope."""
    found = {}
    if isinstance(body, dict):
        for k, v in body.items():
            if k in {
                "think",
                "thinking",
                "reasoning",
                "reasoning_effort",
                "enable_thinking",
                "thinking_level",
                "include_thoughts",
            }:
                found[k] = v
            else:
                found.update(reasoning_fields(v))
    elif isinstance(body, list):
        for item in body:
            found.update(reasoning_fields(item))
    return found


def test_exercises_every_supported_image_provider():
    assert {row[0].split(":")[0] for row in CASES} == set(
        VisionModelController.PROVIDERS
    )


@pytest.mark.parametrize(
    "provider,name,automatic,override,explicit", CASES, ids=[row[0] for row in CASES]
)
@pytest.mark.parametrize("mode", ["automatic", "copy-chat", "explicit-vision"])
def test_image_request_and_caption(
    monkeypatch,
    image_wire,
    image_bytes,
    provider,
    name,
    automatic,
    override,
    explicit,
    mode,
):
    kind, _, protocol = provider.partition(":")
    chat = {
        "TYPE": kind,
        "NAME": name,
        "REGION": "us-east-1",
        "API_KEY": "fixture",
        "MAX_TOKENS": 2048,
    }
    if protocol:
        chat["API_PROTOCOL"] = protocol
    doc = {"MODEL_ID": chat, "VISION_MODEL_ID": dict(chat)}
    if mode == "copy-chat":
        chat.update(REASONING_EFFORT="high", REASONING=True, EXTRA_PARAMS=override)
        doc = yaml.safe_load(configurator._copy_chat_to_vision(yaml.safe_dump(doc)))
        assert doc["MODEL_ID"] == chat
        assert "REASONING_EFFORT" not in doc["VISION_MODEL_ID"]
    if mode == "explicit-vision":
        doc["VISION_MODEL_ID"]["EXTRA_PARAMS"] = override
    monkeypatch.setattr(config, "_config_data", doc)
    controller = VisionModelController()
    assert controller.describe_image("Name the colour", image_bytes) == "red"
    payloads = [body for path, body in image_wire if not path.endswith("/api/show")]
    assert len(payloads) == 1
    if kind == "gemini":
        data = payloads[0]["contents"][0]["parts"][1]["inlineData"]["data"]
        assert base64.urlsafe_b64decode(data) == image_bytes
    else:
        assert base64.b64encode(image_bytes).decode() in json.dumps(payloads[0])
    assert reasoning_fields(payloads[0]) == (
        explicit if mode == "explicit-vision" else automatic
    )


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        ([True, False], False),
        (["medium", "xhigh", "low"], "low"),
        (["high", "minimal", "none"], "none"),
        (["high", "minimal"], "minimal"),
        ([True], None),
        (["vendor-auto"], None),
        (None, None),
    ],
)
def test_lowest_advertised_native_value(levels, expected):
    assert vision_reasoning.lowest_effort(levels) == expected


def test_recopied_model_retains_vision_choices_without_inheriting_chat_options():
    chat = {
        "TYPE": "ollama",
        "NAME": "same",
        "REASONING_EFFORT": "high",
        "EXTRA_PARAMS": {
            "chat_template_kwargs": {"enable_thinking": True, "tool_style": "short"},
            "output_config": {"effort": "high", "format": "json"},
            "seed": 9,
        },
    }
    vision = {
        "TYPE": "ollama",
        "NAME": "same",
        "REASONING_EFFORT": False,
        "EXTRA_PARAMS": {
            "chat_template_kwargs": {"enable_thinking": False},
            "output_config": {"effort": "low"},
        },
    }
    text = yaml.safe_dump({"MODEL_ID": chat, "VISION_MODEL_ID": vision})
    saved = configurator._copy_chat_to_vision(text)
    updated = yaml.safe_load(saved)
    assert updated["MODEL_ID"] == chat
    assert updated["VISION_MODEL_ID"]["REASONING_EFFORT"] is False
    assert updated["VISION_MODEL_ID"]["EXTRA_PARAMS"] == {
        "seed": 9,
        "chat_template_kwargs": {"tool_style": "short", "enable_thinking": False},
        "output_config": {"format": "json", "effort": "low"},
    }
    assert yaml.safe_load(configurator._copy_chat_to_vision(saved)) == updated
    chat["HOST"] = "different.test"
    moved = yaml.safe_load(
        configurator._copy_chat_to_vision(
            yaml.safe_dump({"MODEL_ID": chat, "VISION_MODEL_ID": vision})
        )
    )["VISION_MODEL_ID"]
    assert "REASONING_EFFORT" not in moved
    assert moved["EXTRA_PARAMS"] == {
        "seed": 9,
        "chat_template_kwargs": {"tool_style": "short"},
        "output_config": {"format": "json"},
    }


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (
            (
                200,
                {
                    "capabilities": ["vision", "thinking"],
                    "thinking": {"values": [True, False]},
                },
            ),
            {"think": False},
        ),
        ((200, {"capabilities": ["vision"], "thinking": {"values": ["low"]}}), {}),
        ((200, {"capabilities": ["vision", "thinking"]}), {}),
        ((200, {"thinking": {"values": ["vendor-default"]}}), {}),
        ((404, {"error": "show unavailable"}), {}),
    ],
)
def test_ollama_image_with_different_server_capabilities(
    monkeypatch, image_wire, ollama_replies, image_bytes, metadata, expected
):
    ollama_replies["show"] = metadata
    monkeypatch.setattr(
        config, "_config_data", {"VISION_MODEL_ID": {"TYPE": "ollama", "NAME": "local"}}
    )
    assert VisionModelController().describe_image("Color?", image_bytes) == "red"
    assert reasoning_fields(image_wire[-1][1]) == expected


def test_automatically_rejected_setting_retries_once_and_remembers_default(
    monkeypatch, image_wire, ollama_replies, image_bytes
):
    ollama_replies["reject"] = (400, "unsupported thinking level low")
    monkeypatch.setattr(
        config, "_config_data", {"VISION_MODEL_ID": {"TYPE": "ollama", "NAME": "local"}}
    )
    from mnemoai.server.tools.tools_manager import ToolManager

    manager = ToolManager()
    controller = manager.vision_model_controller
    assert controller is not None
    preferred = manager.get_vision_model()
    assert controller.describe_image("First color?", image_bytes) == "red"
    assert controller.describe_image("Second color?", image_bytes) == "red"
    payloads = [p for path, p in image_wire if path.endswith("/api/chat")]
    assert [reasoning_fields(p) for p in payloads] == [{"think": "low"}, {}, {}]
    assert payloads[0]["messages"] == payloads[1]["messages"]
    assert manager.get_vision_model() is controller.get_model()
    assert manager.get_vision_model() is not preferred


@pytest.mark.parametrize(
    ("explicit", "status", "reason"),
    [
        (True, 422, "unsupported thinking level"),
        (False, 400, "unsupported image encoding"),
        (False, 429, "too many requests for thinking model"),
    ],
)
def test_invalid_explicit_setting_and_unrelated_failures_are_reported(
    monkeypatch, image_wire, ollama_replies, image_bytes, explicit, status, reason
):
    from ollama import ResponseError

    settings = {"TYPE": "ollama", "NAME": "local"}
    if explicit:
        settings["REASONING_EFFORT"] = "high"
    ollama_replies["reject"] = (status, reason)
    monkeypatch.setattr(config, "_config_data", {"VISION_MODEL_ID": settings})
    with pytest.raises(ResponseError, match=reason):
        VisionModelController().describe_image("Color?", image_bytes)
    assert sum(path.endswith("/api/chat") for path, _ in image_wire) == 1


@pytest.mark.parametrize(
    ("kind", "name", "endpoint"),
    [
        ("openai", "gpt-5.4", "https://fixture.test/v1"),
        ("openai", "private-model", None),
        ("nebius", "nvidia/Nemotron-3.5-Super-VL", "https://fixture.test/v1"),
        ("anthropic", "claude-sonnet-4-5", "https://fixture.test"),
        (
            "bedrock",
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "https://fixture.test",
        ),
        ("mantle", "anthropic.claude-sonnet-4-5-20250929-v1:0", "https://fixture.test"),
    ],
)
def test_custom_endpoints_and_unknown_models_keep_native_defaults(
    monkeypatch, image_wire, image_bytes, kind, name, endpoint
):
    settings = {
        "TYPE": kind,
        "NAME": name,
        "API_KEY": "fixture",
        "REGION": "us-east-1",
        "API_PROTOCOL": "anthropic",
    }
    if endpoint:
        settings["ENDPOINT_URL"] = endpoint
    monkeypatch.setattr(config, "_config_data", {"VISION_MODEL_ID": settings})
    assert VisionModelController().describe_image("Color?", image_bytes) == "red"
    assert reasoning_fields(image_wire[-1][1]) == {}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("claude-sonnet-4-5", {"type": "enabled", "budget_tokens": 1024}),
        ("claude-sonnet-5", {"type": "adaptive", "display": "summarized"}),
    ],
)
def test_native_anthropic_vision_effort_through_params(
    monkeypatch, image_wire, image_bytes, name, expected
):
    settings = {
        "TYPE": "anthropic",
        "NAME": name,
        "API_KEY": "fixture",
        "REASONING_EFFORT": "low",
        "MAX_TOKENS": 256,
        "TEMPERATURE": 0.7,
    }
    monkeypatch.setattr(config, "_config_data", {"VISION_MODEL_ID": settings})
    assert VisionModelController().describe_image("Color?", image_bytes) == "red"
    body = image_wire[-1][1]
    assert body["thinking"] == expected
    assert "temperature" not in body
    if expected["type"] == "adaptive":
        assert body["output_config"]["effort"] == "low"
    else:
        assert body["max_tokens"] > body["thinking"]["budget_tokens"]


def test_same_effective_local_endpoint_preserves_explicit_effort():
    chat = {"TYPE": "ollama", "NAME": "local", "HOST": "localhost", "PORT": 11434}
    vision = {"TYPE": "ollama", "NAME": "local", "REASONING_EFFORT": "medium"}
    updated = yaml.safe_load(
        configurator._copy_chat_to_vision(
            yaml.safe_dump({"MODEL_ID": chat, "VISION_MODEL_ID": vision})
        )
    )
    assert updated["VISION_MODEL_ID"]["REASONING_EFFORT"] == "medium"


def test_gemini_hiding_summaries_still_minimizes_computation(
    monkeypatch, image_wire, image_bytes
):
    settings = {
        "TYPE": "gemini",
        "NAME": "gemini-3.5-flash",
        "API_KEY": "fixture",
        "EXTRA_PARAMS": {"include_thoughts": False},
    }
    monkeypatch.setattr(config, "_config_data", {"VISION_MODEL_ID": settings})
    assert VisionModelController().describe_image("Color?", image_bytes) == "red"
    assert reasoning_fields(image_wire[-1][1]) == {
        "include_thoughts": False,
        "thinking_level": "MINIMAL",
    }


def test_missing_anthropic_sdk_profile_leaves_caption_on_provider_defaults(
    monkeypatch, image_wire, image_bytes
):
    from langchain_anthropic import ChatAnthropic

    settings = {"TYPE": "anthropic", "NAME": "claude-sonnet-4-5", "API_KEY": "fixture"}
    monkeypatch.setattr(config, "_config_data", {"VISION_MODEL_ID": settings})
    # Provider SDKs remove retired models from their capability catalog over time.
    # Make this boundary reproducible with both old and current SDK releases.
    initialize = ChatAnthropic.model_post_init

    def without_profile(model, context):
        initialize(model, context)
        model.profile = {}

    monkeypatch.setattr(ChatAnthropic, "model_post_init", without_profile)
    assert VisionModelController().describe_image("Color?", image_bytes) == "red"
    assert reasoning_fields(image_wire[-1][1]) == {}
