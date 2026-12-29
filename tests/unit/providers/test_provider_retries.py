"""Application retry limits must count actual SDK transport attempts."""

import json
from unittest.mock import Mock

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from mnemoai.client.agent.agent import LangGraphAgent
from mnemoai.client.agent.message_codec import (
    convert_langchain_messages_to_strands,
    convert_strands_messages_to_langchain,
)
from mnemoai.client.agent.reasoning_utils import extract_visible_text
from mnemoai.models.controllers import llm_controller


@pytest.mark.parametrize(
    "provider,protocol",
    [
        ("openai", "chat_completions"),
        ("openai", "responses"),
        ("mlx", "chat_completions"),
        ("anthropic", "anthropic"),
        ("mantle", "chat_completions"),
        ("mantle", "responses"),
        ("mantle", "anthropic"),
    ],
)
def test_three_application_attempts_mean_three_http_attempts(
    monkeypatch, provider, protocol, sdk_http_modules
):
    attempts = []

    model_id = {
        "TYPE": provider,
        "NAME": "claude-sonnet-4-5",
        "API_KEY": "test-key",
        "API_PROTOCOL": protocol,
        "MAX_TOKENS": 64,
        "API_BASE": "https://sdk-test.invalid",
        "ENDPOINT_URL": "https://sdk-test.invalid",
    }
    monkeypatch.setattr(
        llm_controller.config,
        "get",
        lambda key, default=None: model_id if key == "MODEL_ID" else default,
    )
    for backend in sdk_http_modules:

        def unavailable(self, request, backend=backend):
            attempts.append(request)
            return backend.Response(
                503,
                request=request,
                json={
                    "error": {"type": "server_error", "message": "Service unavailable"},
                },
            )

        monkeypatch.setattr(backend.HTTPTransport, "handle_request", unavailable)
    controller = llm_controller.LangChainLLMController()
    controller.initialize_model()
    model = controller.get_model()
    assert isinstance(model, (ChatOpenAI, ChatAnthropic))
    assert model.max_retries == 0
    agent = LangGraphAgent.__new__(LangGraphAgent)
    agent._stream_idle_timeout = 0
    agent._empty_response_retries = 2
    agent._transient_retry_delay = Mock(return_value=0)
    with pytest.raises(Exception):
        agent._stream_response([], {}, model=model, quiet=True)
    assert len(attempts) == 3


# Cases are checked against the controller registry below so a new provider
# needs a recovery test before it can silently inherit an untested wire format.
_HTTP_ROUTES = [
    ("ollama", "ollama"),
    ("gemini", "gemini"),
    ("anthropic", "anthropic"),
    ("openai", "chat_completions"),
    ("openai", "responses"),
    ("mlx", "chat_completions"),
    ("nebius", "chat_completions"),
    ("litellm", "chat_completions"),
    ("mantle", "chat_completions"),
    ("mantle", "responses"),
    ("mantle", "anthropic"),
]
_AWS_ROUTES = [
    ("bedrock", "converse"),
    ("sagemaker", "openai_chat"),
    ("sagemaker", "text_generation"),
]


def test_tool_failure_recovery_covers_every_chat_provider():
    covered = {provider for provider, _ in [*_HTTP_ROUTES, *_AWS_ROUTES]}
    assert covered == set(llm_controller.LangChainLLMController.PROVIDERS)


def _post_tool_history():
    return [
        HumanMessage(content="Search twice"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "lookup", "id": "call_a", "args": {"query": "a"}},
                {"name": "lookup", "id": "call_b", "args": {"query": "b"}},
            ],
        ),
        ToolMessage(content="SUCCESS_MARKER", tool_call_id="call_a", name="lookup"),
        ToolMessage(
            content="RATE_LIMIT_MARKER",
            tool_call_id="call_b",
            name="lookup",
            status="error",
        ),
    ]


def _retry_post_tool_stream(model):
    agent = LangGraphAgent.__new__(LangGraphAgent)
    agent.callbacks = []
    agent._stream_idle_timeout = 0
    agent._empty_response_retries = 1
    agent._transient_retry_delay = Mock(return_value=0)
    bound = model.bind_tools([lookup])
    # Exercise the same restored tool round that a follow-up or retry resends.
    saved = convert_langchain_messages_to_strands(_post_tool_history())
    history = convert_strands_messages_to_langchain(saved)
    reply, _ = agent._stream_response(history, {}, model=bound, quiet=True)
    agent._transient_retry_delay.assert_called_once()
    assert "RECOVERED" in extract_visible_text(reply.content)
    assert convert_langchain_messages_to_strands(history) == saved


@tool
def lookup(query: str) -> str:
    """Look up a marker."""
    pytest.fail("Retrying a model request must not execute a tool.")


def _success_stream(protocol):
    if protocol == "ollama":
        data = {
            "model": "fixture",
            "message": {"role": "assistant", "content": "RECOVERED"},
            "done": True,
        }
        return "application/x-ndjson", json.dumps(data) + "\n"
    if protocol == "gemini":
        events = [
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "RECOVERED"}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        ]
    elif protocol == "anthropic":
        events = [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [],
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "RECOVERED"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
    elif protocol == "responses":
        msg = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [
                {"type": "output_text", "text": "RECOVERED", "annotations": []}
            ],
        }
        response = {
            "id": "resp_1",
            "object": "response",
            "model": "fixture",
            "created_at": 1,
            "status": "completed",
            "output": [msg],
            "error": None,
            "incomplete_details": None,
        }
        events = [
            {
                "type": "response.created",
                "response": {**response, "output": [], "status": "in_progress"},
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**msg, "content": []},
            },
            {
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "item_id": msg["id"],
                "delta": "RECOVERED",
            },
            {"type": "response.output_item.done", "output_index": 0, "item": msg},
            {"type": "response.completed", "response": response},
        ]
    else:
        chunk = {
            "id": "chat_1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "fixture",
        }
        events = [
            {
                **chunk,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "RECOVERED"},
                        "finish_reason": None,
                    }
                ],
            },
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
    frames = []
    for event in events:
        if protocol in {"anthropic", "responses"}:
            frames.append(f"event: {event['type']}\n")
        frames.append(f"data: {json.dumps(event)}\n\n")
    if protocol == "chat_completions":
        frames.append("data: [DONE]\n\n")
    return "text/event-stream", "".join(frames)


@pytest.mark.parametrize("provider,protocol", _HTTP_ROUTES)
def test_http_model_retries_failed_request_with_both_tool_results(
    monkeypatch,
    provider,
    protocol,
    sdk_http_modules,
):
    bodies = []
    model_name = {"litellm": "openai/fixture", "gemini": "gemini-2.5-flash"}.get(
        provider, "claude-sonnet-4-5"
    )
    model_id = {
        "TYPE": provider,
        "NAME": model_name,
        "MAX_TOKENS": 64,
        "API_KEY": "test-key",
        "API_BASE": "https://sdk-test.invalid",
        "ENDPOINT_URL": "https://sdk-test.invalid",
        "API_PROTOCOL": protocol,
        "STREAM": True,
    }
    monkeypatch.setattr(llm_controller.config, "_config_data", {"MODEL_ID": model_id})
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    for backend in sdk_http_modules:

        def respond(self, request, backend=backend):
            bodies.append(json.loads(request.content))
            if len(bodies) == 1:
                return backend.Response(
                    500,
                    request=request,
                    json=(
                        {
                            "error": {
                                "code": 500,
                                "type": "server_error",
                                "message": "backend restarting",
                            }
                        }
                        if protocol != "ollama"
                        else {"error": "backend restarting"}
                    ),
                )
            media, text = _success_stream(protocol)
            return backend.Response(
                200, request=request, headers={"content-type": media}, content=text
            )

        monkeypatch.setattr(backend.HTTPTransport, "handle_request", respond)
    _retry_post_tool_stream(llm_controller.LangChainLLMController().get_model())
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert "SUCCESS_MARKER" in json.dumps(
        bodies[1]
    ) and "RATE_LIMIT_MARKER" in json.dumps(bodies[1])


@pytest.mark.parametrize("provider,protocol", _AWS_ROUTES)
def test_aws_model_retries_failed_request_with_both_tool_results(
    monkeypatch, provider, protocol
):
    from botocore.client import BaseClient
    from botocore.exceptions import ClientError

    model_id = {
        "TYPE": provider,
        "NAME": "anthropic.claude-sonnet-4-5",
        "REGION": "us-east-1",
        "INPUT_FORMAT": protocol,
    }
    monkeypatch.setattr(llm_controller.config, "_config_data", {"MODEL_ID": model_id})
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fixture")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fixture")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    bodies = []

    def respond(self, operation, params):
        assert self.meta.config.retries["total_max_attempts"] == 1
        if provider == "bedrock":
            assert operation == "ConverseStream"
            bodies.append(params["messages"])
        else:
            assert operation == "InvokeEndpointWithResponseStream"
            payload = json.loads(params["Body"])
            bodies.append(
                payload["inputs"]
                if protocol == "text_generation"
                else payload["messages"]
            )
        if len(bodies) == 1:
            if provider == "sagemaker":
                raise ClientError(
                    {
                        "Error": {
                            "Code": "ModelError",
                            "Message": "container unavailable",
                        },
                        "OriginalStatusCode": 500,
                        "ResponseMetadata": {"HTTPStatusCode": 424},
                    },
                    operation,
                )
            raise ClientError(
                {
                    "Error": {"Code": "ServiceError", "Message": "backend restarting"},
                    "ResponseMetadata": {"HTTPStatusCode": 500},
                },
                operation,
            )
        if provider == "bedrock":
            return {
                "stream": iter(
                    [
                        {"messageStart": {"role": "assistant"}},
                        {
                            "contentBlockDelta": {
                                "contentBlockIndex": 0,
                                "delta": {"text": "RECOVERED"},
                            }
                        },
                        {"contentBlockStop": {"contentBlockIndex": 0}},
                        {"messageStop": {"stopReason": "end_turn"}},
                    ]
                )
            }
        if protocol == "text_generation":
            return {
                "Body": [
                    {"PayloadPart": {"Bytes": b'{"token":{"text":"RECOVERED"}}\n'}}
                ]
            }
        return {
            "Body": [
                {
                    "PayloadPart": {
                        "Bytes": b'{"choices":[{"delta":{"content":"RECOVERED"}}]}\n'
                    }
                }
            ]
        }

    monkeypatch.setattr(BaseClient, "_make_api_call", respond)
    _retry_post_tool_stream(llm_controller.LangChainLLMController().get_model())
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert "SUCCESS_MARKER" in json.dumps(
        bodies[1]
    ) and "RATE_LIMIT_MARKER" in json.dumps(bodies[1])
