"""Offline regressions at the LiteLLM HTTP, terminal and session boundaries."""

import json
import re
import struct
import zlib

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from mnemoai.client.agent.agent import LangGraphAgent
from mnemoai.client.agent.message_codec import convert_strands_messages_to_langchain
from mnemoai.client.agent.response_parsing import extract_visible
from mnemoai.client.sessions.session_log import SessionLog, read_session
from mnemoai.client.ui.turn_view import ReasoningStatus, render_conversation
from mnemoai.models.controllers.llm_controller import LangChainLLMController
from mnemoai.utils.config import config


@pytest.fixture
def endpoint(monkeypatch, sdk_http_modules, tmp_path):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fixture")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fixture")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    def install(model, responder, **settings):
        monkeypatch.setattr(
            config,
            "_config_data",
            {
                "MODEL_ID": {
                    "TYPE": "litellm",
                    "NAME": model,
                    "API_KEY": "fixture",
                    "STREAM": True,
                    **settings,
                },
                "LLM": {"REQUEST_TIMEOUT": 7.5},
            },
        )
        for backend in sdk_http_modules:

            def respond(self, request, backend=backend):
                body = json.loads(request.content)
                media_type, content = responder(request, body)
                return backend.Response(
                    200,
                    request=request,
                    headers={"content-type": media_type},
                    content=content,
                )

            monkeypatch.setattr(backend.HTTPTransport, "handle_request", respond)
        return LangChainLLMController(verbose=True).get_model()

    return install


def _stream(model, messages):
    agent = LangGraphAgent.__new__(LangGraphAgent)
    agent.callbacks = []
    agent.verbose = agent.styled_turn_view = True
    agent.reasoning_sink = ReasoningStatus()
    agent._answer_displayed = False
    answer, _ = agent._stream_once(model, messages, {}, mark_answer=True)
    return answer


def _sse(events):
    return "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()


def _chat_stream(model, deltas, finish):
    events = [
        {
            "id": "fixture",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        for delta in deltas
    ]
    events.append(
        {**events[0], "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    )
    return "text/event-stream", _sse(events) + b"data: [DONE]\n\n"


@pytest.mark.parametrize("route", ["nebius/openai/gpt-oss-120b", "openai/mlx-fixture"])
def test_tool_followup_keeps_valid_wire_history_before_and_after_resume(
    endpoint, tmp_path, capsys, route
):
    @tool
    def lookup(slot: str) -> str:
        """Return the fixture label for a slot."""
        return "label-" + slot

    requests = []

    def respond(request, body):
        assert request.url.path == "/v1/chat/completions"
        requests.append(body)
        if len(requests) == 1:
            assert body["tools"][0]["function"]["name"] == lookup.name
            return _chat_stream(
                body["model"],
                [
                    {"role": "assistant", "content": ""},
                    {"reasoning_content": "Checking the label."},
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"slot":'},
                            }
                        ]
                    },
                    {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"alpha"}'}}
                        ]
                    },
                ],
                "tool_calls",
            )
        result = body["messages"][-1]
        return _chat_stream(
            body["model"],
            [
                {"role": "assistant", "content": "first line\n"},
                {"content": result["content"]},
            ],
            "stop",
        )

    def assert_tool_history(body):
        assistant, result = body["messages"][-2:]
        # Both services rejected lists containing a bare string at this point.
        assert assistant["content"] in ("", None)
        assert assistant["reasoning_content"] == "Checking the label."
        (call,) = assistant["tool_calls"]
        assert call["id"] == result["tool_call_id"] == "call-1"
        assert json.loads(call["function"]["arguments"]) == {"slot": "alpha"}
        assert result["role"] == "tool" and result["content"] == "label-alpha"

    model = endpoint(route, respond, API_BASE="https://sdk-test.invalid/v1").bind_tools(
        [lookup]
    )
    question = HumanMessage(content="Look up alpha.")
    first = _stream(model, [question])
    (call,) = first.tool_calls
    result = ToolMessage(
        content=lookup.invoke(call["args"]), name=lookup.name, tool_call_id=call["id"]
    )
    history = [question, first, result]
    session = SessionLog(cwd=str(tmp_path))
    session.log_turn(history)
    resumed = convert_strands_messages_to_langchain(
        read_session(session.path)["messages"]
    )
    capsys.readouterr()
    for messages in (history, resumed):
        answer = _stream(model, messages)
        printed = capsys.readouterr().out
        assert extract_visible(answer.content) == "first line\nlabel-alpha"
        assert printed.count("first line") == printed.count("label-alpha") == 1
    assert len(requests) == 3
    for body in requests[1:]:
        assert_tool_history(body)


def test_bedrock_output_limit_and_sampling_settings_reach_the_wire_and_agent(endpoint):
    from mnemoai.client.agent.response_parsing import was_truncated_by_tokens

    observed = {}

    def respond(request, body):
        assert request.url.path.endswith("/converse-stream")
        observed.update(
            top_p=body["inferenceConfig"].get("topP"),
            timeout=request.extensions["timeout"]["read"],
        )
        events = [
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"text": "partial"}},
            ),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "max_tokens"}),
            (
                "metadata",
                {
                    "usage": {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8},
                    "metrics": {"latencyMs": 7},
                },
            ),
        ]
        content = b"".join(
            _aws_frame(json.dumps(data).encode(), kind.encode(), b"application/json")
            for kind, data in events
        )
        return "application/vnd.amazon.eventstream", content

    model = endpoint(
        "bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        respond,
        TOP_P=0.8,
        MAX_TOKENS=3,
        EXTRA_PARAMS={"aws_region_name": "us-east-1"},
    )
    answer = _stream(model, [HumanMessage(content="test")])
    assert answer.content == "partial"
    assert was_truncated_by_tokens(answer)
    assert observed == {"top_p": 0.8, "timeout": 7.5}


def test_responses_sdk_diagnostics_stay_out_of_live_answer(
    endpoint, monkeypatch, capsys
):
    import litellm

    # Set the SDK's standalone default explicitly so another test cannot mask the bug.
    monkeypatch.setattr(litellm, "suppress_debug_info", False)

    def respond(request, body):
        assert request.url.path.endswith("/responses")
        text = "first line\nlast line"
        msg = {
            "type": "message",
            "id": "msg-1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        response = {
            "id": "resp-1",
            "object": "response",
            "created_at": 1,
            "model": "openai.gpt-5.4",
            "status": "completed",
            "output": [msg],
            "error": None,
            "incomplete_details": None,
            "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9},
        }
        if not body.get("stream"):
            return "application/json", json.dumps(response).encode()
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
            *[
                {
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": msg["id"],
                    "delta": part,
                }
                for part in ("first line\n", "last line")
            ],
            {"type": "response.output_item.done", "output_index": 0, "item": msg},
            {"type": "response.completed", "response": response},
        ]
        return "text/event-stream", _sse(
            [{**event, "sequence_number": n} for n, event in enumerate(events)]
        )

    model = endpoint(
        "openai/responses/openai.gpt-5.4",
        respond,
        API_BASE="https://sdk-test.invalid/openai/v1",
    )
    capsys.readouterr()
    answer = _stream(model, [HumanMessage(content="Print two lines")])
    plain = re.compile(r"\033\[[\d;]*m")
    expected = "● first line\nlast line"
    assert plain.sub("", capsys.readouterr().out).strip() == expected
    assert plain.sub("", render_conversation([answer])).strip() == expected


def _aws_frame(
    payload, event_type=b"PayloadPart", content_type=b"application/octet-stream"
):
    # AWS event-stream framing, including the prelude and message CRCs.
    headers = b""
    for name, value in (
        (b":message-type", b"event"),
        (b":event-type", event_type),
        (b":content-type", content_type),
    ):
        headers += (
            bytes([len(name)]) + name + b"\x07" + struct.pack("!H", len(value)) + value
        )
    prelude = struct.pack("!II", 16 + len(headers) + len(payload), len(headers))
    frame = prelude + struct.pack("!I", zlib.crc32(prelude)) + headers + payload
    return frame + struct.pack("!I", zlib.crc32(frame))


def test_sagemaker_first_token_whitespace_reaches_answer(endpoint, capsys):
    def respond(request, body):
        assert request.url.path.endswith(
            "/endpoints/fixture/invocations-response-stream"
        )
        rows = [
            _aws_frame(_sse([{"token": {"text": token}}]))
            for token in ("  first\n", "second", "<|endoftext|>")
        ]
        return "application/vnd.amazon.eventstream", b"".join(rows)

    model = endpoint(
        "sagemaker/fixture", respond, EXTRA_PARAMS={"aws_region_name": "us-east-1"}
    )
    answer = _stream(model, [HumanMessage(content="test")])
    assert answer.content == "  first\nsecond"
    assert "first\nsecond" in re.sub(r"\033\[[\d;]*m", "", capsys.readouterr().out)


def test_nlp_cloud_registered_reader_delivers_all_records(
    endpoint, monkeypatch, capsys
):
    from litellm.llms.nlp_cloud.chat import handler

    # Restore the SDK module's prior reader on fixture teardown.
    monkeypatch.setattr(
        handler, "clean_and_iterate_chunks", handler.clean_and_iterate_chunks
    )

    def respond(request, body):
        assert request.url.path.endswith("/chatdolphin/generation")
        return (
            "application/octet-stream",
            "café\0café\nlast\0café\nlast[DONE]\0".encode(),
        )

    model = endpoint("nlp_cloud/chatdolphin", respond)
    answer = _stream(model, [HumanMessage(content="test")])
    assert extract_visible(answer.content) == "café\nlast"
    assert capsys.readouterr().out.count("café") == 1


def test_oci_streams_the_answer_without_an_unsupported_usage_option(endpoint, capsys):
    from unittest.mock import Mock

    signer = Mock()
    requests = []

    def respond(request, body):
        requests.append((request.url.path, body))
        return "text/event-stream", _sse(
            [
                {
                    "message": {
                        "role": "ASSISTANT",
                        "content": [{"type": "TEXT", "text": part}],
                    },
                    "index": 0,
                }
                for part in ("first line\n", "last line")
            ]
            + [{"finishReason": "STOP", "index": 0}]
        )

    model = endpoint(
        "oci/xai.grok-3",
        respond,
        API_BASE="https://inference.generativeai.us-chicago-1.oci.oraclecloud.com",
        EXTRA_PARAMS={
            "oci_compartment_id": "fixture",
            "oci_region": "us-chicago-1",
            "oci_signer": signer,
        },
    )
    answer = _stream(model, [HumanMessage(content="test")])
    assert extract_visible(answer.content) == "first line\nlast line"
    assert "first line\nlast line" in re.sub(
        r"\033\[[\d;]*m", "", capsys.readouterr().out
    )
    (request,) = requests
    assert request[0].endswith("/actions/chat")
    assert request[1]["chatRequest"]["isStream"] is True
    signer.do_request_sign.assert_called_once()
