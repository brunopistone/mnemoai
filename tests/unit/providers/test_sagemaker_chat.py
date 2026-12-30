"""SageMaker transport parsing with fake event streams, no AWS requests."""

import json
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from mnemoai.models.chat_models.sagemaker_chat import ChatSageMaker
from tests.assertions import require_instance


@pytest.mark.parametrize("fmt", ["openai_chat", "text_generation"])
@pytest.mark.parametrize(
    "configured,call,expected",
    [
        (["configured"], None, ["configured"]),
        (None, ["call"], ["call"]),
        (["configured"], ["call"], ["call"]),
        (["configured"], [], []),
        (None, None, None),
    ],
)
def test_stop_sequences_resolve_call_override_without_serializing_null(
    fmt, configured, call, expected
):
    model = ChatSageMaker.model_construct(
        endpoint_name="unused", input_format=fmt, stop=configured
    )
    payload = model._build_payload([HumanMessage(content="hello")], stop=call)
    parameters = payload if fmt == "openai_chat" else payload["parameters"]
    if expected is None:
        assert "stop" not in parameters
    else:
        assert parameters["stop"] == expected


def test_sse_frames_split_across_transport_chunks():
    payload = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'
    with patch("mnemoai.models.chat_models.sagemaker_chat.boto3.Session") as session:
        model = ChatSageMaker(endpoint_name="fake")
        assert model.profile and model.profile.get("tool_calling") is False
        session.return_value.client.return_value.invoke_endpoint_with_response_stream.return_value = {
            "Body": [
                {"PayloadPart": {"Bytes": payload[:20]}},
                {"PayloadPart": {"Bytes": payload[20:]}},
            ]
        }
        chunks = list(model._stream([HumanMessage(content="hello")]))
    assert (
        "".join(require_instance(chunk.message.content, str) for chunk in chunks)
        == "hello"
    )


def test_text_generation_prints_each_utf8_token_once_and_skips_special_tokens():
    records = [
        {"token": {"text": "caffè", "special": False}},
        {"token": {"text": " fin", "special": False}},
        {"token": {"text": "</s>", "special": True}, "generated_text": "caffè fin"},
    ]
    wire = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    ).encode()
    with patch("mnemoai.models.chat_models.sagemaker_chat.boto3.Session") as session:
        model = ChatSageMaker(endpoint_name="fake", input_format="text_generation")
        call = (
            session.return_value.client.return_value.invoke_endpoint_with_response_stream
        )
        call.return_value = {
            "Body": [{"PayloadPart": {"Bytes": bytes([b])}} for b in wire]
        }
        chunks = list(model.stream("hello"))
        assert json.loads(call.call_args.kwargs["Body"])["stream"] is True
        assert [c.content for c in chunks if c.content] == ["caffè", " fin"]


def test_text_generation_container_returning_only_final_text():
    with patch("mnemoai.models.chat_models.sagemaker_chat.boto3.Session") as session:
        model = ChatSageMaker(endpoint_name="fake", input_format="text_generation")
        call = (
            session.return_value.client.return_value.invoke_endpoint_with_response_stream
        )
        call.return_value = {
            "Body": [{"PayloadPart": {"Bytes": b'[{"generated_text":"done"}]'}}]
        }
        assert [c.content for c in model.stream("hello") if c.content] == ["done"]


@pytest.mark.parametrize("fmt", ["openai_chat", "text_generation"])
def test_wire_stream_prints_and_saves_the_same_answer(fmt, capsys):
    from mnemoai.client.agent.agent import LangGraphAgent
    from mnemoai.client.agent.response_parsing import extract_thinking, extract_visible
    from mnemoai.client.ui.turn_view import ReasoningStatus, render_conversation

    pieces = ["<thi", "nk>QA-SUMMARY</th", "ink>QA-FIRST\n", "QA-LAST"]
    records: list[dict[str, object]]
    if fmt == "openai_chat":
        records = [{"choices": [{"delta": {"content": piece}}]} for piece in pieces]
    else:
        records = [{"token": {"text": piece, "special": False}} for piece in pieces]
        records[-1]["generated_text"] = "".join(pieces)
    with patch("mnemoai.models.chat_models.sagemaker_chat.boto3.Session") as session:
        model = ChatSageMaker(endpoint_name="test", input_format=fmt)
        call = (
            session.return_value.client.return_value.invoke_endpoint_with_response_stream
        )
        call.return_value = {
            "Body": [
                {
                    "PayloadPart": {
                        "Bytes": ("data: " + json.dumps(row) + "\n\n").encode()
                    }
                }
                for row in records
            ]
        }
        agent = LangGraphAgent.__new__(LangGraphAgent)
        agent.callbacks = []
        agent.verbose = agent.styled_turn_view = True
        agent.reasoning_sink = ReasoningStatus()
        message, _ = agent._stream_once(
            model, [HumanMessage(content="test")], {}, mark_answer=True
        )

    assert extract_visible(message.content) == "QA-FIRST\nQA-LAST"
    assert extract_thinking(message) == "QA-SUMMARY"
    for transcript in (capsys.readouterr().out, render_conversation([message])):
        for marker in ("QA-SUMMARY", "QA-FIRST", "QA-LAST"):
            assert transcript.count(marker) == 1
        assert (
            transcript.index("QA-SUMMARY")
            < transcript.index("QA-FIRST")
            < transcript.index("QA-LAST")
        )


def test_streamed_and_buffered_sagemaker_answers_accept_a_legacy_implicit_opening_tag():
    from io import BytesIO

    from mnemoai.client.agent.response_parsing import extract_thinking

    # Older containers can put the closing marker after the reasoning in their first delta.
    text = "fixture summary</think>answer"
    with patch("mnemoai.models.chat_models.sagemaker_chat.boto3.Session") as session:
        model = ChatSageMaker(endpoint_name="fixture")
        client = session.return_value.client.return_value
        client.invoke_endpoint.return_value = {
            "Body": BytesIO(
                json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            )
        }
        client.invoke_endpoint_with_response_stream.return_value = {
            "Body": [
                {
                    "PayloadPart": {
                        "Bytes": json.dumps(
                            {"choices": [{"delta": {"content": text}}]}
                        ).encode()
                    }
                }
            ]
        }
        saved = model.invoke("test")
        assert (
            saved.content == "answer" and extract_thinking(saved) == "fixture summary"
        )
        chunks = list(model.stream("test"))
        assert "".join(str(c.content) for c in chunks) == "answer"
        assert "".join(extract_thinking(c) or "" for c in chunks) == "fixture summary"


def test_sagemaker_stream_surfaces_provider_error_after_partial_text():
    with patch("mnemoai.models.chat_models.sagemaker_chat.boto3.Session") as session:
        model = ChatSageMaker(endpoint_name="fixture", input_format="text_generation")
        call = (
            session.return_value.client.return_value.invoke_endpoint_with_response_stream
        )
        call.return_value = {
            "Body": [
                {"PayloadPart": {"Bytes": line}}
                for line in (
                    b"null\n",
                    b'{"token":{"text":"partial"}}\n',
                    b'{"error":"fixture outage"}\n',
                )
            ]
        }
        stream = model.stream("test")
        assert next(stream).content == "partial"
        with pytest.raises(RuntimeError, match="fixture outage"):
            next(stream)
