"""Rendering, saving and resuming the same provider chunks must agree."""

import re

import pytest
from langchain_core.messages import AIMessageChunk

from mnemoai.client.agent.agent import LangGraphAgent
from mnemoai.client.agent.message_codec import (
    convert_langchain_messages_to_strands,
    convert_strands_messages_to_langchain,
)
from mnemoai.client.agent.response_parsing import extract_thinking, extract_visible
from mnemoai.client.sessions.session_log import SessionLog, read_session
from mnemoai.client.ui.streaming_callback import StreamingCallbackHandler
from mnemoai.client.ui.turn_view import ReasoningStatus, render_conversation
from mnemoai.models.chat_models.tagged_stream import split_tagged_stream


def _plain(text):
    return re.sub(r"\033\[[0-9;]*m", "", text)


@pytest.mark.parametrize("provider", ["google_genai", "litellm"])
def test_mixed_content_prints_and_replays_the_complete_answer(
    provider, capsys, tmp_path, monkeypatch
):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "home"))
    answer = ["first line\n", {"type": "text", "text": "last line"}]
    thought = {"type": "thinking", "thinking": "early summary"}
    late = {"type": "reasoning", "reasoning": "late summary"}
    chunks = [
        AIMessageChunk(
            content=[thought], response_metadata={"model_provider": provider}
        ),
        AIMessageChunk(content=answer),
        AIMessageChunk(content=[late]),
    ]

    class Model:
        def stream(self, messages, config):
            yield from chunks

    agent = LangGraphAgent.__new__(LangGraphAgent)
    agent.verbose = agent.styled_turn_view = True
    agent.callbacks = []
    agent.reasoning_sink = ReasoningStatus()
    message, _ = agent._stream_once(Model(), [], {}, mark_answer=True)
    live = _plain(capsys.readouterr().out)
    assert (
        live.count("early summary")
        == live.count("first line")
        == live.count("last line")
        == 1
    )
    assert (
        live.index("early summary") < live.index("first line") < live.index("last line")
    )
    assert "late summary" not in live
    assert extract_visible(message.content) == "first line\nlast line"
    session = SessionLog(cwd=str(tmp_path))
    session.log_turn([message])
    saved = read_session(session.path)["messages"]
    restored = convert_strands_messages_to_langchain(saved)
    replay = _plain(render_conversation(restored))
    for marker in ("early summary", "late summary", "first line", "last line"):
        assert replay.count(marker) == 1
    assert (
        replay.index("late summary")
        < replay.index("first line")
        < replay.index("last line")
    )
    assert StreamingCallbackHandler._chunk_has_visible_text(
        AIMessageChunk(content=["first"]), ""
    )
    assert not StreamingCallbackHandler._chunk_has_visible_text(
        AIMessageChunk(content=[{"type": "tool_result", "text": "tool payload"}]), ""
    )


@pytest.mark.parametrize("tag", ["think", "Thinking"])
def test_raw_reasoning_envelope_survives_every_chunk_boundary(tag):
    reasoning = "synthetic İ < markup"
    answer = "first\n  second; literal <think>example</think>"
    raw = f"<{tag}>{reasoning}</{tag}>{answer}"
    for split in range(len(raw) + 1):
        parts = [
            AIMessageChunk(content=raw[:split]),
            AIMessageChunk(content=raw[split:]),
        ]
        chunks = list(split_tagged_stream(parts))
        assert "".join(str(c.content) for c in chunks) == answer
        assert (
            "".join(c.additional_kwargs.get("reasoning_content", "") for c in chunks)
            == reasoning
        )
    assert extract_visible(answer) == answer


@pytest.mark.parametrize(
    "raw", ["<", "  <thi", "<div>sample</div>", "answer </think>", "plain"]
)
def test_ordinary_text_and_unfinished_tag_prefixes_are_lossless(raw):
    chunks = list(split_tagged_stream(AIMessageChunk(content=c) for c in raw))
    assert "".join(str(c.content) for c in chunks) == raw


def test_unclosed_reasoning_and_terminal_usage_are_preserved():
    chunks = list(
        split_tagged_stream(
            [
                AIMessageChunk(content="<think>sample</th"),
                AIMessageChunk(
                    content="",
                    usage_metadata={
                        "input_tokens": 2,
                        "output_tokens": 1,
                        "total_tokens": 3,
                    },
                ),
            ]
        )
    )
    assert not any(c.content for c in chunks)
    assert "".join(extract_thinking(c) or "" for c in chunks) == "sample</th"
    assert any(c.usage_metadata for c in chunks)


def test_responses_refusal_is_visible_in_live_and_saved_output():
    from mnemoai.client.agent.response_parsing import extract_content

    text = "I can't provide that result."
    message = AIMessageChunk(content=[{"type": "refusal", "refusal": text}])
    assert extract_content(message) == (text, "")
    assert extract_visible(message.content) == text
    restored = convert_strands_messages_to_langchain(
        convert_langchain_messages_to_strands([message])
    )
    assert render_conversation(restored).count(text) == 1


@pytest.mark.parametrize(
    "prefix,visible,thought",
    [("<th", "<th", ""), ("<think>checking</th", "", "checking</th")],
)
def test_native_content_after_partial_tag_keeps_pending_text_and_metadata(
    prefix, visible, thought
):
    from mnemoai.client.agent.response_parsing import extract_content

    signed = AIMessageChunk(
        content=[{"type": "text", "text": "done", "extras": {"signature": "fixture"}}]
    )
    out = list(split_tagged_stream([AIMessageChunk(content=prefix), signed]))
    parts = [extract_content(chunk) for chunk in out]
    assert "".join(answer for answer, _ in parts) == visible + "done"
    assert "".join(reasoning for _, reasoning in parts) == thought
    assert out[-1] is signed


def test_closing_tag_only_at_start_leaves_literal_tags_in_answer():
    chunks = [
        AIMessageChunk(content=s) for s in ("</thi", "nking>", "use </thinking> here")
    ]
    assert (
        "".join(str(c.content) for c in split_tagged_stream(chunks))
        == "use </thinking> here"
    )


def test_replay_displays_legacy_tagged_answer_and_mixed_user_content():
    from langchain_core.messages import AIMessage, HumanMessage

    user = HumanMessage(
        content=[
            "Read ",
            {"type": "text", "text": "this."},
            {"type": "image_url", "image_url": {"url": "unused"}},
        ]
    )
    answer = AIMessage(content="<thinking>original summary</thinking>original answer")
    replay = _plain(render_conversation([user, answer]))
    assert (
        replay.index("Read this.")
        < replay.index("original summary")
        < replay.index("original answer")
    )
    assert replay.count("original summary") == 1 and "<thinking>" not in replay
    assert "unused" not in replay


def test_unrecognized_entries_in_old_content_lists_preserve_neighboring_text():
    assert extract_visible(["first", None, 42, {"text": " last"}]) == "first last"
