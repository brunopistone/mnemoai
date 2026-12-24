"""Unit tests for the tool-pair sanitizer (LangGraphAgent._sanitize_tool_pairs).

A tool exchange must stay paired: every assistant tool_call needs a matching
ToolMessage and vice-versa. An orphan on either side makes strict providers
(OpenAI Responses API) reject the whole request:
  - orphaned result -> "No tool call found for function call output …"
  - orphaned call   -> "No tool output found for function call …"
Once an orphan is persisted in agent.messages it breaks every subsequent turn,
so the sanitizer repairs the list before each model call (and in compaction).
"""

import copy

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from mnemoai.client.agent.agent import LangGraphAgent
from tests.assertions import require_instance

S = LangGraphAgent._sanitize_tool_pairs


def _call(*ids, text=""):
    m = AIMessage(content=text)
    m.tool_calls = [
        {"name": "x", "args": {}, "id": i, "type": "tool_call"} for i in ids
    ]
    return m


def _result(call_id, content="ok"):
    return ToolMessage(content=content, tool_call_id=call_id, name="x")


def _types(msgs):
    return [type(m).__name__ for m in msgs]


def test_valid_pair_is_unchanged():
    msgs = [_call("c0"), _result("c0"), AIMessage(content="done")]
    out = S(msgs)
    assert _types(out) == ["AIMessage", "ToolMessage", "AIMessage"]
    assert isinstance(out[0], AIMessage)
    assert out[0].tool_calls[0]["id"] == "c0"


def test_orphaned_call_with_no_text_is_dropped():
    msgs = [HumanMessage(content="hi"), _call("c0")]
    out = S(msgs)
    assert _types(out) == ["HumanMessage"]


def test_orphaned_call_with_text_keeps_text_strips_call():
    msgs: list[BaseMessage] = [_call("c0", text="partial answer")]
    out = S(msgs)
    assert len(out) == 1
    assert out[0].content == "partial answer"
    assert isinstance(out[0], AIMessage)
    assert out[0].tool_calls == []


def test_orphaned_result_is_dropped():
    msgs = [HumanMessage(content="hi"), _result("c9"), AIMessage(content="x")]
    out = S(msgs)
    assert _types(out) == ["HumanMessage", "AIMessage"]


def test_partial_orphan_keeps_only_matched_call():
    # One assistant turn with two calls; only one has a result.
    msgs = [_call("a", "b"), _result("a")]
    out = S(msgs)
    assert len(out) == 2
    assert isinstance(out[0], AIMessage)
    assert [c["id"] for c in out[0].tool_calls] == ["a"]
    assert isinstance(out[1], ToolMessage)


def test_clean_conversation_passes_through():
    msgs = [
        SystemMessage(content="sys"),
        HumanMessage(content="q"),
        AIMessage(content="a"),
    ]
    out = S(msgs)
    assert _types(out) == ["SystemMessage", "HumanMessage", "AIMessage"]


def test_does_not_mutate_input():
    original = _call("a", "b")
    msgs = [original, _result("a")]
    S(msgs)
    # Original message still has BOTH calls (sanitizer returns copies).
    assert [c["id"] for c in original.tool_calls] == ["a", "b"]


def test_multiple_orphans_mixed_with_valid():
    msgs = [
        HumanMessage(content="q"),
        _call("good"),
        _result("good"),
        _call("orphan_call"),  # no result -> dropped
        _result("orphan_result"),  # no call -> dropped
        AIMessage(content="final"),
    ]
    out = S(msgs)
    # good pair + the two bracketing messages survive; both orphans gone.
    assert _types(out) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert isinstance(out[1], AIMessage)
    assert out[1].tool_calls[0]["id"] == "good"


def _native_call(call_id, shape):
    if shape == "tool_use":
        return {"type": shape, "id": call_id, "name": "x", "input": {}}
    if shape == "toolUse":
        return {"toolUse": {"toolUseId": call_id, "name": "x", "input": {}}}
    if shape == "tool_call":
        return {"type": shape, "id": call_id, "name": "x", "args": {}}
    return {
        "type": shape,
        "call_id": call_id,
        "id": f"item_{call_id}",
        "name": "x",
        "arguments": "{}",
    }


@pytest.mark.parametrize(
    "shape", ["tool_use", "toolUse", "tool_call", "function_call", "custom_tool_call"]
)
@pytest.mark.parametrize("normalized", [False, True], ids=["native-only", "duplicated"])
def test_native_calls_are_paired_even_without_normalized_calls(shape, normalized):
    content = [
        {"type": "text", "text": "progress"},
        _native_call("good", shape),
        _native_call("unanswered", shape),
    ]
    ai = AIMessage(content=content)
    if normalized:
        ai.tool_calls = _call("good", "unanswered").tool_calls
    before = copy.deepcopy(ai)
    result = _result("good")
    out = S([ai, result])
    assert out[0].content == content[:2]
    assert isinstance(out[0], AIMessage)
    assert out[0].tool_calls == (_call("good").tool_calls if normalized else [])
    assert out[1] is result
    assert ai == before
    assert S(out)[0] is out[0], "repair must be idempotent"


@pytest.mark.parametrize("shape", ["tool_use", "toolUse", "tool_call", "function_call"])
def test_orphan_native_call_only_message_is_dropped(shape):
    assert S([AIMessage(content=[_native_call("pending", shape)])]) == []


@pytest.mark.parametrize("surviving", [False, True])
def test_openai_raw_calls_and_stream_chunks_cannot_resurrect_removed_calls(surviving):
    ids = ["good", "pending"] if surviving else ["pending"]
    ai = AIMessageChunk(
        content="progress",
        additional_kwargs={
            "reasoning_content": "keep this",
            "tool_calls": [
                {
                    "id": ident,
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                }
                for ident in ids
            ],
        },
        tool_call_chunks=[
            {"id": ident, "name": "x", "args": "{}", "index": i}
            for i, ident in enumerate(ids)
        ],
    )
    before = copy.deepcopy(ai)
    out = S([ai, _result("good")] if surviving else [ai])
    expected = ["good"] if surviving else []
    assert isinstance(out[0], AIMessage)
    assert [c["id"] for c in out[0].tool_calls] == expected
    assert isinstance(out[0], AIMessageChunk)
    assert [c["id"] for c in out[0].tool_call_chunks] == expected
    assert [c["id"] for c in out[0].additional_kwargs.get("tool_calls", [])] == expected
    assert out[0].additional_kwargs["reasoning_content"] == "keep this"
    # Revalidation must not re-create the call from stale chunk/raw fields.
    rebuilt = AIMessageChunk.model_validate(out[0].model_dump())
    assert [c["id"] for c in rebuilt.tool_calls] == expected
    assert ai == before


def test_unanswered_invalid_calls_are_removed_too():
    ai = AIMessage(
        content="progress",
        invalid_tool_calls=[
            {"id": "pending", "name": "x", "args": "{", "error": "partial"}
        ],
    )
    result = S([ai])[0]
    assert isinstance(result, AIMessage)
    assert result.invalid_tool_calls == []
    assert ai.invalid_tool_calls


def test_bedrock_serialized_request_has_no_unanswered_tool_use():
    # Test the real adapter, not just tool_calls: it upserts that field but also
    # sends tool_use blocks already in content, which hid the original defect.
    adapter = pytest.importorskip("langchain_aws.chat_models.bedrock_converse")
    ai = AIMessage(
        content=[_native_call("good", "tool_use"), _native_call("pending", "tool_use")],
        tool_calls=_call("good", "pending").tool_calls,
    )
    wire, _ = adapter._messages_to_bedrock(
        S(
            [
                HumanMessage(content="task"),
                ai,
                _result("good"),
                HumanMessage(content="continue"),
            ]
        )
    )
    calls = [
        b["toolUse"]["toolUseId"] for m in wire for b in m["content"] if "toolUse" in b
    ]
    results = [
        b["toolResult"]["toolUseId"]
        for m in wire
        for b in m["content"]
        if "toolResult" in b
    ]
    assert calls == results == ["good"]


def test_openai_responses_serialized_request_has_no_unanswered_function_call():
    adapter = pytest.importorskip("langchain_openai.chat_models.base")
    ai = AIMessage(
        content=[
            _native_call("good", "function_call"),
            _native_call("pending", "function_call"),
        ],
        tool_calls=_call("good", "pending").tool_calls,
    )
    wire = adapter._construct_responses_api_input(
        S(
            [
                HumanMessage(content="task"),
                ai,
                _result("good"),
                HumanMessage(content="continue"),
            ]
        )
    )
    calls = [b["call_id"] for b in wire if b.get("type") == "function_call"]
    results = [b["call_id"] for b in wire if b.get("type") == "function_call_output"]
    assert calls == results == ["good"]


def test_provider_managed_calls_and_signed_reasoning_are_not_client_orphans():
    # Provider-executed tools need no local ToolMessage; neither do reasoning
    # chain items. Repair must not strip these unrelated capabilities.
    blocks = [
        {"type": "thinking", "thinking": "reasoned", "signature": "sig"},
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "encrypted"},
        {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}},
        {"type": "web_search_call", "id": "ws_1", "status": "completed"},
        {"type": "image_generation_call", "id": "img_1"},
    ]
    ai = AIMessage(content=blocks + [_native_call("pending", "tool_use")])
    assert S([ai])[0].content == blocks


# --- malformed thinking-block stripping (Anthropic extended thinking) --------
# A thinking block missing its inner `thinking` text makes Anthropic reject the
# whole request ("messages.N.content.M.thinking.thinking: Field required"). Such
# a block can enter history via a cut-short stream or a mid-session model switch;
# the sanitizer drops only the invalid block, leaving healthy content intact.


def test_signed_empty_thinking_block_normalized_not_dropped():
    # A signature-bearing block whose inner text was lost in accumulation is
    # NORMALIZED (thinking:"") and KEPT — dropping it would strip the signature
    # and (on a tool-use turn) break Anthropic's thinking-first ordering.
    bad = AIMessage(
        content=[
            {"type": "thinking", "thinking": "", "signature": "sig"},  # empty inner
            {"type": "text", "text": "the answer"},
        ]
    )
    out = S([bad])
    blocks = require_instance(out[0].content, list)
    assert {"type": "text", "text": "the answer"} in blocks
    thinking = [
        b for b in blocks if require_instance(b, dict).get("type") == "thinking"
    ]
    assert len(thinking) == 1  # kept
    block = require_instance(thinking[0], dict)
    assert block.get("thinking") == "" and block["signature"] == "sig"


def test_valid_thinking_block_preserved():
    good = AIMessage(
        content=[
            {"type": "thinking", "thinking": "let me reason", "signature": "sig"},
            {"type": "text", "text": "answer"},
        ]
    )
    out = S([good])
    assert out[0] is good  # unchanged object (no rebuild when nothing dropped)


def test_missing_inner_thinking_key_normalized():
    # Signature present, no `thinking` key at all → inject thinking:"" and keep
    # the signed block (Anthropic needs the signature to replay the turn).
    bad = AIMessage(
        content=[
            {"type": "thinking", "signature": "sig"},  # no `thinking` key at all
            {"type": "text", "text": "answer"},
        ]
    )
    out = S([bad])
    thinking = [
        b for b in out[0].content if require_instance(b, dict).get("type") == "thinking"
    ]
    assert len(thinking) == 1
    block = require_instance(thinking[0], dict)
    assert block.get("thinking") == "" and block["signature"] == "sig"


def test_unsignable_thinking_stub_dropped():
    # NEITHER text NOR signature → an unsendable stub → dropped.
    bad = AIMessage(
        content=[
            {"type": "thinking"},
            {"type": "text", "text": "answer"},
        ]
    )
    out = S([bad])
    assert not any(
        require_instance(b, dict).get("type") == "thinking" for b in out[0].content
    )
    assert any(require_instance(b, dict).get("type") == "text" for b in out[0].content)


def test_plain_string_content_untouched():
    m = AIMessage(content="just text")
    out = S([m])
    assert out[0] is m and out[0].content == "just text"


def test_malformed_thinking_with_tool_call_still_pairs():
    # A reasoning turn that made a tool call: strip the bad thinking block but
    # keep the tool pair intact.
    ai = AIMessage(content=[{"type": "thinking", "thinking": "  "}])
    ai.tool_calls = [{"name": "x", "args": {}, "id": "c0", "type": "tool_call"}]
    out = S([ai, _result("c0")])
    assert _types(out) == ["AIMessage", "ToolMessage"]
    assert not any(
        isinstance(b, dict) and b.get("type") == "thinking" for b in out[0].content
    )
    assert isinstance(out[0], AIMessage)
    assert out[0].tool_calls[0]["id"] == "c0"  # tool pair preserved
