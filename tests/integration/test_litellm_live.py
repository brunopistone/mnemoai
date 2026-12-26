"""Check the selected LiteLLM backend through streaming, tools and session replay."""

import json
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import tool

from mnemoai.client.agent.message_codec import (
    convert_langchain_messages_to_strands,
    convert_strands_messages_to_langchain,
)
from mnemoai.client.agent.response_parsing import extract_visible
from mnemoai.models.controllers.llm_controller import LangChainLLMController
from mnemoai.utils.config import config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        (config.get("MODEL_ID", {}) or {}).get("TYPE") != "litellm",
        reason="requires an explicitly configured tool-capable LiteLLM backend",
    ),
]


def test_litellm_streamed_tool_followup_before_and_after_resume(live_client):
    marker = "LABEL-" + uuid4().hex[:10]

    @tool
    def read_label(slot: str) -> str:
        """Look up the label in the requested slot."""
        return marker

    model = LangChainLLMController(verbose=True).get_model().bind_tools([read_label])
    history = [
        HumanMessage(
            content="Use read_label for slot alpha, then reply with exactly its label."
        )
    ]

    def stream(messages) -> AIMessage:
        chunks = iter(model.stream(messages))
        message = next(chunks)
        assert isinstance(message, AIMessage)
        for chunk in chunks:
            assert isinstance(message, AIMessageChunk) and isinstance(
                chunk, AIMessageChunk
            )
            message += chunk
        return message

    call_message = stream(history)
    (call,) = call_message.tool_calls
    assert call["name"] == read_label.name
    result = ToolMessage(
        content=read_label.invoke(call["args"]),
        name=read_label.name,
        tool_call_id=call["id"],
    )
    messages = [*history, call_message, result]
    saved = json.loads(json.dumps(convert_langchain_messages_to_strands(messages)))
    for conversation in (messages, convert_strands_messages_to_langchain(saved)):
        assert extract_visible(stream(conversation).content).count(marker) == 1
