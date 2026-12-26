"""Run with an AI Studio profile to exercise the native provider end to end."""

import io
import json

import numpy as np
import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from PIL import Image

from mnemoai.client.agent import message_codec, response_parsing
from mnemoai.client.context.request_budget import RequestBudget
from mnemoai.models.controllers.embeddings_controller import EmbeddingsController
from mnemoai.models.controllers.vision_model_controller import VisionModelController
from mnemoai.models.providers import gemini
from mnemoai.utils.config import config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        (config.get("MODEL_ID", {}) or {}).get("TYPE") != "gemini",
        reason="requires a configured Gemini Developer API profile",
    ),
]


def test_gemini_streamed_tool_and_restored_followup(live_client):
    @tool
    def lookup(item: str) -> str:
        """Return the synthetic item's marker."""
        return "ORCHID"

    model = live_client.llm_controller.get_model().bind_tools([lookup])
    messages = [
        SystemMessage(
            content="Use lookup to obtain the marker. Then reply with just its value."
        ),
        HumanMessage(content="What is the marker for item Alpha?"),
    ]
    budget = RequestBudget()
    row = budget.measure(messages, [lookup], bound_model=model)
    chunks = iter(model.stream(messages))
    answer = next(chunks)
    for chunk in chunks:
        answer += chunk
    assert answer.usage_metadata and answer.tool_calls
    measured = answer.usage_metadata["input_tokens"]
    assert measured > 0 and row["native"]
    assert abs(row["estimated_input"] - measured) / measured <= 0.10
    call = answer.tool_calls[0]
    assert call["name"] == lookup.name
    messages.extend(
        [
            answer,
            ToolMessage(
                content=lookup.invoke(call["args"]),
                name=lookup.name,
                tool_call_id=call["id"],
            ),
        ]
    )
    saved = json.loads(
        json.dumps(message_codec.convert_langchain_messages_to_strands(messages))
    )
    response = model.invoke(message_codec.convert_strands_messages_to_langchain(saved))
    assert "ORCHID" in response_parsing.extract_visible(response.content).upper()
    assert (
        response.usage_metadata and response.usage_metadata["input_tokens"] > measured
    )


def test_gemini_vision_and_embeddings(live_client, monkeypatch):
    settings = config.get("MODEL_ID", {})
    monkeypatch.setitem(config._config_data, "VISION_MODEL_ID", dict(settings))
    data = io.BytesIO()
    Image.new("RGB", (32, 32), (240, 0, 0)).save(data, format="PNG")
    result = VisionModelController().describe_image(
        "Name the dominant color in English.", data.getvalue()
    )
    assert "red" in result.lower()
    embeddings = EmbeddingsController(
        {**settings, "NAME": gemini.DEFAULT_EMBED_MODEL, "DIMENSION": 768}
    )
    vectors = embeddings.embed(["A synthetic violet flower.", "A synthetic rocket."])
    assert vectors.shape == (2, 768) and np.isfinite(vectors).all()
    assert not np.array_equal(vectors[0], vectors[1])
