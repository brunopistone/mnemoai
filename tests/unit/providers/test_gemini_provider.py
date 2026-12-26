"""Gemini through the shared model controllers, request budget, and setup UI."""

import base64
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from mnemoai.client import doctor, provider_status
from mnemoai.client.agent import message_codec, response_parsing
from mnemoai.client.context.request_budget import RequestBudget
from mnemoai.models.chat_models.chat_gemini import ChatGemini
from mnemoai.models.controllers.embeddings_controller import EmbeddingsController
from mnemoai.models.controllers.llm_controller import LangChainLLMController
from mnemoai.models.controllers.vision_model_controller import VisionModelController
from mnemoai.models.providers import gemini
from mnemoai.utils import configurator
from mnemoai.utils.config import config


@pytest.fixture
def settings(tmp_path, monkeypatch):
    key_file = tmp_path / "Gemini key.txt"
    key_file.write_text("test-file-key\n")
    model = {
        "TYPE": "gemini",
        "NAME": gemini.DEFAULT_CHAT_MODEL,
        "API_KEY_FILE": str(key_file),
    }
    doc = {
        "MODEL_ID": dict(model),
        "VISION_MODEL_ID": dict(model),
        "LLM": {"REQUEST_TIMEOUT": 3.75},
        "RAG": {
            "EMBED_MODEL_ID": {
                **model,
                "NAME": gemini.DEFAULT_EMBED_MODEL,
                "DIMENSION": 2,
            }
        },
        "MAX_CONVERSATION_TOKENS": 65536,
    }
    monkeypatch.setattr(config, "_config_data", doc)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    return doc


def test_chat_vision_and_area_use_normal_dispatch(settings):
    settings["MODEL_ID"].update(
        STREAM=False, MAX_TOKENS=900, TOP_P=0.8, REASONING_EFFORT="low"
    )
    controller = LangChainLLMController()
    model = controller.get_model()
    assert isinstance(model, ChatGemini)
    assert model is controller.get_model()
    assert model.disable_streaming and model.max_output_tokens == 900
    assert model.top_p == 0.8 and model.timeout == 3.75 and model.max_retries == 1
    assert model.reasoning_effort == "low" and model.vertexai is False
    assert (
        model.google_api_key
        and model.google_api_key.get_secret_value() == "test-file-key"
    )
    assert model.use_interactions_api is False
    aux = controller.build_non_reasoning_model(
        overrides={"NAME": "models/gemini-3.1-flash-lite"}
    )
    assert isinstance(aux, ChatGemini) and aux.model == "gemini-3.1-flash-lite"
    assert aux.reasoning_effort is None and model.reasoning_effort == "low"
    vision = VisionModelController().get_model()
    assert isinstance(vision, ChatGemini) and vision.vertexai is False


def test_provider_switch_never_inherits_other_credentials(settings, monkeypatch):
    settings["MODEL_ID"].update(
        TYPE="openai", API_KEY="other-provider", API_BASE="https://other.invalid/v1"
    )
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    model = LangChainLLMController().build_model_variant(
        {"TYPE": "gemini", "NAME": gemini.DEFAULT_CHAT_MODEL}
    )
    assert isinstance(model, ChatGemini) and model.google_api_key
    assert model.google_api_key.get_secret_value() == "gemini-env"
    assert model.base_url == gemini.ORIGIN
    assert "API_KEY_FILE" not in provider_status.effective_settings(
        {
            **settings,
            "MODEL_ID": {**settings["MODEL_ID"], "TYPE": "gemini"},
            "AREA_MODELS": {"ROUTER": {"TYPE": "openai", "NAME": "other"}},
        },
        "ROUTER",
    )


def test_credentials_and_diagnostics_are_redacted(settings, monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-secret")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        gemini.api_key({})
    assert gemini.api_key({"API_KEY": "explicit"}) == "explicit"
    monkeypatch.setenv("GOOGLE_API_KEY", "google-env")
    assert gemini.api_key({}) == "google-env"
    with pytest.raises(ValueError, match="API_KEY_FILE"):
        gemini.api_key({"API_KEY_FILE": str(tmp_path / "missing")})
    assert "test-file-key" not in provider_status.model_inspection(
        settings, discover=False
    )
    assert doctor._credentials_check("gemini", settings["MODEL_ID"]).status == doctor.OK


def test_catalog_pages_are_authenticated_and_role_filtered(settings, monkeypatch):
    calls = []

    def get(url, *, headers, params, **kwargs):
        assert url == gemini.MODELS_URL and headers == {
            "x-goog-api-key": "test-file-key"
        }
        page = params.get("pageToken")
        calls.append(page)
        rows = (
            [
                {
                    "name": "models/gemini-3.5-flash",
                    "supportedGenerationMethods": ["generateContent"],
                    "inputTokenLimit": 1048576,
                    "thinking": True,
                }
            ]
            if not page
            else [
                {
                    "name": "models/gemini-embedding-2",
                    "supportedGenerationMethods": ["embedContent"],
                },
                {
                    "name": "models/lyria-pro",
                    "supportedGenerationMethods": ["generateContent"],
                },
            ]
        )
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"models": rows, **({} if page else {"nextPageToken": "second"})},
        )

    monkeypatch.setattr(httpx, "get", get)
    by_id = {row.name: row for row in provider_status.catalog(settings["MODEL_ID"])}
    assert calls == [None, "second"]
    assert by_id["gemini-3.5-flash"].supports("VISION_MODEL_ID")
    assert by_id["gemini-3.5-flash"].context == 1048576
    assert by_id["gemini-embedding-2"].supports("EMBED_MODEL_ID")
    assert not by_id["lyria-pro"].supports("MODEL_ID")


def test_count_entire_routed_gemini_request_and_fallback(settings, monkeypatch):
    @tool
    def lookup(item: str) -> str:
        """Read the sample item."""
        return item

    model = LangChainLLMController().get_model().bind_tools([lookup])
    budget = RequestBudget()
    messages = [
        SystemMessage(content="Stay concise."),
        HumanMessage(content="Look up X."),
    ]

    def count(url, *, headers, json, **kwargs):
        assert url.endswith(":countTokens")
        assert headers["x-goog-api-key"] == "test-file-key"
        body = json["generateContentRequest"]
        assert body["contents"][0]["parts"][0]["text"] == "Look up X."
        assert body["systemInstruction"]["parts"][0]["text"] == "Stay concise."
        assert body["tools"][0]["functionDeclarations"][0]["name"] == "lookup"
        assert "test-file-key" not in str(body)
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"totalTokens": 130}
        )

    monkeypatch.setattr(httpx, "post", count)
    measured = budget.measure(messages, [lookup], bound_model=model)
    assert measured["native"] and measured["estimated_input"] == 130
    monkeypatch.setattr(httpx, "post", Mock(side_effect=httpx.ConnectError("Offline")))
    assert not budget.measure(messages, [lookup], bound_model=model)["native"]
    budget.observe(141)
    assert budget.last and budget.last["reported_input"] == 141


def test_embeddings_batch_preserves_individual_inputs(settings, monkeypatch):
    client = EmbeddingsController()
    batches = []

    def post(self, url, *, json, **kwargs):
        assert (
            self.headers["x-goog-api-key"] == "test-file-key"
            and ":batchEmbedContents" in url
        )
        requests = json["requests"]
        batches.append(len(requests))
        assert all(r["outputDimensionality"] == 2 for r in requests)
        rows = [
            {"values": [float(r["content"]["parts"][0]["text"]), 1.0]} for r in requests
        ]
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"embeddings": rows}
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    vectors = client.embed([str(i) for i in range(101)])
    assert batches == [100, 1] and vectors[:, 0].tolist() == list(range(101))
    assert client.embed([]).shape == (0, 2)


def test_signed_tool_calls_round_trip_without_changing_the_visible_answer():
    sig = base64.b64encode(b"synthetic opaque metadata").decode()
    key = "__gemini_function_call_thought_signatures__"
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "summary", "signature": sig},
            {
                "type": "text",
                "text": "Looking up the item.",
                "extras": {"signature": sig},
            },
        ],
        tool_calls=[
            {"name": "lookup", "id": "a", "args": {"item": "x"}},
            {"name": "lookup", "id": "b", "args": {"item": "y"}},
        ],
        additional_kwargs={key: {"a": sig, "b": sig}},
        response_metadata={"model_provider": "google_genai"},
    )
    history = [message, ToolMessage(content="result", tool_call_id="a", name="lookup")]
    saved = message_codec.convert_langchain_messages_to_strands(history)
    restored = message_codec.convert_strands_messages_to_langchain(
        json.loads(json.dumps(saved))
    )
    assert (
        restored[0].content == message.content
        and restored[0].additional_kwargs[key] == message.additional_kwargs[key]
    )
    assert message_codec.convert_langchain_messages_to_strands(restored) == saved
    assert (
        response_parsing.extract_visible(restored[0].content) == "Looking up the item."
    )
    assert response_parsing.was_truncated_by_tokens(
        AIMessage(content="", response_metadata={"finish_reason": "MAX_TOKENS"})
    )


def test_setup_template_and_vision_copy_do_not_retain_old_key(settings):
    template = (
        Path(gemini.__file__).parents[2] / "utils" / "config.yaml.gemini.example"
    ).read_text()
    parsed = yaml.safe_load(template)
    assert (
        parsed["MODEL_ID"]["TYPE"]
        == parsed["VISION_MODEL_ID"]["TYPE"]
        == parsed["RAG"]["EMBED_MODEL_ID"]["TYPE"]
        == "gemini"
    )
    setup = yaml.safe_dump(
        {
            "MODEL_ID": settings["MODEL_ID"],
            "VISION_MODEL_ID": {
                "TYPE": "openai",
                "API_BASE": "https://other.invalid",
                "API_KEY": "old",
            },
        }
    )
    vision = yaml.safe_load(configurator._copy_chat_to_vision(setup))["VISION_MODEL_ID"]
    assert (
        vision["API_KEY_FILE"] == settings["MODEL_ID"]["API_KEY_FILE"]
        and "API_KEY" not in vision
        and "API_BASE" not in vision
    )


def test_first_run_with_key_file_and_default_embeddings(
    settings, monkeypatch, tmp_path
):
    path = tmp_path / "config.yaml"
    key_file = settings["MODEL_ID"]["API_KEY_FILE"]
    monkeypatch.setattr(configurator, "_is_tty", lambda: False)
    monkeypatch.setattr(
        configurator,
        "_ask_choice",
        lambda prompt, valid, default=None, **kw: (
            "10"
            if prompt == "Choose your LLM provider"
            else "off"
            if prompt == "Web search provider"
            else default
        ),
    )

    def answer(prompt, default=None, **kwargs):
        if prompt == "Chat model name":
            return gemini.DEFAULT_CHAT_MODEL
        if prompt.startswith("Gemini API key file"):
            return key_file
        return default or ""

    monkeypatch.setattr(configurator, "_ask", answer)
    monkeypatch.setattr(
        configurator,
        "_ask_bool",
        lambda prompt, default=True, **kw: (
            False if prompt.startswith("Configure an embeddings model") else default
        ),
    )
    monkeypatch.setattr(
        configurator, "_ask_number", lambda prompt, **kw: kw.get("default")
    )
    assert configurator._run_configurator(path) == path
    document = yaml.safe_load(path.read_text())
    for section in (
        document["MODEL_ID"],
        document["VISION_MODEL_ID"],
        document["RAG"]["EMBED_MODEL_ID"],
    ):
        assert section["TYPE"] == "gemini" and section["API_KEY_FILE"] == key_file
    assert "test-file-key" not in path.read_text()
