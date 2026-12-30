"""Ollama runtime settings must reach real SDK request bodies, without network."""

import json

import pytest
import yaml
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from mnemoai.client.agent.message_codec import (
    convert_langchain_messages_to_strands,
    convert_strands_messages_to_langchain,
)
from mnemoai.models.chat_models.chat_ollama_wrapper import ChatOllamaWrapper
from mnemoai.models.controllers.embeddings_controller import EmbeddingsController
from mnemoai.models.controllers.llm_controller import LangChainLLMController
from mnemoai.models.controllers.vision_model_controller import VisionModelController
from mnemoai.utils.config import config
from tests.assertions import require_instance

_UNSET = object()


@pytest.fixture
def ollama_requests(monkeypatch, sdk_http_modules):
    requests = []

    for module in sdk_http_modules:

        def respond(request, http=module):
            body = json.loads(request.content)
            if request.url.path == "/api/show":
                return http.Response(200, request=request, json={"capabilities": ["vision"]})
            requests.append((request.url.path, body))
            if request.url.path == "/api/embed":
                response = {
                    "model": body["model"],
                    "embeddings": [[1.0, 0.0] for _ in body["input"]],
                }
            else:
                assert request.url.path == "/api/chat"
                response = {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "OK"},
                    "done": True,
                }
            return http.Response(
                200,
                request=request,
                content=json.dumps(response) + "\n",
                headers={"content-type": "application/x-ndjson"},
            )

        def send(self, request, *args, _respond=respond, **kwargs):
            return _respond(request)

        async def asend(self, request, *args, _respond=respond, **kwargs):
            return _respond(request)

        monkeypatch.setattr(module.Client, "send", send)
        monkeypatch.setattr(module.AsyncClient, "send", asend)
    return requests


def _controller(monkeypatch, section, batch=_UNSET, extra=None):
    model: dict[str, object] = {"TYPE": "ollama", "NAME": "test-model"}
    if batch is not _UNSET:
        model["NUM_BATCH"] = batch
    if extra:
        model["EXTRA_PARAMS"] = extra
    data = {
        section: model,
        "MAX_CONVERSATION_TOKENS": 8192,
        "RAG": {"EMBEDDINGS": {"CACHE_ENABLED": False}},
    }
    monkeypatch.setattr(config, "get", lambda key, default=None: data.get(key, default))
    if section == "EMBED_MODEL_ID":
        return EmbeddingsController(model)
    cls = LangChainLLMController if section == "MODEL_ID" else VisionModelController
    return cls()


def test_params_token_limits_reach_ollama_independently(
    monkeypatch, tmp_path, ollama_requests
):
    from mnemoai.client.context.request_budget import RequestBudget
    from mnemoai.utils import configurator

    path = tmp_path / "config.yaml"
    path.write_text(
        "MODEL_ID:\n  TYPE: ollama\n  NAME: glimmer\nDOC_MAX_TOKENS: 1000\n"
    )
    monkeypatch.setattr(configurator, "_config_to_edit", lambda: path)
    monkeypatch.setattr(configurator, "_is_tty", lambda: False)
    monkeypatch.setattr(config, "_config_data", {})

    def request():
        config._config_data = yaml.safe_load(path.read_text())
        model = LangChainLLMController().get_model()
        model.invoke([HumanMessage(content="Hello")])
        options = ollama_requests[-1][1]["options"]
        assert RequestBudget().measure([], [])["window"] == options["num_ctx"]
        return options["num_ctx"], options.get("num_predict")

    def edit(label, value):
        def choose(prompt, valid, default, labels, **kwargs):
            return next(key for key, text in labels.items() if text.startswith(label))

        monkeypatch.setattr(configurator, "_ask_choice", choose)
        monkeypatch.setattr(configurator, "_ask", lambda *args, **kwargs: value)
        monkeypatch.setattr(
            configurator, "_ask_required", lambda *args, **kwargs: value
        )
        assert configurator.run_params_override() is not None

    assert request() == (65536, None)
    edit("Maximum output per reply", "4096")
    assert request() == (65536, 4096)
    assert yaml.safe_load(path.read_text())["DOC_MAX_TOKENS"] == 1000
    edit("Conversation window", "262144")
    assert request() == (262144, 4096)
    edit("Maximum output per reply", "none")
    assert request() == (262144, None)


def test_chat_params_wizard_changes_both_limits_on_the_next_ollama_request(
    monkeypatch, tmp_path, ollama_requests
):
    from mnemoai.utils import configurator

    path = tmp_path / "config.yaml"
    path.write_text(
        "MODEL_ID:\n  TYPE: ollama\n  NAME: glimmer\n"
        "  EXTRA_PARAMS: {num_ctx: 262144, seed: 42}\nMAX_CONVERSATION_TOKENS: 65536\n"
    )
    monkeypatch.setattr(configurator, "_config_to_edit", lambda: path)
    monkeypatch.setattr(configurator, "_is_tty", lambda: False)
    monkeypatch.setattr(configurator, "_ask_choice", lambda *args, **kwargs: "1")
    monkeypatch.setattr(configurator, "_prompt_ollama_effort", lambda text, *args: text)
    seen = []
    output = "3072"

    def answer(prompt, default=None, **kwargs):
        if "MAX_CONVERSATION_TOKENS" in prompt:
            seen.append(("window", default))
            return "65536"
        if "MAX_TOKENS" in prompt:
            seen.append(("reply", default))
            return output
        return default or ""

    monkeypatch.setattr(configurator, "_ask", answer)
    monkeypatch.setattr(configurator, "_ask_required", answer)
    changed = configurator.run_params_override()
    assert seen == [("reply", "none"), ("window", "262144")]
    assert changed == configurator.ParamsOverride(path, "MAX_CONVERSATION_TOKENS")
    configured = yaml.safe_load(path.read_text())
    monkeypatch.setattr(config, "_config_data", configured)
    LangChainLLMController().get_model().invoke([HumanMessage(content="hello")])
    options = ollama_requests[-1][1]["options"]
    assert (options["num_ctx"], options["num_predict"], options["seed"]) == (
        65536,
        3072,
        42,
    )
    assert configurator.run_params_override() is None
    output = "none"
    assert configurator.run_params_override() == configurator.ParamsOverride(
        path, "MODEL_ID"
    )
    assert "MAX_TOKENS" not in yaml.safe_load(path.read_text())["MODEL_ID"]


@pytest.mark.parametrize("section", ["MODEL_ID", "VISION_MODEL_ID", "EMBED_MODEL_ID"])
@pytest.mark.parametrize(
    "batch", [_UNSET, None, 512, 2048], ids=["omitted", "null", "512", "2048"]
)
def test_num_batch_reaches_ollama_options(monkeypatch, ollama_requests, section, batch):
    controller = _controller(monkeypatch, section, batch)
    if section == "EMBED_MODEL_ID":
        assert isinstance(controller, EmbeddingsController)
        assert controller._embed_raw(["hello"]).tolist() == [[1.0, 0.0]]
    else:
        assert not isinstance(controller, EmbeddingsController)
        assert (
            controller.get_model().invoke([HumanMessage(content="hello")]).content
            == "OK"
        )
    assert len(ollama_requests) == 1
    _, body = ollama_requests[0]
    assert "num_batch" not in body  # Ollama expects options, not a top-level arg.
    options = body.get("options") or {}
    assert options["num_batch"] == (2048 if batch is _UNSET or batch is None else batch)
    if section == "MODEL_ID":
        assert options["num_ctx"] == 8192


@pytest.mark.parametrize("section", ["MODEL_ID", "VISION_MODEL_ID", "EMBED_MODEL_ID"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, "512"])
def test_invalid_batch_fails_before_a_request(
    monkeypatch, ollama_requests, section, value
):
    with pytest.raises(ValueError):
        controller = _controller(monkeypatch, section, value)
        if section != "EMBED_MODEL_ID":
            assert not isinstance(controller, EmbeddingsController)
            controller.get_model()
    assert ollama_requests == []


@pytest.mark.parametrize("section", ["MODEL_ID", "VISION_MODEL_ID"])
def test_extra_params_override_configured_batch(monkeypatch, ollama_requests, section):
    controller = _controller(monkeypatch, section, 512, {"num_batch": 1024})
    assert not isinstance(controller, EmbeddingsController)
    model = controller.get_model()
    model.invoke("hello")
    assert ollama_requests[0][1]["options"]["num_batch"] == 1024


def test_request_options_override_without_mutating_the_callers_dict(ollama_requests):
    model = ChatOllamaWrapper(model="test-model", num_batch=512)
    options = {"num_batch": 1024, "temperature": 0.2}
    model.invoke("hello", options=options)
    assert ollama_requests[0][1]["options"] == options
    assert options == {"num_batch": 1024, "temperature": 0.2}
    options = {"temperature": 0.3}
    model.invoke("hello", options=options)
    assert ollama_requests[1][1]["options"]["num_batch"] == 512
    assert options == {"temperature": 0.3}


@pytest.mark.parametrize("stream", [False, True])
def test_async_requests_forward_batch(ollama_requests, stream):
    import asyncio

    async def call():
        model = ChatOllamaWrapper(model="test-model", num_batch=512)
        if stream:
            return "".join(
                [
                    require_instance(chunk.content, str)
                    async for chunk in model.astream("hello")
                ]
            )
        return (await model.ainvoke("hello")).content

    assert asyncio.run(call()) == "OK"
    assert ollama_requests[0][1]["options"]["num_batch"] == 512


def test_auxiliary_variant_uses_its_own_batch(monkeypatch, ollama_requests):
    controller = _controller(monkeypatch, "MODEL_ID", 512)
    assert isinstance(controller, LangChainLLMController)
    main = controller.get_model()
    variant = controller.build_model_variant({"NAME": "small-model", "NUM_BATCH": 128})
    variant.invoke("hello")
    main.invoke("hello")
    assert [
        (body["model"], body["options"]["num_batch"]) for _, body in ollama_requests
    ] == [("small-model", 128), ("test-model", 512)]


@pytest.mark.parametrize("restored", [False, True], ids=["live", "resumed"])
def test_failed_parallel_tool_round_and_followup_keep_native_tool_names(
    ollama_requests, restored
):
    model = ChatOllamaWrapper(model="fixture")
    history: list[BaseMessage] = [
        HumanMessage(content="Search twice and check the clock."),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "web_search", "args": {"q": "AI"}, "id": "a"},
                {"name": "web_search", "args": {"q": "tech"}, "id": "b"},
                {"name": "clock", "args": {}, "id": "c"},
            ],
        ),
        ToolMessage(
            content='{"error":"429 Too Many Requests"}',
            name="web_search",
            tool_call_id="b",
            status="error",
        ),
        ToolMessage(content="noon", tool_call_id="c"),
        ToolMessage(content="search results", tool_call_id="a"),
    ]
    snapshot = convert_langchain_messages_to_strands(history)
    if restored:
        # Older saved results can identify a call by ID alone.
        history = convert_strands_messages_to_langchain(snapshot)
    assert "".join(str(chunk.content) for chunk in model.stream(history)) == "OK"
    assert (
        model.invoke(
            [*history, AIMessage(content="OK"), HumanMessage(content="Hello again")]
        ).content
        == "OK"
    )

    for _, body in ollama_requests:
        tools = [message for message in body["messages"] if message["role"] == "tool"]
        assert [(m.get("tool_name"), m["content"]) for m in tools] == [
            ("web_search", '{"error":"429 Too Many Requests"}'),
            ("clock", "noon"),
            ("web_search", "search results"),
        ]
    assert convert_langchain_messages_to_strands(history) == snapshot


def test_named_ollama_result_needs_no_surviving_call_to_resolve_it(ollama_requests):
    model = ChatOllamaWrapper(model="fixture")
    model.invoke(
        [ToolMessage(content="saved result", name="clock", tool_call_id="prior-call")]
    )
    _, body = ollama_requests[0]
    assert body["messages"][0].get("tool_name") == "clock"


@pytest.mark.parametrize("section", ["MODEL_ID", "VISION_MODEL_ID"])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_configured_effort_reaches_native_think(
    monkeypatch, ollama_requests, section, effort
):
    monkeypatch.setattr(
        config,
        "_config_data",
        {
            section: {
                "TYPE": "ollama",
                "NAME": "muse-fixture",
                "REASONING_EFFORT": effort,
            },
        },
    )
    controller = (
        LangChainLLMController(verbose=True)
        if section == "MODEL_ID"
        else VisionModelController()
    )
    model = controller.get_model()
    list(model.stream("Hello"))
    body = ollama_requests[-1][1]
    assert body.get("think") == effort
    assert "think" not in body["options"] and "reasoning_effort" not in body


def test_area_and_non_reasoning_variants_do_not_change_main_effort(
    ollama_requests, monkeypatch
):
    monkeypatch.setattr(
        config,
        "_config_data",
        {
            "MODEL_ID": {
                "TYPE": "ollama",
                "NAME": "muse-fixture",
                "REASONING_EFFORT": "xhigh",
            },
        },
    )
    controller = LangChainLLMController(verbose=True)
    controller.build_model_variant(
        {"NAME": "router", "REASONING_EFFORT": "low"}
    ).invoke("A")
    controller.build_non_reasoning_model().invoke("B")
    controller.get_model().invoke("C")
    assert [body.get("think") for _, body in ollama_requests] == ["low", False, "xhigh"]


@pytest.mark.parametrize(
    "section,menu", [("MODEL_ID", "1"), ("VISION_MODEL_ID", "2"), ("ROUTER", "4")]
)
def test_params_uses_selected_models_advertised_levels_and_saves_or_clears(
    tmp_path, monkeypatch, section, menu
):
    import httpx
    import yaml

    from mnemoai.utils import configurator as ui

    dest = tmp_path / "settings.yaml"
    dest.write_text(
        "MODEL_ID:\n  TYPE: ollama\n  NAME: chat-alias\n  HOST: chat.test\n  PORT: 12000\n"
        "VISION_MODEL_ID:\n  TYPE: ollama\n  NAME: vision-alias\n  HOST: vision.test\n  PORT: 13000\n"
        "AREA_MODELS:\n  ROUTER:\n    NAME: router-alias\n"
    )
    monkeypatch.setattr(ui, "_config_to_edit", lambda: dest)
    monkeypatch.setattr(ui, "_is_tty", lambda: True)
    monkeypatch.setattr(ui, "_ask", lambda prompt, default=None, **kwargs: default)
    monkeypatch.setattr(
        ui, "_ask_required", lambda prompt, default=None, **kwargs: default
    )
    model = {
        "MODEL_ID": "chat-alias",
        "VISION_MODEL_ID": "vision-alias",
        "ROUTER": "router-alias",
    }[section]
    endpoint = (
        "vision.test:13000" if section == "VISION_MODEL_ID" else "chat.test:12000"
    )

    def show(url, *, json, timeout):
        assert url == f"http://{endpoint}/api/show" and json == {"model": model}
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "capabilities": ["completion", "thinking"],
                "thinking": {
                    "values": ["low", "medium", "high", "xhigh"],
                    "default": "xhigh",
                },
            },
        )

    monkeypatch.setattr(httpx, "post", show)
    choice = "4"

    def pick(title, rows, *, default, info, allow_back):
        if not title.startswith("REASONING_EFFORT"):
            return menu
        assert model in title
        assert [label for _, label in rows] == [
            "Automatic for vision (low)" if section == "VISION_MODEL_ID" else "Use model default (xhigh)",
            "low",
            "medium",
            "high",
            "xhigh",
        ]
        assert default == ("0" if choice == "4" else "4")
        return choice

    monkeypatch.setattr(ui, "_dialog_radio", pick)

    def selected():
        doc = yaml.safe_load(dest.read_text())
        return doc["AREA_MODELS"][section] if section == "ROUTER" else doc[section]

    assert ui.run_params_override() == ui.ParamsOverride(dest, section)
    assert selected()["REASONING_EFFORT"] == "xhigh"
    choice = "0"
    assert ui.run_params_override() == ui.ParamsOverride(dest, section)
    assert "REASONING_EFFORT" not in selected()


def test_params_keeps_usable_fallback_and_skips_known_non_thinking_models(monkeypatch):
    import httpx
    import yaml

    from mnemoai.utils import configurator as ui

    text = "MODEL_ID:\n  TYPE: ollama\n  NAME: local-alias\n"
    monkeypatch.setattr(ui, "_is_tty", lambda: False)

    def offline(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "post", offline)
    answers = iter(["invalid", "3"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    updated = ui._prompt_ollama_effort(text, "MODEL_ID", True)
    assert yaml.safe_load(updated)["MODEL_ID"]["REASONING_EFFORT"] == "high"
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, **kwargs: httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"capabilities": ["completion"]},
        ),
    )
    assert ui._prompt_ollama_effort(text, "MODEL_ID", True) == text


def test_unset_and_explicit_extra_reasoning_preserve_ollama_defaults(
    monkeypatch, ollama_requests
):
    settings: dict[str, object] = {"TYPE": "ollama", "NAME": "fixture"}
    monkeypatch.setattr(config, "_config_data", {"MODEL_ID": settings})
    LangChainLLMController().get_model().invoke("A")
    LangChainLLMController(verbose=True).get_model().invoke("B")
    settings.update(REASONING_EFFORT="high", EXTRA_PARAMS={"reasoning": False})
    LangChainLLMController(verbose=True).get_model().invoke("C")
    assert [request.get("think") for _, request in ollama_requests] == [
        None,
        True,
        False,
    ]


def test_native_boolean_and_string_effort_are_distinct_from_clearing(monkeypatch):
    import httpx
    import yaml

    from mnemoai.client import provider_status
    from mnemoai.utils import configurator as ui

    advertised = {
        "capabilities": ["completion", "thinking"],
        "thinking": {"values": [False, True, "none", "auto"], "default": False},
    }
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, **kwargs: httpx.Response(
            200, request=httpx.Request("POST", url), json=advertised
        ),
    )
    base = "MODEL_ID:\n  TYPE: ollama\n  NAME: fixture\n"
    assert "Reasoning effort:" in provider_status.model_inspection(yaml.safe_load(base))
    monkeypatch.setattr(ui, "_is_tty", lambda: False)
    answers = iter(["1", "3", "0"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    disabled = ui._prompt_ollama_effort(base, "MODEL_ID", True)
    assert yaml.safe_load(disabled)["MODEL_ID"]["REASONING_EFFORT"] is False
    named = ui._prompt_ollama_effort(disabled, "MODEL_ID", True)
    assert yaml.safe_load(named)["MODEL_ID"]["REASONING_EFFORT"] == "none"
    assert ui._prompt_ollama_effort(named, "MODEL_ID", True) == base
