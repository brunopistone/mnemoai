from types import SimpleNamespace

import httpx
import yaml

from mnemoai.client import provider_status as status
from mnemoai.utils import configurator


def response(data):
    return httpx.Response(
        200, request=httpx.Request("GET", "http://localhost"), json=data
    )


def test_local_discovery_and_selection_use_reported_roles(monkeypatch):
    settings = {"TYPE": "ollama", "HOST": "127.0.0.1", "PORT": 12000}
    urls = []
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: urls.append(url) or response({"models": [{"name": "embed"}]}),
    )
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, **kw: (
            urls.append(url)
            or response(
                {
                    "capabilities": ["embedding", "thinking", "tools"],
                    "model_info": {
                        "general.architecture": "qwen",
                        "qwen.context_length": 1234,
                    },
                }
            )
        ),
    )
    model = status.describe_model(settings, status.catalog(settings)[0])
    assert model.context == 1234 and model.supports("EMBED_MODEL_ID")
    assert not model.supports("MODEL_ID") and not model.supports("VISION_MODEL_ID")
    assert not status.CatalogModel("image-embed", frozenset({"embedding", "vision"})).supports("VISION_MODEL_ID")
    assert urls == [
        "http://127.0.0.1:12000/api/tags",
        "http://127.0.0.1:12000/api/show",
    ]


def test_compatible_catalog_pagination_and_endpoint_isolation(monkeypatch):
    pages = iter(
        [
            {"data": [{"id": "a"}], "has_more": True, "last_id": "a"},
            {"data": [{"id": "b"}]},
        ]
    )
    monkeypatch.setenv("OPENAI_API_KEY", "different-service")

    def get(url, **opts):
        assert not opts["headers"] and not opts["follow_redirects"]
        assert url == "https://gateway.example/v1/models"
        return response(next(pages))

    monkeypatch.setattr(httpx, "get", get)
    settings = {"TYPE": "openai", "API_BASE": "https://gateway.example/v1"}
    assert [r.name for r in status.catalog(settings)] == ["a", "b"]
    assert status.CatalogModel("unknown").supports("VISION_MODEL_ID")
    assert status.effective_settings(
        {
            "MODEL_ID": {**settings, "API_KEY": "private"},
            "AREA_MODELS": {"ROUTER": {"TYPE": "ollama", "NAME": "local"}},
        },
        "ROUTER",
    ) == {"TYPE": "ollama", "NAME": "local"}


def test_browse_rejects_embedding_as_chat_and_saves_confirmed_selection(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    monkeypatch.setattr(configurator, "_is_tty", lambda: False)
    monkeypatch.setattr(
        status,
        "catalog",
        lambda _: [status.CatalogModel("embed"), status.CatalogModel("chat")],
    )
    caps = {"embed": {"embedding", "tools"}, "chat": {"completion", "vision"}}
    monkeypatch.setattr(
        status,
        "describe_model",
        lambda _, m: status.CatalogModel(m.name, frozenset(caps[m.name])),
    )
    choices = iter(["1", "1", "2", "1", "1"])
    monkeypatch.setattr(configurator, "_ask_choice", lambda *a, **kw: next(choices))
    text = "MODEL_ID:\n  TYPE: ollama\n  NAME: old\n  TEMPERATURE: 0.9\nMAX_CONVERSATION_TOKENS: 4096\n"
    actual = yaml.safe_load(configurator._browse_model(text, "MODEL_ID"))
    assert actual == {
        "MODEL_ID": {"TYPE": "ollama", "NAME": "chat"},
        "MAX_CONVERSATION_TOKENS": 4096,
    }
    assert status.model_preferences(actual["MODEL_ID"]) == ["chat"]
    assert not status.model_preferences({"TYPE": "ollama", "HOST": "another-host"})


def test_bedrock_inventory_includes_inference_profiles(monkeypatch):
    import boto3

    client = SimpleNamespace(
        list_foundation_models=lambda: {
            "modelSummaries": [
                {
                    "modelId": "vision",
                    "inputModalities": ["IMAGE"],
                    "outputModalities": ["TEXT"],
                }
            ]
        },
        get_paginator=lambda _: SimpleNamespace(
            paginate=lambda: [
                {
                    "inferenceProfileSummaries": [
                        {"status": "ACTIVE", "inferenceProfileId": "global.chat"}
                    ]
                }
            ]
        ),
    )
    monkeypatch.setattr(boto3, "client", lambda *a, **kw: client)
    models = status.catalog({"TYPE": "bedrock"})
    assert [(m.name, m.supports("VISION_MODEL_ID")) for m in models] == [
        ("global.chat", True),
        ("vision", True),
    ]


def test_semantic_terminal_colors_preserve_labels_and_plain_output(monkeypatch):
    import sys

    from mnemoai.utils.console import colored_diff

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    model = status.CatalogModel("chat", frozenset({"completion", "vision"}), 8192)
    colored = model.label()
    assert "\x1b[36mchat" in colored
    assert "\x1b[32mcompletion" in colored and "\x1b[35mvision" in colored
    assert "\x1b[33mcapabilities unknown" in status.CatalogModel("x").label()
    diff = "--- old\n+++ new\n@@ change @@\n-removed\n+added"
    assert "\x1b[31m-removed" in colored_diff(diff)
    assert "\x1b[32m+added" in colored_diff(diff)
    monkeypatch.setenv("NO_COLOR", "1")
    assert model.label() == "chat · completion, vision · advertised context 8,192"
    assert colored_diff(diff) == diff
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    assert "\x1b" not in model.label()
