"""Exercise the installed LiteLLM adapter without contacting a model provider."""

import base64
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path

import pytest

from mnemoai.models.controllers.llm_controller import LangChainLLMController
from mnemoai.utils.config import config


def test_patched_litellm_owns_loaded_modules_and_serves_chat(
    monkeypatch, sdk_http_modules
):
    # Crawl4AI also depends on unclecode-litellm, which shares the module name.
    # Verify the files actually loaded, not only the installed version metadata.
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        config,
        "_config_data",
        {
            "MODEL_ID": {
                "TYPE": "litellm",
                "NAME": "openai/gpt-4o-mini",
                "API_BASE": "https://sdk-test.invalid/v1",
                "API_KEY": "fixture-litellm-key",
                "MAX_TOKENS": 16,
                "STREAM": False,
            },
        },
    )
    requests = []
    for backend in sdk_http_modules:

        def respond(self, request, backend=backend):
            requests.append(request)
            assert str(request.url) == "https://sdk-test.invalid/v1/chat/completions"
            assert request.headers["authorization"] == "Bearer fixture-litellm-key"
            assert json.loads(request.content)["model"] == "gpt-4o-mini"
            return backend.Response(
                200,
                request=request,
                json={
                    "id": "fixture",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 1,
                        "total_tokens": 4,
                    },
                },
            )

        monkeypatch.setattr(backend.HTTPTransport, "handle_request", respond)

    model = LangChainLLMController().get_model()
    assert model.invoke("Reply OK").content == "OK"
    assert len(requests) == 1

    distribution = importlib.metadata.distribution("litellm")
    for name in ("litellm", "litellm.main"):
        module_file = importlib.import_module(name).__file__
        assert module_file is not None and distribution.files is not None
        loaded = Path(module_file).resolve()
        record = next(
            entry
            for entry in distribution.files
            if Path(str(distribution.locate_file(entry))).resolve() == loaded
        )
        assert record.hash is not None and record.hash.mode == "sha256"
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(loaded.read_bytes()).digest())
            .decode()
            .rstrip("=")
        )
        assert digest == record.hash.value, (
            f"{name} was overwritten by another distribution"
        )


def test_assistant_history_from_reasoning_stream_is_valid_wire_content(monkeypatch):
    from langchain_core.messages import AIMessage, BaseMessage

    monkeypatch.setattr(
        config,
        "_config_data",
        {
            "MODEL_ID": {"TYPE": "litellm", "NAME": "nebius/test", "TOP_P": 0.8},
            "LLM": {"REQUEST_TIMEOUT": 12.5},
        },
    )
    model = LangChainLLMController().get_model()
    tool_call = {"name": "lookup", "id": "call-1", "args": {"slot": "alpha"}}
    history: list[BaseMessage] = [
        AIMessage(
            content=[{"type": "thinking", "thinking": "summary"}, ""],
            additional_kwargs={"reasoning_content": "summary"},
            tool_calls=[tool_call],
        ),
        AIMessage(content=["first\n", {"type": "text", "text": "last"}]),
        AIMessage(
            content=[
                "caption",
                {"type": "text", "text": "excerpt", "annotations": ["id"]},
            ]
        ),
        AIMessage(
            content=["attachment", {"type": "file", "file": {"file_id": "fixture"}}]
        ),
    ]
    from mnemoai.models.chat_models.chat_litellm import ChatMnemoLiteLLM

    assert isinstance(model, ChatMnemoLiteLLM)
    messages, params = model._create_message_dicts(history, None)
    assert messages[0]["content"] == ""
    assert messages[0]["reasoning_content"] == "summary"
    assert messages[0]["tool_calls"][0]["id"] == "call-1"
    assert messages[1]["content"] == "first\nlast"
    assert messages[2]["content"] == "captionexcerpt"
    assert history[2].content == [
        "caption",
        {"type": "text", "text": "excerpt", "annotations": ["id"]},
    ]
    assert messages[3]["content"] == [
        {"type": "text", "text": "attachment"},
        {"type": "file", "file": {"file_id": "fixture"}},
    ]
    assert history[0].content == [{"type": "thinking", "thinking": "summary"}, ""]
    assert params["top_p"] == 0.8
    assert params["timeout"] == 12.5


@pytest.mark.parametrize("asynchronous", [False, True])
def test_litellm_stream_preserves_limit_usage_and_refusal(monkeypatch, asynchronous):
    import asyncio

    import litellm

    from mnemoai.client.agent.response_parsing import (
        extract_visible,
        was_truncated_by_tokens,
    )

    monkeypatch.setattr(
        config,
        "_config_data",
        {
            "MODEL_ID": {
                "TYPE": "litellm",
                "NAME": "openai/test",
                "API_KEY": "fixture",
            },
        },
    )
    model = LangChainLLMController().get_model()
    events = [
        {"choices": []},
        {
            "choices": [
                {
                    "delta": {"role": "assistant", "refusal": "Unavailable"},
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        },
    ]

    def sync_response(**kwargs):
        assert kwargs["stream_options"] == {"include_usage": True}
        return iter(events)

    async def async_response(**kwargs):
        async def values():
            for event in sync_response(**kwargs):
                yield event

        return values()

    monkeypatch.setattr(litellm, "completion", sync_response)
    monkeypatch.setattr(litellm, "acompletion", async_response)

    async def collect():
        return [chunk async for chunk in model.astream("test")]

    chunks = asyncio.run(collect()) if asynchronous else list(model.stream("test"))
    result = chunks[0]
    for chunk in chunks[1:]:
        result += chunk
    assert was_truncated_by_tokens(result)
    assert extract_visible(result.content) == "Unavailable"
    assert result.usage_metadata == {
        "input_tokens": 11,
        "output_tokens": 3,
        "total_tokens": 14,
    }


def test_non_streaming_configuration_uses_one_complete_reply(monkeypatch):
    import litellm

    monkeypatch.setattr(
        config,
        "_config_data",
        {
            "MODEL_ID": {
                "TYPE": "litellm",
                "NAME": "openai/test",
                "API_KEY": "fixture",
                "STREAM": False,
            }
        },
    )
    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": "complete",
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    monkeypatch.setattr(litellm, "completion", complete)
    model = LangChainLLMController().get_model()
    replies = list(model.stream("test"))
    assert [r.content for r in replies] == ["complete"]
    assert len(requests) == 1 and not requests[0]["stream"]


def test_oci_omits_automatic_stream_options(monkeypatch):
    import litellm

    monkeypatch.setattr(
        config, "_config_data", {"MODEL_ID": {"TYPE": "litellm", "NAME": "oci/test"}}
    )
    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        return iter(
            [{"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}]
        )

    monkeypatch.setattr(litellm, "completion", complete)
    model = LangChainLLMController().get_model()
    assert any(c.content == "answer" for c in model.stream("test"))
    assert "stream_options" not in requests[0]


def test_sagemaker_preserves_first_token_whitespace_and_split_markers():
    from types import SimpleNamespace

    from mnemoai.models.chat_models.chat_litellm import _preserve_sagemaker_whitespace

    def request():
        events = SimpleNamespace(
            custom_llm_provider="sagemaker",
            sent_first_chunk=False,
            special_tokens=["<s>", "</s>"],
            holding_chunk="",
            check_special_tokens=lambda text, finish: (False, text),
        )
        return _preserve_sagemaker_whitespace(events).check_special_tokens

    left = request()
    right = request()
    assert left("<", None) == (True, "")
    assert right("  first\n", None) == (False, "  first\n")
    assert left("s>second\n", None) == (False, "second\n")
    final = request()
    assert final("<", None) == (True, "")
    assert final("s>  final", "stop") == (False, "  final")


def test_nlp_cloud_decodes_split_utf8_and_multiple_records():
    from unittest.mock import Mock

    from mnemoai.models.chat_models.chat_litellm import _nlp_cloud_records

    response = Mock()
    response.iter_bytes.return_value = [b"caf\xc3", b"\xa9\0one\ntwo\0last"]
    assert list(_nlp_cloud_records(response)) == ["café", "one\ntwo", "last"]
    response.close.assert_called_once_with()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_stream_options_callbacks_and_inline_usage_survive_provider_conversion(
    monkeypatch, asynchronous
):
    import asyncio
    from unittest.mock import AsyncMock, Mock, call

    import litellm
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import BaseMessage, HumanMessage

    from mnemoai.models.chat_models.chat_litellm import ChatMnemoLiteLLM

    class Tokens(BaseCallbackHandler):
        def __init__(self):
            self.text = []

        def on_llm_new_token(self, token, **kwargs):
            self.text.append(token)

    def reply(**request):
        assert request["stream_options"] == {"include_usage": False}
        return iter(
            [
                {
                    "choices": [
                        {
                            "delta": {"role": "assistant", "content": "first"},
                            "finish_reason": None,
                        }
                    ]
                },
                {
                    "choices": [
                        {"delta": {"content": " last"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                        "total_tokens": 5,
                    },
                    "vertex_ai_grounding_metadata": {"source": "fixture"},
                },
            ]
        )

    async def async_reply(**request):
        async def events():
            for chunk in reply(**request):
                yield chunk

        return events()

    monkeypatch.setattr(litellm, "completion", reply)
    monkeypatch.setattr(litellm, "acompletion", async_reply)
    tokens = Tokens()
    model = ChatMnemoLiteLLM(
        model="openai/test",
        api_key="fixture",
        streaming=True,
        stream_options={"include_usage": False},
        callbacks=[tokens],
    )
    answer = (
        asyncio.run(model.ainvoke("test")) if asynchronous else model.invoke("test")
    )
    assert answer.content == "first last"
    assert [t for t in tokens.text if t] == ["first", " last"]
    assert answer.additional_kwargs["provider_specific_fields"] == {"source": "fixture"}
    assert answer.usage_metadata == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
    }
    assert answer.response_metadata["finish_reason"] == "stop"

    # LangChain can dispatch token callbacks itself or pass its run manager
    # into the adapter. In either case each actual delta is delivered once.
    prompt: list[BaseMessage] = [HumanMessage(content="test")]
    if asynchronous:
        manager = AsyncMock()

        async def stream_with_manager():
            return [
                chunk async for chunk in model._astream(prompt, run_manager=manager)
            ]

        chunks = asyncio.run(stream_with_manager())
        calls = manager.on_llm_new_token.await_args_list
    else:
        manager = Mock()
        chunks = list(model._stream(prompt, run_manager=manager))
        calls = manager.on_llm_new_token.call_args_list
    assert calls == [call("first", chunk=chunks[0]), call(" last", chunk=chunks[1])]


def test_buffered_result_forwards_sdk_generation_parameters(monkeypatch):
    from langchain_litellm import ChatLiteLLM

    from mnemoai.models.chat_models.chat_litellm import ChatMnemoLiteLLM

    upstream = ChatLiteLLM._create_chat_result
    received = {}

    def convert(self, response, **params):
        received.update(params)
        return upstream(self, response)

    monkeypatch.setattr(ChatLiteLLM, "_create_chat_result", convert)
    model = ChatMnemoLiteLLM(model="openai/test", api_key="fixture")
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "refusal": "Unavailable",
                }
            }
        ]
    }
    result = model._create_chat_result(response, model="openai/test", n=1)
    assert received == {"model": "openai/test", "n": 1}
    assert result.generations[0].message.content == "Unavailable"


def test_nlp_cloud_delegates_to_working_reader_and_does_not_replay_partial_output(
    monkeypatch,
):
    from unittest.mock import Mock

    from litellm.llms.nlp_cloud.chat import handler

    from mnemoai.models.chat_models.chat_litellm import configure_litellm

    def partial():
        yield "first"
        raise AttributeError("unrelated SDK error")

    reader = Mock(side_effect=[iter([]), iter(["ready"]), partial()])
    monkeypatch.setattr(handler, "clean_and_iterate_chunks", reader)
    configure_litellm("nlp_cloud/fixture")
    installed = handler.clean_and_iterate_chunks
    configure_litellm("nlp_cloud/fixture")
    assert installed is handler.clean_and_iterate_chunks
    response = Mock()
    assert list(installed(response)) == []
    assert list(installed(response)) == ["ready"]
    records = iter(installed(response))
    assert next(records) == "first"
    with pytest.raises(AttributeError, match="unrelated SDK error"):
        next(records)
    response.iter_bytes.assert_not_called()


def test_nlp_cloud_propagates_a_reader_error_before_any_output(monkeypatch):
    from unittest.mock import Mock

    from litellm.llms.nlp_cloud.chat import handler

    from mnemoai.models.chat_models.chat_litellm import configure_litellm

    response = Mock()
    monkeypatch.setattr(
        handler,
        "clean_and_iterate_chunks",
        Mock(side_effect=AttributeError("bad response")),
    )
    configure_litellm("nlp_cloud/fixture")
    with pytest.raises(AttributeError, match="bad response"):
        list(handler.clean_and_iterate_chunks(response))
    response.iter_bytes.assert_not_called()
