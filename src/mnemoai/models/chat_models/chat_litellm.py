"""LiteLLM chat with wire-compatible assistant history and streamed stop reasons."""

import litellm
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_litellm import ChatLiteLLM
from langchain_litellm.chat_models.litellm import (
    _convert_delta_to_message_chunk,
    _create_usage_metadata,
)


def _nlp_cloud_records(response):
    """Read null-delimited UTF-8 records across arbitrary HTTP byte boundaries."""
    pending = b""
    try:
        for chunk in response.iter_bytes():
            *records, pending = (pending + chunk).split(b"\0")
            for record in records:
                if record:
                    yield record.decode("utf-8")
        if pending:
            yield pending.decode("utf-8")
    finally:
        response.close()


class _NLPCloudReader:
    """Use the installed SDK reader, with a fallback for its requests-only implementation."""

    def __init__(self, reader):
        self.reader = reader

    def __call__(self, response):
        try:
            records = iter(self.reader(response))
            first = next(records)
        except StopIteration:
            return
        except AttributeError as error:
            if (
                error.name != "iter_content"
                or error.obj is not response
                or not callable(getattr(response, "iter_bytes", None))
            ):
                raise
            # The SDK tried requests.iter_content on an httpx response before
            # reading any bytes. Decode the same response without another call.
            yield from _nlp_cloud_records(response)
            return
        yield first
        yield from records


def configure_litellm(model_name: str) -> None:
    # The SDK otherwise prints its provider directory to stdout even during
    # successful Responses API streams. Exceptions still reach the caller.
    litellm.suppress_debug_info = True
    if model_name.startswith("nlp_cloud/"):
        from litellm.llms.nlp_cloud.chat import handler

        reader = getattr(handler, "clean_and_iterate_chunks", None)
        if callable(reader) and not isinstance(reader, _NLPCloudReader):
            handler.clean_and_iterate_chunks = _NLPCloudReader(reader)


def _assistant_content(parts: list):
    # LangChain can merge reasoning and text deltas into a list of bare strings.
    # LiteLLM's wire format accepts a string or typed blocks, never bare strings
    # inside a multipart array. Citations belong to the original reply. Newer
    # SDKs already omit them when constructing the next request.
    parts = [
        (
            {key: value for key, value in part.items() if key != "annotations"}
            if isinstance(part, dict)
            and part.get("type") == "text"
            and "annotations" in part
            else part
        )
        for part in parts
    ]
    if all(
        isinstance(p, str)
        or (
            isinstance(p, dict) and p.keys() == {"type", "text"} and p["type"] == "text"
        )
        for p in parts
    ):
        return "".join(p if isinstance(p, str) else p["text"] for p in parts)
    return [
        {"type": "text", "text": p} if isinstance(p, str) else p
        for p in parts
        if p != ""
    ]


def _preserve_sagemaker_whitespace(events):
    """Keep first-token whitespace while LiteLLM filters SageMaker's BOS markers."""
    if getattr(events, "custom_llm_provider", None) != "sagemaker" or not hasattr(
        events, "check_special_tokens"
    ):
        return events
    original = events.check_special_tokens

    def check(chunk, finish_reason):
        if events.sent_first_chunk or not isinstance(chunk, str):
            return original(chunk, finish_reason)
        text = events.holding_chunk + chunk
        events.holding_chunk = ""
        while marker := next(
            (t for t in events.special_tokens if text.startswith(t)), None
        ):
            text = text[len(marker) :]
        if finish_reason:
            return original(text, finish_reason)
        if any(marker.startswith(text) for marker in events.special_tokens):
            events.holding_chunk = text
            return True, ""
        return False, text

    # This wrapper and its pending prefix belong to this single SDK request.
    events.check_special_tokens = check
    return events


class _LiteLLMStream:
    """Decode one request. Each concurrent stream owns its role and metadata."""

    def __init__(self, model):
        self.model = model
        self.first = True
        self.message_class = AIMessageChunk

    def decode(self, event):
        raw = event if isinstance(event, dict) else event.model_dump()
        usage = _create_usage_metadata(raw["usage"]) if raw.get("usage") else None
        choices = raw["choices"]
        if not choices:
            if usage is None:
                return None
            return ChatGenerationChunk(
                message=AIMessageChunk(content="", usage_metadata=usage)
            )

        choice = choices[0]
        delta = dict(choice.get("delta") or {})
        metadata = raw.get("provider_specific_fields") or raw.get(
            "vertex_ai_grounding_metadata"
        )
        if metadata:
            delta["provider_specific_fields"] = metadata
        if not delta.get("content") and isinstance(delta.get("refusal"), str):
            delta["content"] = delta["refusal"]
        message = _convert_delta_to_message_chunk(delta, self.message_class)
        if isinstance(message, AIMessageChunk):
            if usage is not None:
                message.usage_metadata = usage
            if self.first:
                message.response_metadata = {
                    "model_name": self.model,
                    "model_provider": "litellm",
                }
                self.first = False
        self.message_class = type(message)
        finish = choice.get("finish_reason")
        return ChatGenerationChunk(
            message=message,
            generation_info={"finish_reason": finish} if finish else None,
        )


class ChatMnemoLiteLLM(ChatLiteLLM):
    """Keep the upstream bindings and converters for LiteLLM's provider catalog."""

    def _create_chat_result(self, response, **params):
        result = super()._create_chat_result(response, **params)
        for choice, generation in zip(response["choices"], result.generations):
            refusal = choice["message"].get("refusal")
            if isinstance(refusal, str) and not generation.message.content:
                generation.message.content = refusal
        return result

    def _create_message_dicts(self, messages, stop):
        encoded, params = super()._create_message_dicts(messages, stop)
        # ChatLiteLLM's retry setting controls its wrapper. The underlying SDK
        # also needs the option on the request or it can silently retry first.
        params.setdefault("max_retries", 0)
        for message in encoded:
            if message["role"] == "assistant" and isinstance(message["content"], list):
                message["content"] = _assistant_content(message["content"])
        return encoded, params

    def _stream_request(self, messages, stop, kwargs):
        encoded, params = self._create_message_dicts(messages, stop)
        request = {**params, **kwargs, "messages": encoded, "stream": True}
        if "stream_options" not in request:
            if self.stream_options is not None:
                request["stream_options"] = self.stream_options
            elif not (self.model_name or self.model).startswith("oci/"):
                # OCI rejects the optional usage flag before issuing any request.
                request["stream_options"] = {"include_usage": True}
        return request

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        stream = _LiteLLMStream(self.model_name or self.model)
        request = self._stream_request(messages, stop, kwargs)
        events = self.completion_with_retry(run_manager=run_manager, **request)
        for event in _preserve_sagemaker_whitespace(events):
            chunk = stream.decode(event)
            if chunk is not None:
                if run_manager:
                    run_manager.on_llm_new_token(chunk.message.content, chunk=chunk)
                yield chunk

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        stream = _LiteLLMStream(self.model_name or self.model)
        request = self._stream_request(messages, stop, kwargs)
        events = await self.acompletion_with_retry(run_manager=run_manager, **request)
        async for event in _preserve_sagemaker_whitespace(events):
            chunk = stream.decode(event)
            if chunk is not None:
                if run_manager:
                    await run_manager.on_llm_new_token(
                        chunk.message.content, chunk=chunk
                    )
                yield chunk
