"""LangChain ChatModel wrapper for SageMaker endpoints."""

import codecs
import json
import re
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence

import boto3
from botocore.config import Config
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from mnemoai.models.chat_models.tagged_stream import split_tagged_stream
from mnemoai.utils.logger import logger

if TYPE_CHECKING:
    from mypy_boto3_sagemaker_runtime.client import SageMakerRuntimeClient

# Emit the "tools are not bound" warning once per process, not once per bind.
_TOOL_SUPPORT_WARNED = False


def _stream_payloads(events):
    """Decode SSE or JSON lines across arbitrary UTF-8 transport boundaries."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer = ""
    for event in events:
        if "PayloadPart" not in event:
            if "ModelStreamError" in event or "InternalStreamFailure" in event:
                raise RuntimeError(f"SageMaker stream failed: {event}")
            continue
        buffer += decoder.decode(event["PayloadPart"]["Bytes"])
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                return
            if not line or line.startswith((":", "event:", "id:", "retry:")):
                continue
            yield json.loads(line)
        # Some containers emit complete JSON objects without newline separators.
        candidate = buffer.strip()
        if candidate.startswith(("{", "[")):
            try:
                payload = json.loads(candidate)
            except ValueError:
                continue
            buffer = ""
            yield payload
    buffer += decoder.decode(b"", final=True)
    tail = buffer.strip()
    if tail.startswith("data:"):
        tail = tail[5:].strip()
    if tail and tail != "[DONE]":
        yield json.loads(tail)


class ChatSageMaker(BaseChatModel):
    """Chat model for SageMaker endpoints.

    ``input_format`` selects the payload shape: ``openai_chat`` (messages array)
    or ``text_generation`` (HuggingFace ``inputs`` string).

    Chat + streaming only: ``bind_tools`` is a no-op (see below), so this
    provider cannot drive the agentic tool loop.
    """

    _client: "SageMakerRuntimeClient"
    endpoint_name: str
    region_name: str = "us-east-1"
    input_format: str = "openai_chat"
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop: Optional[List[str]] = None
    credentials_profile_name: Optional[str] = None
    inference_options: dict[str, Any] | None = None

    model_config = {"arbitrary_types_allowed": True}

    def __init__(self, **kwargs):
        # This wrapper cannot fulfill a request to reopen a historical tool result.
        kwargs["profile"] = {**(kwargs.get("profile") or {}), "tool_calling": False}
        super().__init__(**kwargs)
        session_kwargs = {"region_name": self.region_name}
        if self.credentials_profile_name:
            session_kwargs["profile_name"] = self.credentials_profile_name
        session = boto3.Session(**session_kwargs)
        # The agent owns model retries and can interrupt their backoff.
        client = session.client(
            "sagemaker-runtime", config=Config(retries={"total_max_attempts": 1})
        )
        object.__setattr__(self, "_client", client)

    @property
    def _llm_type(self) -> str:
        return "sagemaker-chat"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "endpoint_name": self.endpoint_name,
            "region_name": self.region_name,
            "input_format": self.input_format,
        }

    def _convert_messages_to_openai(
        self, messages: List[BaseMessage]
    ) -> List[Dict[str, Any]]:
        """Convert LangChain messages to OpenAI chat format."""
        result = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                result.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                msg_dict = {"role": "assistant", "content": msg.content}
                if msg.tool_calls:
                    msg_dict["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["args"]),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                result.append(msg_dict)
            elif isinstance(msg, ToolMessage):
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "content": msg.content,
                    }
                )
        return result

    def _convert_messages_to_text(self, messages: List[BaseMessage]) -> str:
        """Convert LangChain messages to a single text prompt."""
        parts = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                parts.append(f"System: {msg.content}")
            elif isinstance(msg, HumanMessage):
                parts.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage):
                parts.append(f"Assistant: {msg.content}")
                if msg.tool_calls:
                    parts.append(
                        "Assistant tool calls: "
                        + json.dumps(msg.tool_calls, ensure_ascii=False)
                    )
            elif isinstance(msg, ToolMessage):
                # A resumed chat can carry tool history from a tool-capable model.
                parts.append(
                    f"Tool result ({msg.name or 'tool'}, {msg.tool_call_id}, {msg.status}): {msg.content}"
                )
        parts.append("Assistant:")
        return "\n\n".join(parts)

    def _build_payload(
        self,
        messages: List[BaseMessage],
        stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Build request payload based on input format."""
        stop = kwargs.get("stop")
        if stop is None:
            stop = self.stop
        if self.input_format == "openai_chat":
            payload = {
                "messages": self._convert_messages_to_openai(messages),
                "temperature": kwargs.get("temperature", self.temperature),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            if self.top_p is not None:
                payload["top_p"] = self.top_p
            if stop is not None:
                payload["stop"] = stop
        else:
            # text_generation format
            payload = {
                "inputs": self._convert_messages_to_text(messages),
                "parameters": {
                    "temperature": kwargs.get("temperature", self.temperature),
                    "max_new_tokens": kwargs.get("max_tokens", self.max_tokens),
                },
            }
            if self.top_p is not None:
                payload["parameters"]["top_p"] = self.top_p
            if self.top_k is not None:
                payload["parameters"]["top_k"] = self.top_k
            if stop is not None:
                payload["parameters"]["stop"] = stop

        if self.inference_options:
            target = (
                payload if self.input_format == "openai_chat" else payload["parameters"]
            )
            target.update(self.inference_options)
        if stream:
            payload["stream"] = True
        return payload

    def _parse_response(self, response_body: bytes) -> AIMessage:
        """Parse response based on input format."""
        result = json.loads(response_body)

        if self.input_format == "openai_chat":
            choice = result["choices"][0]
            message = choice["message"]
            content = message.get("content", "")

            tool_calls = []
            if message.get("tool_calls"):
                for tc in message["tool_calls"]:
                    tool_calls.append(
                        {
                            "id": tc["id"],
                            "name": tc["function"]["name"],
                            "args": json.loads(tc["function"]["arguments"]),
                        }
                    )

            additional_kwargs = {}
            if message.get("reasoning_content"):
                additional_kwargs["reasoning_content"] = message["reasoning_content"]

            return AIMessage(
                content=content,
                tool_calls=tool_calls or [],
                additional_kwargs=additional_kwargs,
            )
        else:
            # text_generation format
            if isinstance(result, list):
                content = result[0].get("generated_text", "")
            else:
                content = result.get("generated_text", "")
            return AIMessage(content=content)

    def _extract_thinking(self, content: str) -> tuple[str, Optional[str]]:
        """Split ``</think>``-tagged reasoning: ``(final_content, reasoning)``."""
        match = re.search(r"^(.*?)</think>\s*(.*)$", content, re.DOTALL)
        if match:
            return (
                match.group(2).strip(),
                match.group(1).removeprefix("<think>").strip(),
            )
        return content, None

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> ChatResult:
        """Generate a response from the SageMaker endpoint."""
        payload = self._build_payload(messages, stream=False, stop=stop, **kwargs)

        try:
            response = self._client.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType="application/json",
                Body=json.dumps(payload),
            )
            response_body = response["Body"].read()
            message = self._parse_response(response_body)

            if isinstance(message.content, str) and "</think>" in message.content:
                content, reasoning = self._extract_thinking(message.content)
                additional_kwargs = dict(message.additional_kwargs)
                if reasoning:
                    additional_kwargs["reasoning_content"] = reasoning
                message = AIMessage(
                    content=content,
                    tool_calls=message.tool_calls or [],
                    additional_kwargs=additional_kwargs,
                )

            return ChatResult(generations=[ChatGeneration(message=message)])

        except Exception as e:
            logger.error(f"SageMaker endpoint error: {e}")
            raise

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream responses from SageMaker endpoint."""
        payload = self._build_payload(messages, stream=True, stop=stop, **kwargs)

        try:
            response = self._client.invoke_endpoint_with_response_stream(
                EndpointName=self.endpoint_name,
                ContentType="application/json",
                Body=json.dumps(payload),
            )

            messages_out = self._stream_messages(response["Body"])
            for message in split_tagged_stream(messages_out, implicit_open=True):
                yield ChatGenerationChunk(message=message)

        except Exception as e:
            logger.error(f"SageMaker streaming error: {e}")
            raise

    def _stream_messages(self, events) -> Iterator[AIMessageChunk]:
        saw_token = False
        for data in _stream_payloads(events):
            # Some text-generation containers return the completed result as a list.
            if isinstance(data, list) and self.input_format == "text_generation":
                data = data[0] if data else {}
            if not isinstance(data, dict):
                continue
            if data.get("error"):
                raise RuntimeError(f"SageMaker stream failed: {data['error']}")

            choices = data.get("choices")
            if choices:
                delta = choices[0].get("delta", {})
                text = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""
                if text or reasoning:
                    yield AIMessageChunk(
                        content=text,
                        additional_kwargs=(
                            {"reasoning_content": reasoning} if reasoning else {}
                        ),
                    )
            elif self.input_format == "text_generation":
                token = data.get("token") or {}
                text = token.get("text") if not token.get("special") else ""
                if text:
                    saw_token = True
                    yield AIMessageChunk(content=text)
                elif not saw_token and data.get("generated_text"):
                    # TGI's final event can repeat the entire generated answer.
                    saw_token = True
                    yield AIMessageChunk(content=data["generated_text"])

    def bind_tools(self, tools: Sequence[Any], **kwargs) -> "ChatSageMaker":
        """Accept a tool binding without applying it -- NOT supported here.

        SageMaker endpoints expose no common tool-calling contract (the payload
        shape is whatever the container implements), so there is nothing generic
        to bind. Returning ``self`` keeps the assistant usable for plain chat
        instead of failing at startup, but the model will never emit a tool
        call: every MCP tool is invisible to it.

        The warning is emitted once per process, at WARNING level, because a
        silent drop looks exactly like a broken assistant -- the user needs to
        know the tools aren't reaching the model.
        """
        global _TOOL_SUPPORT_WARNED
        if tools and not _TOOL_SUPPORT_WARNED:
            _TOOL_SUPPORT_WARNED = True
            logger.warning(
                f"SageMaker endpoint '{self.endpoint_name}' does not support tool "
                f"calling: {len(tools)} tools were NOT bound. The assistant will "
                "answer from the model alone -- file, bash, search and memory "
                "tools will not run. Use a Bedrock/OpenAI/Anthropic/Ollama "
                "provider for agentic work."
            )
        return self
