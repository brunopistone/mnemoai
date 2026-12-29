from langchain_core.messages import AIMessage, ToolMessage
from langchain_ollama import ChatOllama
from pydantic import Field, PrivateAttr

from mnemoai.models.provider_params import DEFAULT_OLLAMA_NUM_BATCH
from mnemoai.models.providers.ollama_tokens import OllamaTokenCounter


class ChatOllamaWrapper(ChatOllama):
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    # LangChain's ChatOllama does not currently forward this Ollama option.
    num_batch: int = Field(default=DEFAULT_OLLAMA_NUM_BATCH, gt=0, strict=True)
    _token_counter: OllamaTokenCounter | None = PrivateAttr(default=None)

    def count_request_tokens(self, messages, binding) -> int | None:
        if self._token_counter is None:
            self._token_counter = OllamaTokenCounter(
                str(self._client._client.base_url), self.model
            )
        if not self._token_counter.executable:
            return None
        params = self._chat_params(messages, **binding)
        return self._token_counter.count(params)

    def _chat_params(self, messages, stop=None, **kwargs):
        params = super()._chat_params(messages, stop, **kwargs)
        # The native SDK drops LangChain's tool_call_id on serialization.
        # Glimmer uses tool_name to render each result, including failed calls.
        names_by_id: dict[str, str] = {}
        for message, native in zip(messages, params["messages"], strict=True):
            if isinstance(message, ToolMessage):
                name = message.name or names_by_id.get(message.tool_call_id)
                if name:
                    native["tool_name"] = name
            else:
                names_by_id.clear()
                if isinstance(message, AIMessage):
                    # Older transcripts can contain only the ID on the result.
                    names_by_id = {
                        call["id"]: call["name"]
                        for call in message.tool_calls
                        if call["id"]
                    }

        # Caller-supplied options may be reused for other requests.
        params["options"] = dict(params["options"])
        params["options"].setdefault("num_batch", self.num_batch)

        # Add penalties to options dict
        if self.presence_penalty is not None:
            params["options"]["presence_penalty"] = self.presence_penalty
        if self.frequency_penalty is not None:
            params["options"]["frequency_penalty"] = self.frequency_penalty

        return params
