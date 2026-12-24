"""Estimate the assembled request for the selected route, including reply space."""

import hashlib
from collections import OrderedDict

from mnemoai.client.context_report import _message_text, tool_schema_text
from mnemoai.utils.config import config
from mnemoai.utils.tokenization import count_tokens


class RequestBudget:
    def __init__(self):
        self.schemas = {}
        self._messages = OrderedDict()
        self.last = None

    def _tokens(self, message):
        text = _message_text(message)
        key = hashlib.sha256(text.encode("utf-8", "replace")).digest()
        tokens = self._messages.get(key)
        if tokens is None:
            tokens = count_tokens(text) + 4
            self._messages[key] = tokens
            if len(self._messages) > 128:
                self._messages.popitem(last=False)
        return tokens

    def measure(self, messages, tools):
        window = int(config.get("MAX_CONVERSATION_TOKENS", 8192))
        llm = config.get("LLM", {}) or {}
        requested = (config.get("MODEL_ID", {}) or {}).get("MAX_TOKENS")
        configured = llm.get("OUTPUT_RESERVE_TOKENS", requested)
        try:
            reserve = (
                int(configured) if configured is not None else min(1024, window // 8)
            )
        except (TypeError, ValueError, OverflowError):
            reserve = min(1024, window // 8)
        selected = 0
        for tool in tools:
            key = id(tool)
            if key not in self.schemas:
                self.schemas[key] = (tool, count_tokens(tool_schema_text(tool)) + 4)
            selected += self.schemas[key][1]
        total = selected + sum(self._tokens(m) for m in messages)
        self.last = {
            "estimated_input": total,
            "schema_tokens": selected,
            "tools": len(tools),
            "reserved_output": min(window, max(0, reserve)),
            "window": window,
        }
        return self.last
