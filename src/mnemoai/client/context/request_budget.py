"""Estimate the assembled request for the selected route, including reply space."""

import hashlib
from collections import OrderedDict

from langchain_core.runnables import RunnableBinding

from mnemoai.client.context.context_report import _message_text, tool_schema_text
from mnemoai.utils.config import config, conversation_window
from mnemoai.utils.tokenization import count_tokens


class RequestBudget:
    def __init__(self):
        self.schemas = {}
        self._messages = OrderedDict()
        self._bedrock_count_unavailable = False
        self._use_mantle_count = False
        self.selected_tools = ()
        self.last = None

    def reset(self):
        self.last = None
        self.selected_tools = ()

    def observe(self, tokens):
        """Publish the input usage of the actual main-model request."""
        if self.last:
            self.last["reported_input"] = tokens or 0

    def reported_over_limit(self):
        last = self.last
        if not last:
            return False
        limit = self.compaction_limit(last)
        return last.get("reported_input", 0) > limit and not self.should_compact(
            last, limit
        )

    @staticmethod
    def _reply_reserve(window: int) -> int:
        """Leave space for a reply while keeping the context available for input."""
        llm = config.get("LLM", {}) or {}
        try:
            explicit = int(llm["OUTPUT_RESERVE_TOKENS"])
            if 0 <= explicit < window:
                return explicit
        except (KeyError, TypeError, ValueError, OverflowError):
            pass

        reserve = min(1024, window // 8)
        model = config.get("MODEL_ID", {}) or {}
        try:
            ceiling = int(model["MAX_TOKENS"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return reserve
        return min(reserve, ceiling) if ceiling > 0 else reserve

    @staticmethod
    def compaction_limit(measurement):
        window = measurement["window"]
        llm = config.get("LLM", {}) or {}
        try:
            high_water = int(llm["COMPACT_HIGH_WATER_TOKENS"])
        except (KeyError, TypeError, ValueError, OverflowError):
            high_water = int(window * 0.8)
        hard = window - measurement["reserved_output"]
        return min(high_water, hard) if high_water > 0 else hard

    @staticmethod
    def should_compact(measurement, limit):
        return measurement["native"] and measurement["estimated_input"] > limit

    @staticmethod
    def _provider():
        return (config.get("MODEL_ID", {}) or {}).get("TYPE")

    def _native_count(self, bound_model, messages, tools):
        binding = {}
        model = bound_model
        if isinstance(model, RunnableBinding):
            binding, model = model.kwargs, model.bound
        if model is None:
            return None
        if self._provider() == "bedrock" and not self._bedrock_count_unavailable:
            import httpx
            from botocore.exceptions import BotoCoreError, ClientError

            from mnemoai.models.providers.bedrock_tokens import (
                count_converse_input,
                count_mantle_input,
            )

            try:
                if not self._use_mantle_count:
                    try:
                        return count_converse_input(model, messages, binding)
                    except ClientError as exc:
                        if "doesn't support counting tokens" not in str(exc):
                            raise
                        self._use_mantle_count = True
                tokens = count_mantle_input(model, messages, tools)
                if tokens is None:
                    self._bedrock_count_unavailable = True
                return tokens
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") == "AccessDeniedException":
                    self._bedrock_count_unavailable = True
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 403, 404):
                    self._bedrock_count_unavailable = True
            except (BotoCoreError, httpx.HTTPError):
                pass
        counter = getattr(model, "count_request_tokens", None)
        return counter(messages, binding) if callable(counter) else None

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

    def measure(self, messages, tools, *, bound_model=None, cancel_event=None):
        from mnemoai.client.agent.stream_policy import cancellable_call

        window = conversation_window(config)
        selected = 0
        for tool in tools:
            key = id(tool)
            if key not in self.schemas:
                self.schemas[key] = (
                    tool,
                    count_tokens(tool_schema_text(tool)) + 4,
                )
            selected += self.schemas[key][1]
        self.selected_tools = tuple(tools)
        estimated = selected + sum(self._tokens(m) for m in messages)
        try:
            native = cancellable_call(
                lambda: self._native_count(bound_model, messages, tools), cancel_event
            )
        except (AttributeError, ValueError, TypeError, OSError, KeyError):
            native = None  # An optional counter cannot block generation.
        counted = isinstance(native, int) and native > 0
        self.last = {
            "estimated_input": native if counted else estimated,
            "native": counted,
            "schema_tokens": selected,
            "tools": len(tools),
            "reserved_output": self._reply_reserve(window),
            "window": window,
        }
        return self.last
