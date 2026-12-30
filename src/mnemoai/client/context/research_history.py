"""Request-only previews of completed research, with exact reads in the current turn."""

import hashlib
import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from mnemoai.client.agent.response_parsing import extract_visible
from mnemoai.client.agent.turn_failure import INTERRUPTED_MARKER, is_failure_marker
from mnemoai.utils.tool_results import is_error_result

_RESEARCH_TOOLS = {
    "web_search",
    "web_crawler",
    "tavily_extract",
    "tavily_crawl",
    "tavily_map",
    "search_in_documents",
}
_MIN_CHARS = 4096
_PREVIEW_CHARS = 768
_PAGE_CHARS = 4096


class ResearchHistory:
    """References are derived from content, so a restored transcript gets the same IDs."""

    def __init__(self):
        self._previews: dict[str, str] = {}
        self._originals: dict[str, str] = {}

    def _preview(self, text: str) -> str:
        if text not in self._previews:
            ref = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:24]
            self._originals[ref] = text
            self._previews[text] = (
                f"[Earlier research result, {len(text)} characters. "
                f'Use read_tool_result(reference="{ref}", offset=0) for exact text.]\n'
                + text[:_PREVIEW_CHARS]
                + "\n[…]"
            )
        return self._previews[text]

    def project(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Preview successful research only after an answer and a subsequent user turn."""
        last_user = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if isinstance(messages[i], HumanMessage)
                and not messages[i].additional_kwargs.get("mnemoai_control")
            ),
            0,
        )
        result = list(messages)
        pending: list[tuple[int, ToolMessage, str]] = []
        names: dict[str, str] = {}
        for i in range(last_user):
            message = messages[i]
            if isinstance(message, HumanMessage):
                pending.clear()
                names.clear()
            elif isinstance(message, AIMessage):
                names = {
                    call["id"]: call["name"]
                    for call in message.tool_calls
                    if call["id"]
                }
                if not message.tool_calls and pending:
                    visible = extract_visible(message.content)
                    if (
                        visible
                        and not is_failure_marker(visible)
                        and visible != INTERRUPTED_MARKER
                    ):
                        for index, tool, text in pending:
                            result[index] = tool.model_copy(
                                update={"content": self._preview(text)}
                            )
                    pending.clear()
            elif isinstance(message, ToolMessage) and (
                (message.name or names.get(message.tool_call_id)) in _RESEARCH_TOOLS
                and isinstance(message.content, str)
                and len(message.content) >= _MIN_CHARS
                and message.status != "error"
                and (message.content in self._previews or not is_error_result(message))
            ):
                pending.append((i, message, message.content))
        return result

    def read(self, reference: str, offset: int = 0) -> str:
        text = self._originals.get(reference) if isinstance(reference, str) else None
        if text is None:
            return json.dumps(
                {
                    "error": True,
                    "message": "Unknown research result in this conversation.",
                }
            )
        if type(offset) is not int or not 0 <= offset <= len(text):
            return json.dumps(
                {
                    "error": True,
                    "message": "Offset must be a character position within the result.",
                }
            )
        end = min(offset + _PAGE_CHARS, len(text))
        return json.dumps(
            {
                "content": text[offset:end],
                "offset": offset,
                "next_offset": end if end < len(text) else None,
            },
            ensure_ascii=False,
        )
