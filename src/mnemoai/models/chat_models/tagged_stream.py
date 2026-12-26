"""Normalize the optional leading reasoning envelope used by plain-text servers."""

import re
from collections.abc import Iterable, Iterator

from langchain_core.messages import AIMessageChunk


def _fragment(text: str, *, reasoning: bool) -> AIMessageChunk:
    if reasoning:
        return AIMessageChunk(content="", additional_kwargs={"reasoning_content": text})
    return AIMessageChunk(content=text)


def split_tagged_stream(
    chunks: Iterable[AIMessageChunk], *, implicit_open: bool = False
) -> Iterator[AIMessageChunk]:
    """Route leading <think> text into reasoning even when a token splits a tag.

    Once the answer starts, pass chunks through unchanged, including literal
    tags in examples. Native content blocks, tool calls and usage stay intact.
    """
    opening = ("<think>", "<thinking>", "</think>", "</thinking>")
    closing = ""
    pending = ""
    answer_started = False
    for chunk in chunks:
        if answer_started or not isinstance(chunk, AIMessageChunk):
            yield chunk
            continue
        if not chunk.content and not chunk.additional_kwargs.get("reasoning_content"):
            yield chunk
            continue
        if not isinstance(chunk.content, str) or chunk.additional_kwargs.get(
            "reasoning_content"
        ):
            if pending:
                yield _fragment(pending, reasoning=bool(closing))
                pending = ""
            answer_started = True
            yield chunk
            continue

        text = pending + chunk.content
        pending = ""
        reasoning = ""
        if not closing:
            candidate = text.lstrip()
            if not candidate:
                yield chunk
                continue
            lower = candidate.lower()
            tag = next((tag for tag in opening if lower.startswith(tag)), None)
            if tag:
                if tag.startswith("</"):
                    answer_started = True
                else:
                    closing = "</" + tag[1:]
                text = candidate[len(tag) :]
            elif any(tag.startswith(lower) for tag in opening):
                pending, text = text, ""
            elif implicit_open and "</think>" in lower:
                # Some SageMaker containers omit the opening tag in their first delta.
                closing = "</think>"
            else:
                answer_started = True
        if closing:
            match = re.search(closing, text, re.IGNORECASE | re.ASCII)
            if match:
                reasoning, text = text[: match.start()], text[match.end() :]
                closing = ""
                answer_started = True
            else:
                # Retain only a possible prefix of the delimiter, stream the rest.
                pos = text.rfind("<")
                if pos >= 0 and closing.startswith(text[pos:].lower()):
                    text, pending = text[:pos], text[pos:]
                reasoning, text = text, ""
        if text == chunk.content and not reasoning:
            yield chunk
        else:
            kwargs = dict(chunk.additional_kwargs)
            if reasoning:
                kwargs["reasoning_content"] = reasoning
            yield chunk.model_copy(
                update={"content": text, "additional_kwargs": kwargs}
            )
    if pending:
        yield _fragment(pending, reasoning=bool(closing))
