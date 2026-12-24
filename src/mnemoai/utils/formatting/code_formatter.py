"""Streamed terminal rendering of Markdown + code, using a real parser.

MarkdownIt parses complete source lines as they arrive. The block-buffered
formatter waits for a successor before committing the last block. The pinned
terminal also commits completed lines within an open list, paragraph or code
fence and previews the unfinished tail. Both paths flush the remaining source
at end of stream.

Fenced code blocks are syntax-highlighted with Pygments; everything else is
rendered with a small token→ANSI pass (headers, lists, blockquotes, rules,
**bold**, *italic*, inline ``code``, links). No ``rich`` dependency.
"""

import re
import shutil
from copy import copy
from functools import partial
from io import StringIO

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import Terminal256Formatter
from pygments.lexers import TextLexer, get_lexer_by_name, guess_lexer

from mnemoai.utils.formatting.url_formatter import make_urls_clickable


class CodeFormatter:
    """Render Markdown + highlighted code from a streaming text buffer."""

    # Inline code / identifiers: bold cyan (crisp against surrounding text).
    _INLINE_CODE = "\033[1;36m"
    _BOLD = "\033[1m"
    _ITALIC = "\033[3m"
    _DIM = "\033[90m"
    _RESET = "\033[0m"

    # A shared parser: CommonMark + tables/strikethrough off (the model uses ~
    # for "approximately", so leave it literal). block+inline tokens, no HTML.
    _md = MarkdownIt("commonmark").enable("table")

    def __init__(
        self,
        out=None,
        own_parser: bool = False,
        *,
        prefix: str = "",
        stream_lines: bool = False,
    ) -> None:
        """Initialize the formatter.

        ``out`` is the sink (defaults to the builtin ``print``, i.e. live stdout
        streaming). ``prefix`` decorates the first rendered line. ``own_parser``
        selects a separate Markdown parser. ``stream_lines`` commits complete
        lines inside a growing block and leaves the incomplete line for preview.
        :meth:`render_to_string` uses a
        private sink and parser so UI-thread replay can run during a live turn.
        """
        self._sink = out if out is not None else print
        self._prefix = prefix
        self._stream_lines = stream_lines
        # A growing code block is highlighted with its full lexical context.
        # Only newly rendered lines of that block should reach scrollback.
        self._code_progress: tuple[int, int] | None = None
        self._md_inst = (
            MarkdownIt("commonmark").enable("table") if own_parser else self._md
        )
        # Full accumulated response text.
        self._buffer = ""
        # The first source line that has yet to be committed.
        self._rendered_lines = 0
        # Back-compat flag some callers/tests read: is the tail an open fence?
        self._in_code_block = False

    def _out(self, value="", **kwargs) -> None:
        # Keep terminal decorations on the first output line, outside Markdown
        # syntax (a leading answer marker would turn a heading or rule into prose).
        if self._prefix and value.strip() and value != self._RESET:
            value = self._prefix + value
            self._prefix = ""
        self._sink(value, **kwargs)

    # --- streaming entry points ---------------------------------------------

    def process_chunk(self, data: str) -> None:
        """Append a streamed chunk and render any newly-completed blocks."""
        if not data:
            return
        self._buffer += data
        wrapped = (
            self._stream_lines and not data.endswith("\n") and self._wrap_long_prose()
        )
        if "\n" in data or wrapped:
            self._render_pending(final=False)

    def _wrap_long_prose(self) -> bool:
        """Give an oversized unfinished paragraph a display-only break between words."""
        columns, rows = shutil.get_terminal_size()
        start = self._buffer.rfind("\n") + 1
        if len(self._buffer) - start <= columns * max(1, (rows - 6) // 2):
            return False
        line = self._buffer[start:]
        cut = line.rfind(" ", 0, max(0, len(line) - columns))
        if cut <= 0 or not line[cut + 1].isalpha():
            return False
        # A display break must preserve inline formatting, including a span
        # that has yet to close. History, /copy and /export use the raw message.
        before = self._render_line(line[:cut])
        plain_before = re.sub(r"\x1b\[[0-9;]*m", "", before)
        if any(c in plain_before for c in "`*[]<>|\\"):
            return False
        if self._render_line(line) != before + " " + self._render_line(line[cut + 1 :]):
            return False
        try:
            tokens = self._md_inst.parse(self._buffer)
        except Exception:
            return False
        # A list item's inline prose can wrap too. Fenced and indented code
        # have separate tokens and must keep their original line boundaries.
        tail = next((t for t in reversed(tokens) if t.map), None)
        if tail is None or tail.type != "inline":
            return False
        at = start + cut
        self._buffer = self._buffer[:at] + "\n" + self._buffer[at + 1 :]
        return True

    def flush(self) -> None:
        """Render everything still buffered at end-of-stream, then reset color.

        The trailing (possibly unterminated) block is rendered now — an unclosed
        code fence is emitted as a code block rather than dropped. Always resets
        terminal styling so the prompt is never left mid-color.
        """
        self._render_pending(final=True)
        self._out(self._RESET, end="", flush=True)

    def preview(self) -> str:
        """Render the unfinished line without advancing the stream."""
        if not self._buffer:
            return ""
        out = StringIO()
        preview = copy(self)
        preview._sink = partial(print, file=out)
        preview._render_pending(final=True)
        return out.getvalue().removesuffix("\n")

    @classmethod
    def render_to_string(cls, text: str, *, prefix: str = "") -> str:
        """Render a complete markdown string to ANSI and RETURN it.

        Thread-safe alternative to the module-level ``render_markdown`` helper:
        uses a per-call sink (no process-global ``redirect_stdout``) AND this
        instance's OWN ``MarkdownIt`` (not the class-shared ``_md``), so it can
        run on the UI thread while a live turn streams to stdout on the worker
        thread without racing either. Used by the agent-detail view.
        """
        parts: list = []

        def _sink(*args, **kwargs) -> None:
            # Mimic print(): join args, honor end= (default "\n"), ignore flush.
            sep = kwargs.get("sep", " ")
            end = kwargs.get("end", "\n")
            parts.append(sep.join(str(a) for a in args) + end)

        fmt = cls(out=_sink, own_parser=True, prefix=prefix)
        # The snapshot is already complete. Parse it once at flush.
        fmt._buffer = text
        fmt.flush()
        return "".join(parts)

    # --- core: re-parse the buffer, render newly-finalized blocks ------------

    def _render_pending(self, final: bool) -> None:
        """Render newly completed source, resuming inside a block in line-streaming mode."""
        # An incomplete line can temporarily be a *different* top-level block.
        # For example, "*   **" is a rule until the rest of "**Cons:**" arrives
        # and joins it to the preceding list. Only a complete line can establish
        # the successor that lets us commit the previous block to scrollback.
        text = self._buffer if final else self._buffer[: self._buffer.rfind("\n") + 1]
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")

        try:
            tokens = [t for t in self._md_inst.parse(text) if t.level == 0 and t.map]
        except Exception:
            tokens = []

        if not tokens:
            # The parser may produce nothing mappable, e.g. for whitespace.
            # Preserve the unrendered tail on the final flush.
            if final and self._rendered_lines < len(lines):
                # Emit the tail the same way _render_token does (line renderer +
                # _out), rather than calling a `_render_text_block` that never
                # existed — this branch is only reached when the parser itself
                # raised, so the AttributeError would have replaced a recoverable
                # render failure with a crash, losing the answer entirely.
                for line in lines[self._rendered_lines :]:
                    self._out(self._render_line(line), flush=True)
                self._rendered_lines = len(lines)
            return

        # The block-buffered path holds back the final token. In the pinned UI
        # we can append the completed source lines of an open block instead.
        stop = len(tokens) if final or self._stream_lines else len(tokens) - 1
        self._in_code_block = (
            not final
            and tokens[-1].type == "fence"
            and not self._token_fence_closed(tokens[-1], lines)
        )

        for idx in range(stop):
            tok = tokens[idx]
            if tok.map is None:
                continue
            l0, l1 = tok.map
            if l1 <= self._rendered_lines:
                continue
            if (
                not final
                and self._stream_lines
                and idx == len(tokens) - 1
                and tok.type == "paragraph_open"
            ):
                # A link definition may acquire its destination on a later
                # line and disappear from the rendered Markdown.
                if re.match(r"^ {0,3}\[(?:[^\]\\]|\\.)*\](?::\s*)?$", lines[l0]):
                    continue
            # Emit blank lines between this block and the previously rendered one
            # (preserves paragraph spacing) then render the block.
            if l0 > self._rendered_lines:
                for _ in range(l0 - self._rendered_lines):
                    self._out(flush=True)
            self._render_token(tok, lines)
            self._rendered_lines = l1

    def _token_fence_closed(self, tok, lines) -> bool:
        """True if a fence token's source includes its closing ``` line."""
        l0, l1 = tok.map
        src = "\n".join(lines[l0:l1])
        return src.rstrip().endswith("```") and src.count("```") >= 2

    def _render_token(self, tok, lines) -> None:
        """Render one top-level markdown-it block token to the terminal.

        Code fences use the parser's separated ``.content``/``.info`` (so a
        language label can never render as text). Every other top-level block
        (heading, paragraph, list, blockquote, rule) is rendered from its SOURCE
        lines through the lightweight line renderer, which handles ``#``/``-``/
        ``>`` prefixes and inline spans."""
        l0, l1 = tok.map
        if tok.type in ("fence", "code_block"):
            rendered = self._highlight_code(tok.info.strip(), tok.content)
            if self._stream_lines:
                lines_of_code = rendered.splitlines(keepends=True)
                previous = self._code_progress
                skip = previous[1] if previous and previous[0] == l0 else 0
                self._code_progress = (l0, len(lines_of_code))
                rendered = "".join(lines_of_code[skip:])
            if rendered:
                self._out(rendered, end="", flush=True)
            return
        if tok.type == "hr":
            self._out(f"{self._DIM}────────────────────{self._RESET}", flush=True)
            return
        # Heading / paragraph / list / blockquote / table → render source lines.
        for line in lines[max(l0, self._rendered_lines) : l1]:
            self._out(self._render_line(line), flush=True)

    def _highlight_code(self, lang: str, body: str) -> str:
        """Render a code body with its full lexical context."""
        body = body.rstrip("\n")
        if not body:
            return ""
        try:
            lexer = None
            if lang:
                try:
                    lexer = get_lexer_by_name(lang, stripnl=False)
                except Exception:
                    lexer = None
            if lexer is None:
                try:
                    lexer = guess_lexer(body, stripnl=False)
                except Exception:
                    lexer = TextLexer()
            return highlight(body, lexer, Terminal256Formatter(style="monokai"))
        except Exception:
            # Highlighter failure: plain cyan so the code still shows.
            return f"\033[36m{body}\033[0m\n"

    # --- Markdown line rendering (block prefix + inline spans) ---------------

    def _render_line(self, line: str) -> str:
        """Render one Markdown line (block prefix + inline spans) to ANSI text."""
        import re

        line = line.rstrip("\r")

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            return f"{self._BOLD}{self._render_spans(m.group(2))}{self._RESET}"

        if re.match(r"^\s*([-*_])(?:\s*\1){2,}\s*$", line):
            return f"{self._DIM}────────────────────{self._RESET}"

        m = re.match(r"^(\s*)[-*+]\s+(.*)$", line)
        if m:
            indent, content = m.group(1), m.group(2)
            return f"{indent}  • {self._render_spans(content)}"

        m = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", line)
        if m:
            indent, num, content = m.group(1), m.group(2), m.group(3)
            return f"{indent}  {num}. {self._render_spans(content)}"

        m = re.match(r"^>\s?(.*)$", line)
        if m:
            return f"{self._DIM}│ {self._render_spans(m.group(1))}{self._RESET}"

        return self._render_spans(line)

    def _render_spans(self, text: str) -> str:
        """Render inline spans: code (untouched by other passes), bold, italic,
        links. Inline code is rendered first so ``**x**`` inside backticks stays
        literal."""
        import re

        rendered = []
        pos = 0
        for m in re.finditer(r"`([^`]+)`", text):
            if m.start() > pos:
                rendered.append(self._render_text_span(text[pos : m.start()]))
            rendered.append(f"{self._INLINE_CODE}{m.group(1)}{self._RESET}")
            pos = m.end()
        if pos < len(text):
            rendered.append(self._render_text_span(text[pos:]))
        return "".join(rendered)

    def _render_text_span(self, text: str) -> str:
        """Apply bold/italic emphasis and clickable URLs to a plain span.

        Emphasis markers must hug non-space on both ends, so a spaced ``a * b``
        math expression is never italicized.
        """
        import re

        text = re.sub(
            r"\*\*(?=\S)(.+?)(?<=\S)\*\*",
            lambda m: f"{self._BOLD}{m.group(1)}{self._RESET}",
            text,
        )
        text = re.sub(
            r"\*(?=\S)(.+?)(?<=\S)\*",
            lambda m: f"{self._ITALIC}{m.group(1)}{self._RESET}",
            text,
        )
        return make_urls_clickable(text)
