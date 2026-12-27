"""Curated, bounded markdown memory the agent maintains itself.

A bounded profile or model ``MEMORY.md`` holding durable facts the agent chose to
keep — environment details, conventions, lessons, project context. Unlike
episodic memory (vector retrieval) it is injected *whole* into the system prompt
at session start, so it must stay small: a hard character cap forces the agent
to consolidate (via ``replace``/``remove``) rather than grow without bound.

This module is pure file logic — no MCP, no LLM — so it is shared by the
server-side ``memory`` tool and the client-side ``/memory`` command, and is
unit-testable on its own.

Entries are separated by a Markdown horizontal rule (``---`` on its own line),
which renders cleanly in any viewer and lets a single entry span multiple lines
while keeping add/replace/remove reliable. Legacy files using the old ``§``
delimiter are still read correctly and migrate to ``---`` on the next write.
"""

import re
from functools import wraps
from pathlib import Path
from typing import List, Optional

from mnemoai.utils.atomic_write import atomic_write_text
from mnemoai.utils.file_lock import file_lock
from mnemoai.utils.logger import logger

# Entry separator written to disk: a Markdown thematic break, blank-line padded
# so it renders as a clean divider rather than a stray symbol.
DELIMITER = "\n\n---\n\n"
# Split on a ``---`` rule on its own line OR the legacy ``§`` delimiter, so old
# MEMORY.md files keep parsing and migrate to ``---`` the next time we write.
_SPLIT_RE = re.compile(r"\n\s*(?:---+|§)\s*\n")
DEFAULT_MAX_CHARS = 2200


class MemoryError(Exception):
    """Raised for a memory operation the caller should surface to the agent.

    The message is written for the model to read and act on (e.g. "consolidate
    then retry", "no unique match").
    """


def _transaction(method):
    """Serialize the complete read/modify/write across threads and app processes."""

    @wraps(method)
    def locked(self, *args, **kwargs):
        with file_lock(str(self.path.resolve()) + ".lock"):
            return method(self, *args, **kwargs)

    return locked


class MemoryStore:
    """Read/edit a profile's ``MEMORY.md`` with a bounded, curated discipline."""

    def __init__(
        self, path: Optional[Path] = None, max_chars: Optional[int] = None
    ) -> None:
        """Initialize the store.

        Args:
            path: MEMORY.md location; defaults to ``paths.memory_file_path()``.
            max_chars: Hard cap on file size; defaults to config ``MEMORY.MAX_CHARS``
                (or 2200). A write that would exceed it is rejected.
        """
        if path is None:
            from mnemoai.utils.paths import memory_file_path

            path = memory_file_path()
        self.path = Path(path)
        if max_chars is None:
            from mnemoai.utils.config import config

            max_chars = int(
                config.get("MEMORY", {}).get("MAX_CHARS", DEFAULT_MAX_CHARS)
            )
        self.max_chars = int(max_chars)

    # --- low-level entry IO --------------------------------------------------

    def read(self, *, strict: bool = False) -> str:
        """Return the raw file contents, or "" if absent/unreadable."""
        try:
            return self.path.read_text()
        except FileNotFoundError:
            return ""
        except OSError as e:
            if strict:
                raise MemoryError(
                    "Could not read existing memory; no changes were made."
                ) from e
            logger.warning(f"Could not read memory file {self.path}: {e}")
            return ""

    def _entries(self) -> List[str]:
        """Current entries (delimiter-split, blanks dropped).

        Splits on a ``---`` rule on its own line or the legacy ``§`` delimiter,
        so both the current and old on-disk formats parse correctly.
        """
        text = self.read(strict=True).strip()
        if not text:
            return []
        return [e.strip() for e in _SPLIT_RE.split(text) if e.strip()]

    def _write_entries(self, entries: List[str]) -> None:
        """Persist entries joined by the delimiter (creates parent dir).

        Atomic: a crash or a second instance mid-write must not truncate the
        user's curated memory.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = DELIMITER.join(entries)
        atomic_write_text(str(self.path), body + "\n" if body else "")

    @staticmethod
    def _projected_len(entries: List[str]) -> int:
        """Char length of the file that ``entries`` would produce."""
        if not entries:
            return 0
        return len(DELIMITER.join(entries)) + 1  # trailing newline

    # --- public operations (used by the MCP tool) ---------------------------

    @_transaction
    def add(self, text: str) -> str:
        """Append a new entry. Rejects blanks, exact duplicates, and overflow."""
        entries = self._entries()
        self._append(entries, text)
        self._write_entries(entries)
        return f"Added memory entry ({self._projected_len(entries)}/{self.max_chars} chars used)."

    def _append(self, entries: list[str], text: str) -> None:
        text = (text or "").strip()
        if not text:
            raise MemoryError("Refusing to add empty memory text.")
        if text in entries:
            raise MemoryError("That entry already exists; not adding a duplicate.")
        projected = self._projected_len(entries + [text])
        if projected > self.max_chars:
            raise MemoryError(
                f"Adding this would exceed the memory limit "
                f"({projected} > {self.max_chars} chars). Consolidate or remove "
                f"existing entries first (use replace/remove), then add again."
            )
        entries.append(text)

    @_transaction
    def replace(self, old_text: str, new_text: str) -> str:
        """Replace the entry uniquely matching ``old_text`` with ``new_text``."""
        entries = self._entries()
        self._replace(entries, old_text, new_text)
        self._write_entries(entries)
        return f"Replaced memory entry ({self._projected_len(entries)}/{self.max_chars} chars used)."

    def _replace(self, entries: list[str], old_text: str, new_text: str) -> None:
        old_text = (old_text or "").strip()
        new_text = (new_text or "").strip()
        if not old_text or not new_text:
            raise MemoryError("replace requires both old_text and new_text.")
        matches = [i for i, e in enumerate(entries) if old_text in e]
        if not matches:
            raise MemoryError(f"No memory entry contains: {old_text!r}")
        if len(matches) > 1:
            raise MemoryError(
                f"{len(matches)} entries match {old_text!r}; be more specific."
            )
        candidate = list(entries)
        candidate[matches[0]] = new_text
        projected = self._projected_len(candidate)
        if projected > self.max_chars:
            raise MemoryError(
                f"That replacement would exceed the memory limit "
                f"({projected} > {self.max_chars} chars). Make it shorter or "
                f"remove another entry first."
            )
        entries[matches[0]] = new_text

    @_transaction
    def apply_extracted(self, snapshot: str, operations: list[dict]) -> None:
        """Apply one extraction atomically, preserving intervening manual edits."""
        if self.read(strict=True) != snapshot:
            logger.debug("Skipped stale extraction after a concurrent memory edit")
            return
        entries = [part.strip() for part in _SPLIT_RE.split(snapshot) if part.strip()]
        changed = False
        for op in operations:
            text, old = op.get("text"), op.get("old_text")
            if not isinstance(text, str):
                continue
            try:
                action = str(op.get("action", "")).strip().lower()
                if action == "add":
                    self._append(entries, text)
                elif action == "replace" and isinstance(old, str):
                    self._replace(entries, old, text)
                else:
                    continue
                changed = True
            except MemoryError as error:
                logger.debug("Auto-memory operation skipped: %s", error)
        if changed:
            self._write_entries(entries)

    @_transaction
    def remove(self, old_text: str) -> str:
        """Remove the entry uniquely matching ``old_text``."""
        old_text = (old_text or "").strip()
        if not old_text:
            raise MemoryError("remove requires old_text.")
        entries = self._entries()
        matches = [i for i, e in enumerate(entries) if old_text in e]
        if not matches:
            raise MemoryError(f"No memory entry contains: {old_text!r}")
        if len(matches) > 1:
            raise MemoryError(
                f"{len(matches)} entries match {old_text!r}; be more specific."
            )
        del entries[matches[0]]
        self._write_entries(entries)
        return f"Removed memory entry ({self._projected_len(entries)}/{self.max_chars} chars used)."

    @_transaction
    def clear(self) -> None:
        """Delete all entries (used by ``/memory clear``)."""
        self._write_entries([])
