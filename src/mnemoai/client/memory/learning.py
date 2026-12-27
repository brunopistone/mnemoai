"""Bounded conversation evidence and ordered background memory extraction."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from filelock import FileLock
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mnemoai.client.agent.reasoning_utils import extract_visible_text
from mnemoai.client.memory.reflection import redact_text
from mnemoai.client.memory.reflector import current_turn_messages
from mnemoai.client.ui.turn_view import user_prompt_text
from mnemoai.utils.file_lock import file_lock
from mnemoai.utils.logger import logger


def exchange_context(previous, current) -> str:
    """Retain one preceding exchange and tool names, excluding raw tool payloads."""
    prior = current_turn_messages(previous)
    question = answer = ""
    for message in prior:
        if isinstance(message, HumanMessage):
            question = user_prompt_text(extract_visible_text(message.content))
        elif isinstance(message, AIMessage):
            visible = extract_visible_text(message.content)
            if visible:
                answer = visible
    parts = []
    if question and answer:
        parts.extend(
            (
                f"Previous user: {redact_text(question)[:2000]}",
                f"Previous assistant: {redact_text(answer)[:4000]}",
            )
        )
    for label, messages in (("Previous", prior), ("Current", current)):
        names = list(
            dict.fromkeys(
                str(message.name)[:100]
                for message in messages
                if isinstance(message, ToolMessage) and message.name
            )
        )
        if names:
            parts.append(
                f"{label} tools that returned results: " + ", ".join(names[:20])
            )
    return "\n".join(parts)


class LearningQueue:
    """Keep turns in submission order even when two terminals share a profile.

    Each pending turn owns an OS lock from submission until its write finishes.
    Only empty lock files go to disk. A crashed process releases its locks, so
    other sessions can continue without its transcript or provider credentials.
    """

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory")

    def submit(self, profile_dir: Path, work: Callable[[], None]) -> None:
        folder = profile_dir / ".pending-memory"
        with file_lock(folder / "register.lock"):
            predecessors = list(folder.glob("*.turn"))
            path = folder / f"{uuid.uuid4().hex}.turn"
            lease = FileLock(str(path), thread_local=False)
            lease.acquire()

            def run():
                try:
                    for older in predecessors:
                        if older.exists():
                            with FileLock(str(older)):
                                pass
                            self._discard(older)
                    work()
                except Exception:
                    logger.exception(
                        "Background memory learning failed", extra={"console": False}
                    )
                finally:
                    lease.release()
                    self._discard(path)

            try:
                self.executor.submit(run)
            except BaseException:
                lease.release()
                self._discard(path)
                raise

    @staticmethod
    def _discard(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            # Windows can still have a waiter holding the completed ticket.
            pass

    def finish(self) -> None:
        self.executor.shutdown(wait=True)
