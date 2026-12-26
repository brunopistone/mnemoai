"""Opt-in undo for bounded built-in file writes in one project."""

import base64
import difflib
import hashlib
import json
import os
import re
import stat
import uuid
from pathlib import Path

from mnemoai.client.reviews.review_evidence import private_path
from mnemoai.utils.atomic_write import atomic_write_json
from mnemoai.utils.file_lock import file_lock
from mnemoai.utils.paths import profile_dir

_LIMIT = 1024 * 1024


class Checkpoints:
    def __init__(self, root):
        self.root = Path(root).resolve()
        key = hashlib.sha256(os.fsencode(self.root)).hexdigest()
        self.directory = profile_dir() / "file-checkpoints" / key

    def _target(self, value):
        path = Path(os.path.abspath(self.root / value))
        if (
            not path.is_relative_to(self.root)
            or path == self.root
            or path.resolve() != path
            or ".git" in path.parts
            or private_path(path)
        ):
            raise ValueError("Path outside checkpoint scope")
        return path

    @staticmethod
    def _read(path):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size > _LIMIT
            ):
                raise ValueError("Only regular files up to 1 MiB can be checkpointed")
            data = stream.read(_LIMIT + 1)
            if len(data) > _LIMIT or b"\0" in data:
                raise ValueError("Only bounded text files can be checkpointed")
            data.decode("utf-8")
            return data

    def prepare(self, path, new):
        try:
            path = self._target(path)
            if len(new) > _LIMIT or b"\0" in new:
                return None
            new.decode("utf-8")
            old = self._read(path)
        except (ValueError, OSError):
            return None
        if old == new:
            return None
        return {
            "path": str(path.relative_to(self.root)),
            "id": uuid.uuid4().hex[:16],
            "before": None if old is None else base64.b64encode(old).decode(),
            "after": hashlib.sha256(new).hexdigest(),
        }

    def record(self, entry):
        if entry is None:
            return
        with file_lock(self.directory / ".lock"):
            atomic_write_json(str(self.directory / (entry["id"] + ".json")), entry)
            for old in self._files()[100:]:
                old.unlink(missing_ok=True)

    def _files(self):
        return sorted(
            self.directory.glob("*.json"),
            key=lambda f: f.stat().st_mtime_ns,
            reverse=True,
        )

    def discard(self, entry):
        (self.directory / (entry["id"] + ".json")).unlink(missing_ok=True)

    def list(self):
        with file_lock(self.directory / ".lock"):
            return [(p.stem, json.loads(p.read_text())["path"]) for p in self._files()]

    def _load(self, ident):
        if not re.fullmatch("[a-f0-9]{16}", ident):
            raise ValueError("Invalid checkpoint ID")
        entry = json.loads((self.directory / (ident + ".json")).read_text())
        path = self._target(entry["path"])
        current = self._read(path)
        if current is None or hashlib.sha256(current).hexdigest() != entry["after"]:
            raise ValueError("File changed since the recorded edit; restore refused.")
        old = (
            None
            if entry["before"] is None
            else base64.b64decode(entry["before"], validate=True)
        )
        return path, current, old

    def preview(self, ident):
        path, current, before = self._load(ident)
        if before is None:
            return f"Remove the created file {path.relative_to(self.root)}"
        diff = difflib.unified_diff(
            current.decode().splitlines(),
            before.decode().splitlines(),
            fromfile=str(path),
            tofile="checkpoint",
            lineterm="",
        )
        from itertools import islice

        return "\n".join(islice(diff, 200))

    def restore(self, ident):
        from mnemoai.server.tools.files.file_transaction import (
            serialized_mutation,
            write_bytes,
        )

        path, _, _ = self._load(ident)

        @serialized_mutation("target")
        def apply(target):
            # Normal edits take the file lock before the checkpoint-store lock.
            with file_lock(self.directory / ".lock"):
                checked, _, before = self._load(ident)
                if str(checked) != target:
                    raise ValueError("Checkpoint path changed")
                if before is None:
                    checked.unlink()
                else:
                    write_bytes(target, before, checkpoint=False)
                (self.directory / (ident + ".json")).unlink()

        result = apply(str(path))
        if result is not None:
            raise OSError(json.loads(result)["message"])
