"""Count a local Ollama text request using its rendered template and GGUF vocabulary."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import httpx


class OllamaTokenCounter:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url
        self.model = model
        self.executable = shutil.which("llama-tokenize")
        self.vocabulary: Path | None = None

    def _find_vocabulary(self, http: httpx.Client) -> Path | None:
        version = http.get("api/version").raise_for_status().json()["version"]
        match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version)
        if not match or tuple(map(int, match.groups())) < (0, 40, 18):
            return None  # Older servers can silently ignore the render-only flag.
        details = (
            http.post("api/show", json={"model": self.model}).raise_for_status().json()
        )
        if details.get("remote_model") or details.get("remote_host"):
            return None
        source = re.search(r"^FROM (.+)$", details.get("modelfile", ""), re.MULTILINE)
        if not source:
            return None
        path = Path(source[1].strip())
        root = Path(
            os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models"
        )
        if (
            path.parent != root / "blobs"
            or not re.fullmatch(r"sha256-[0-9a-f]{64}", path.name)
            or not path.is_file()
        ):
            return None
        return path

    def count(self, params) -> int | None:
        if not self.executable or self.model.endswith(":cloud"):
            return None
        url = httpx.URL(self.base_url)
        if url.host not in {"localhost", "127.0.0.1", "::1"} or url.userinfo:
            return None
        if any(m.get("images") for m in params["messages"]):
            return None  # Image embeddings are outside the rendered text.
        try:
            with httpx.Client(base_url=url, trust_env=False, timeout=5) as http:
                if self.vocabulary is None:
                    self.vocabulary = self._find_vocabulary(http)
                    if self.vocabulary is None:
                        self.executable = None
                        return None
                request = dict(
                    params, _debug_render_only=True, truncate=False, stream=False
                )
                result = http.post("api/chat", json=request).raise_for_status().json()
            info = result["_debug_info"]
            if info.get("image_count") or not isinstance(
                info["rendered_template"], str
            ):
                return None
            process = subprocess.run(
                [
                    self.executable,
                    "--offline",
                    "-m",
                    str(self.vocabulary),
                    "--stdin",
                    "--no-escape",
                    "--no-bos",
                    "--ids",
                    "--show-count",
                ],
                input=info["rendered_template"].encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=True,
            )
            match = re.search(
                rb"^Total number of tokens: (\d+)\s*$", process.stdout, re.MULTILINE
            )
            return int(match[1]) if match else None
        except (
            httpx.HTTPError,
            OSError,
            subprocess.SubprocessError,
            KeyError,
            TypeError,
            ValueError,
        ):
            # Accounting must never prevent the actual model request.
            return None
