"""Interactive configurator (first-run setup + /config, /models, /params).

Walks the user through creating/editing ``<app_home>/config.yaml`` from a
provider template. Edits are line-targeted (never a YAML round-trip) so the
templates' comments and prompt blocks are preserved.
"""

import getpass
import json
import math
import re
import sys
from pathlib import Path
from typing import NamedTuple, Optional

import yaml
from prompt_toolkit.application import Application
from prompt_toolkit.application.current import get_app
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit
from prompt_toolkit.widgets import (
    Button,
    CheckboxList,
    Dialog,
    Label,
    RadioList,
    TextArea,
)

from mnemoai.client.reviews.review import SETTINGS as _REVIEW_SETTINGS
from mnemoai.models.area_models import AREAS
from mnemoai.models.area_models import CONFIG_SECTION as AREA_SECTION
from mnemoai.models.area_models import DESCRIPTIONS as AREA_DESCRIPTIONS
from mnemoai.models.provider_params import (
    DEFAULT_OLLAMA_NUM_BATCH,
    connection_keys,
    extra_params,
    providers,
    supported_keys,
    tunable_params,
)
from mnemoai.models.providers import gemini, nebius
from mnemoai.models.providers.vision_reasoning import (
    REASONING_KEYS,
    independent_extras,
    lowest_effort,
)
from mnemoai.utils.atomic_write import atomic_write_text
from mnemoai.utils.config import (
    DEFAULT_CONVERSATION_TOKENS,
    Config,
    conversation_window,
)
from mnemoai.utils.console import print_error, print_notice, tone
from mnemoai.utils.file_lock import file_lock
from mnemoai.utils.logger import logger
from mnemoai.utils.paths import config_path
from mnemoai.utils.radio_select import commit_paging, highlighted_value, widget_bindings
from mnemoai.utils.web_search_config import (
    KEY_NAMES,
    api_key_for,
    provider_for,
    usable_key,
)
from mnemoai.utils.web_search_config import (
    PROVIDERS as SEARCH_PROVIDERS,
)

# Importing readline (stdlib) is enough to give the built-in input() proper
# line-editing: arrow keys, history, and backspace work instead of leaking raw
# escape sequences (e.g. ^[[D) into the typed value. Guarded because readline
# is absent on some platforms (e.g. stock Windows).
try:
    import readline  # noqa: F401
except ImportError:
    pass

# Provider key -> (template filename, human label, default chat model)
_PROVIDERS = {
    "1": ("ollama", "config.yaml.example", "Ollama (local models)", "qwen3.5:4b"),
    "2": (
        "bedrock",
        "config.yaml.bedrock.example",
        "AWS Bedrock",
        "global.anthropic.claude-opus-4-8",
    ),
    "3": (
        "mantle",
        "config.yaml.bedrock.mantle.example",
        "AWS Bedrock Mantle",
        "qwen.qwen3-32b",
    ),
    # OpenAI / Anthropic / SageMaker / LiteLLM reuse the base template and
    # transform its model sections for the chosen provider (set TYPE, prune
    # Ollama-only keys, prompt provider-specific connection keys). A provider with
    # a template of its own keeps that template's own values instead — which for
    # mlx is what carries its sampler knobs, KEEP_ALIVE and the server-side
    # tool-call-parser note into the generated config.
    "4": ("openai", "config.yaml.example", "OpenAI", "gpt-5-mini"),
    "5": (
        "anthropic",
        "config.yaml.example",
        "Anthropic (Claude API)",
        "claude-opus-4-8",
    ),
    "6": (
        "sagemaker",
        "config.yaml.example",
        "Amazon SageMaker AI",
        "your-endpoint-name",
    ),
    "7": (
        "litellm",
        "config.yaml.example",
        "LiteLLM (100+ providers)",
        "openai/your-model",
    ),
    "8": (
        "mlx",
        "config.yaml.mlx.example",
        "MLX server (local, Apple Silicon)",
        "qwen3-4b",
    ),
    "9": (
        "nebius",
        "config.yaml.nebius.example",
        "Nebius Token Factory",
        nebius.DEFAULT_CHAT_MODEL,
    ),
    "10": (
        "gemini",
        "config.yaml.gemini.example",
        "Google Gemini (AI Studio)",
        gemini.DEFAULT_CHAT_MODEL,
    ),
}

# Human-facing menu label per provider TYPE (stored value is the canonical key).
_PROVIDER_LABELS = {
    "ollama": "ollama",
    "bedrock": "bedrock",
    "mantle": "bedrock-mantle",
    "openai": "openai",
    "anthropic": "anthropic",
    "sagemaker": "sagemaker",
    "litellm": "litellm",
    "mlx": "mlx",
    "nebius": "nebius",
    "gemini": "Google Gemini (AI Studio)",
}

# Wording + defaults for the shared HOST/PORT prompts, per local-runner provider
# (the only two whose registry entry carries HOST/PORT). Every provider that
# takes HOST/PORT needs its own row — a test pins that — because a shared default
# would offer one runner's name and port for a server that is neither.
_HOST_PORT_PROMPTS = {
    "ollama": ("Ollama host", "localhost", "Ollama port", "11434"),
    "mlx": ("MLX server host", "127.0.0.1", "MLX server port", "8000"),
}

# Fallback for a provider with no row above: neutral wording and no port to
# suggest, since guessing one is worse than asking. A blank answer then keeps
# whatever is already configured (see _optional_field_step).
_GENERIC_HOST_PORT = ("Server host", "localhost", "Server port", "")

# Mantle API protocol choice -> (value, description). Mirrors
# models.mantle_factory.VALID_PROTOCOLS.
_MANTLE_PROTOCOLS = {
    "1": ("chat_completions", "OpenAI Chat Completions (/v1) — most models"),
    "2": ("responses", "OpenAI Responses (/openai/v1) — e.g. openai.gpt-5.x"),
    "3": ("anthropic", "Anthropic Messages (/anthropic) — Claude models"),
}


def _templates_dir() -> Path:
    """Directory holding the packaged config templates (next to this module)."""
    return Path(__file__).resolve().parent


def config_exists() -> bool:
    """True if a config is already resolvable (so first-run setup is skipped)."""
    path = Config._resolve_config_path()
    return path is not None and path.is_file()


def _config_to_edit() -> Path:
    """Edit the configuration the runtime actually selected."""
    return Config._resolve_config_path() or config_path()


def _set_in_section(text: str, section: str, key: str, value: str) -> str:
    """Replace the first indented ``key`` inside top-level ``section`` in place."""
    out = []
    in_section = False
    done = False
    for line in text.splitlines():
        # A top-level key starts at column 0.
        if line and not line[0].isspace():
            in_section = line.split(":", 1)[0].strip() == section
        if in_section and not done:
            m = re.match(rf"(\s+){re.escape(key)}:(?:\s.*)?$", line)
            if m:
                out.append(f"{m.group(1)}{key}: {value}")
                done = True
                continue
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _indent_of(line: str) -> int:
    """Number of leading spaces on a line."""
    return len(line) - len(line.lstrip())


def _find_section(lines: list, section: str) -> int:
    """Index of the first header line ``section:`` (no inline value) at any depth,
    or -1 — so nested sections like ``RAG.EMBED_MODEL_ID`` are reachable."""
    for i, line in enumerate(lines):
        if re.fullmatch(rf"{re.escape(section)}:(?:\s+#.*)?", line.strip()):
            return i
    return -1


def _body_indent(lines: list, idx: int) -> int:
    """The direct-child indent of the section header at ``idx`` (taken from its
    first non-comment body line), or two past the header when it has no body."""
    header = _indent_of(lines[idx])
    for line in lines[idx + 1 :]:
        if line.strip() and not line.lstrip().startswith("#"):
            if _indent_of(line) <= header:
                break
            return _indent_of(line)
    return header + 2


def _direct_fields(lines: list[str], header: int):
    """Yield the direct children of a YAML block, skipping comments and nested keys."""
    indent = _body_indent(lines, header)
    for i in range(header + 1, len(lines)):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        depth = _indent_of(line)
        if depth < indent:
            break
        if depth == indent:
            yield i, line


def _field_end(lines: list[str], start: int) -> int:
    """Include the whole indented value, leaving the next field's comments intact."""
    depth = _indent_of(lines[start])
    end = start + 1
    for i in range(end, len(lines)):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = _indent_of(line)
        # YAML permits a block sequence at the same indent as its mapping key.
        list_item = re.match(r"^-(?:\s|$)", line.lstrip()) is not None
        if indent < depth or (indent == depth and not list_item):
            break
        end = i + 1
    return end


def _get_field(text: str, section: str, key: str) -> Optional[str]:
    """Read ``key`` from within ``section`` at any depth (comments stripped)."""
    if key in ("API_KEY_FILE", "NAME"):
        # Quoting and literal '#' are valid in paths and model names.
        doc = yaml.safe_load(text) or {}
        parent = doc
        if section == "EMBED_MODEL_ID":
            parent = doc.get("RAG") or {}
        elif section in AREAS:
            parent = doc.get("AREA_MODELS") or {}
        block = parent.get(section)
        value = block.get(key) if isinstance(block, dict) else None
        return value if isinstance(value, str) else None
    lines = text.splitlines()
    idx = _find_section(lines, section)
    if idx < 0:
        return None
    for _, line in _direct_fields(lines, idx):
        m = re.match(rf"\s+{re.escape(key)}:\s*(.*)$", line)
        if m:
            return m.group(1).split(" #", 1)[0].strip() or None
    return None


def _set_field(text: str, section: str, key: str, value: str) -> str:
    """Set ``key`` within ``section`` at any depth, inserting it if absent."""
    if key in ("API_KEY_FILE", "NAME"):
        if _get_field(text, section, key) == value:
            return text
        if key == "API_KEY_FILE":
            text = _remove_field(text, section, key)
            value = json.dumps(value, ensure_ascii=False)
        else:
            try:
                plain = yaml.safe_load("name: " + value)
            except yaml.YAMLError:
                plain = None
            if plain != {"name": value}:
                value = json.dumps(value, ensure_ascii=False)
    lines = text.splitlines()
    idx = _find_section(lines, section)
    if idx < 0:
        return text  # section not present; nothing to do
    for j, line in _direct_fields(lines, idx):
        m = re.match(rf"(\s+){re.escape(key)}:(?:\s.*)?$", line)
        if m:
            end = _field_end(lines, j)
            lines[j:end] = [f"{m.group(1)}{key}: {value}"]
            return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    # Not found in body -> insert just after the header at the body indent.
    indent = _body_indent(lines, idx)
    lines.insert(idx + 1, f"{' ' * indent}{key}: {value}")
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _remove_field(text: str, section: str, key: str) -> str:
    """Remove ``key`` (its line, block value, and leading comments) from
    ``section`` at any depth; no-op when absent."""
    lines = text.splitlines()
    idx = _find_section(lines, section)
    if idx < 0:
        return text
    for j, line in _direct_fields(lines, idx):
        m = re.match(rf"(\s+){re.escape(key)}:(?:\s.*)?$", line)
        if m:
            start = j
            # Absorb this key's leading comment lines.
            while start - 1 > idx and lines[start - 1].strip().startswith("#"):
                start -= 1
            end = _field_end(lines, j)
            del lines[start:end]
            return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    return text


def _list_section_keys(text: str, section: str) -> list:
    """Return the direct child keys present in ``section`` (at any depth)."""
    lines = text.splitlines()
    idx = _find_section(lines, section)
    if idx < 0:
        return []
    keys = []
    for _, line in _direct_fields(lines, idx):
        m = re.match(r"\s*([A-Za-z0-9_]+):", line)
        if m:
            keys.append(m.group(1))
    return keys


def _registry_section(section: str) -> str:
    """The provider-registry section that describes ``section``.

    A section name is two things at once here: WHERE a value is written in the
    YAML, and WHICH provider table describes it. For an ``AREA_MODELS`` entry the
    two differ — it lives under its own block (``ROUTER``) but is a partial
    ``MODEL_ID``, same providers and same keys — so every registry lookup goes
    through this and every text lookup keeps the block name.
    """
    return "MODEL_ID" if section in AREAS else section


def _prune_unsupported_params(text: str, section: str, provider: str) -> str:
    """Drop keys the ``provider`` doesn't consume for ``section`` (per the
    registry); keeps NAME/TYPE; unknown provider prunes nothing."""
    allowed = supported_keys(_registry_section(section), provider)
    if allowed is None:
        return text  # unknown provider/section — don't touch anything
    keep = allowed | {"NAME", "TYPE"}
    for key in _list_section_keys(text, section):
        if key not in keep:
            text = _remove_field(text, section, key)
    return text


def _clear_inference_params(text: str, section: str, keep: set | None = None) -> str:
    """Remove model-specific inference params (temperature, penalties, reasoning,
    …) from ``section`` on a model change; connection/identity keys untouched.

    ``keep`` preserves named inference keys (e.g. MAX_TOKENS). Clears the union
    of every provider's tunable set so leftovers from another provider go too.
    """
    keep = keep or set()
    reg = _registry_section(section)
    inference: set = set()
    for prov in providers(reg):
        t = tunable_params(reg, prov)
        if t:
            inference |= t
    present = set(_list_section_keys(text, section))
    for key in inference - keep:
        if key in present:
            text = _remove_field(text, section, key)
    return text


def _remove_top_section(text: str, section: str) -> str:
    """Remove a top-level ``section:`` block (header, body, and leading comments)
    — e.g. VISION_MODEL_ID when the user opts out."""
    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(rf"{re.escape(section)}:\s*$", line) or (
            re.match(rf"{re.escape(section)}:", line)
            and not line.split(":", 1)[1].strip()
        ):
            # Drop this section's already-emitted leading comments.
            while out and out[-1].lstrip().startswith("#"):
                out.pop()
            i += 1
            # Skip the indented body.
            while i < len(lines) and (not lines[i].strip() or lines[i][0].isspace()):
                if lines[i].strip() and not lines[i][0].isspace():
                    break
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _ensure_embed_section(text: str) -> str:
    """Ensure a ``RAG.EMBED_MODEL_ID`` block exists so embeddings can be
    configured even when RAG was disabled (its block may be absent entirely).

    Inserts a minimal ``EMBED_MODEL_ID`` (with a placeholder NAME/TYPE the prompts
    then overwrite) under an existing ``RAG:`` block, creating ``RAG:`` if needed.
    No-op when the block already exists."""
    lines = text.splitlines()
    if _find_section(lines, "EMBED_MODEL_ID") >= 0:
        return text

    block = ["  EMBED_MODEL_ID:", "    NAME: ", "    TYPE: ollama"]
    rag_idx = _find_section(lines, "RAG")
    if rag_idx >= 0:
        lines[rag_idx + 1 : rag_idx + 1] = block  # first children of RAG:
    else:
        lines = ["RAG:", *block, *lines]  # no RAG block yet — prepend one
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _commented_section_end(lines: list, section: str) -> int:
    """Index just past a commented-out ``# section:`` example block, or -1.

    Every template documents ``AREA_MODELS`` as a comment block; a real block
    written directly below it reads as that example's live counterpart, instead of
    landing wherever the file happens to end."""
    for i, line in enumerate(lines):
        if re.match(rf"#\s*{re.escape(section)}:\s*$", line.strip()):
            j = i + 1
            while j < len(lines) and lines[j].lstrip().startswith("#"):
                j += 1
            return j
    return -1


def _ensure_area_section(text: str, area: str) -> str:
    """Ensure ``AREA_MODELS.<area>`` exists as a block the prompts can write into.

    Every template ships ``AREA_MODELS`` commented out — the section's ABSENCE is
    what makes an area use the main model — so the block normally has to be
    created. The bare-name shorthand (``ROUTER: qwen3.5:1.7b``) is expanded in
    place, keeping the name: a block is needed as soon as TYPE or a connection key
    is set. No-op when the block already exists."""
    if _find_section(text.splitlines(), area) >= 0:
        return text

    name = _get_field(text, AREA_SECTION, area) or ""
    if area in _list_section_keys(text, AREA_SECTION):
        text = _remove_field(text, AREA_SECTION, area)  # shorthand -> block

    lines = text.splitlines()
    idx = _find_section(lines, AREA_SECTION)
    if idx >= 0:
        # Match the existing children's indent — mixed sibling indents are a YAML
        # error, so this can't assume the two spaces we'd write ourselves.
        indent = _body_indent(lines, idx)
        lines[idx + 1 : idx + 1] = [
            f"{' ' * indent}{area}:",
            f"{' ' * (indent + 2)}NAME: {name}",
        ]
    else:
        at = _commented_section_end(lines, AREA_SECTION)
        if at < 0:
            at = len(lines)
        lines[at:at] = [f"{AREA_SECTION}:", f"  {area}:", f"    NAME: {name}"]
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _clear_area_override(text: str, area: str) -> str:
    """Remove ``AREA_MODELS.<area>`` so the area follows the main chat model.

    "Same as chat" for an area is the ABSENCE of an override, not a copy of the
    chat block the way vision needs one: absence is what makes the area track a
    later chat-model change instead of freezing today's model into a duplicate.
    A now-empty ``AREA_MODELS:`` header goes too — by hand, since
    ``_remove_top_section`` would also absorb the commented example above it."""
    if area not in _list_section_keys(text, AREA_SECTION):
        return text
    text = _remove_field(text, AREA_SECTION, area)
    lines = text.splitlines()
    idx = _find_section(lines, AREA_SECTION)
    if idx >= 0 and not _list_section_keys(text, AREA_SECTION):
        del lines[idx]
        text = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    return text


def _area_configured(text: str, area: str) -> bool:
    """True when ``area`` has an override — block or bare-name shorthand."""
    return area in _list_section_keys(text, AREA_SECTION)


def _effective_type(text: str, section: str) -> str:
    """The provider TYPE in force for ``section``.

    An ``AREA_MODELS`` block is merged OVER ``MODEL_ID``, so an area that names no
    provider runs on the chat one — that, not a generic default, is what a prompt
    must offer and what decides which params are tunable."""
    typ = (_get_field(text, section, "TYPE") or "").lower()
    if not typ and section in AREAS:
        typ = (_get_field(text, "MODEL_ID", "TYPE") or "").lower()
    return typ or "ollama"


def _set_top_level(text: str, key: str, value: str) -> str:
    """Replace the first top-level ``key: ...`` line (column 0)."""
    out = []
    done = False
    for line in text.splitlines():
        if not done and re.match(rf"{re.escape(key)}:(?:\s.*)?$", line):
            out.append(f"{key}: {value}")
            done = True
        else:
            out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _set_top_level_or_add(text: str, key: str, value: str) -> str:
    """Set a top-level ``key``, appending it if the config doesn't have it yet."""
    if _get_top_level(text, key) is not None:
        return _set_top_level(text, key, value)
    sep = "" if text.endswith("\n") or not text else "\n"
    return f"{text}{sep}{key}: {value}\n"


def _sync_doc_max_tokens(text: str) -> str:
    """Set ``DOC_MAX_TOKENS`` to 25% of ``MAX_CONVERSATION_TOKENS`` (so the doc
    read cap scales with the context window); no-op if the latter is unparseable."""
    raw = _get_top_level(text, "MAX_CONVERSATION_TOKENS")
    if raw is None:
        return text
    try:
        ctx = int(str(raw).strip())
    except (TypeError, ValueError):
        return text
    doc = max(1, ctx // 4)  # 25% of the context window
    return _set_top_level_or_add(text, "DOC_MAX_TOKENS", str(doc))


def _get_in_section(text: str, section: str, key: str) -> Optional[str]:
    """Read the first indented ``key`` inside top-level ``section`` (or None)."""
    in_section = False
    for line in text.splitlines():
        if line and not line[0].isspace():
            in_section = line.split(":", 1)[0].strip() == section
        if in_section:
            m = re.match(rf"\s+{re.escape(key)}:\s*(.*)$", line)
            if m:
                return m.group(1).split(" #", 1)[0].strip() or None
    return None


def _get_top_level(text: str, key: str) -> Optional[str]:
    """Read the value of the first top-level ``key``, stripped of trailing comments."""
    for line in text.splitlines():
        m = re.match(rf"{re.escape(key)}:\s*(.*)$", line)
        if m:
            return m.group(1).split(" #", 1)[0].strip() or None
    return None


# Sentinel raised to abort an interactive flow (Ctrl+C / Ctrl+D / EOF). The
# caller catches it and leaves the config untouched.
class _Cancelled(Exception):
    """User aborted the configurator step (Ctrl+C / Ctrl+D)."""


_CANCEL_HINT = "  (Press Ctrl+C or Ctrl+D at any prompt to cancel — nothing is saved.)"


def _is_tty() -> bool:
    """True on an interactive terminal (dialogs can render); else the ``_ask_*``
    helpers fall back to plain ``input()`` so scripted use never blocks."""
    return (
        hasattr(sys.stdin, "isatty")
        and sys.stdin.isatty()
        and hasattr(sys.stdout, "isatty")
        and sys.stdout.isatty()
    )


# Sentinel returned by the custom dialogs when the user cancels (Esc / Cancel),
# distinct from a legitimately-empty text entry.
_DIALOG_CANCEL = object()

# Sentinel returned when the user steps back (Back button / Ctrl+B), distinct
# from cancel; only shown when a previous wizard step exists.
_DIALOG_BACK = object()


class _GoBack(Exception):
    """User asked to return to the previous wizard step (Back / Ctrl+B)."""


def _dialog_hint(confirm: str, allow_back: bool) -> str:
    """Build a dialog key hint, inserting the Back cue only when available."""
    parts = [confirm]
    if allow_back:
        parts.append("Ctrl+B to go back")
    parts.append("Esc to cancel")
    return " · ".join(parts)


def _dialog_buttons(ok, cancel, back=None) -> list:
    """OK / [Back] / Cancel button row; Back inserted only when ``back`` given."""
    buttons = [Button(text="OK", handler=ok)]
    if back is not None:
        buttons.append(Button(text="Back", handler=back))
    buttons.append(Button(text="Cancel", handler=cancel))
    return buttons


def _dialog_input(
    title: str,
    default: Optional[str] = None,
    suggestion: Optional[str] = None,
    required: bool = False,
    allow_back: bool = False,
):
    """Centered text-input dialog; returns the text, ``_DIALOG_CANCEL``, or
    ``_DIALOG_BACK`` (only when ``allow_back``).

    ``default`` prefills the box (editable in place); ``suggestion`` is a
    display-only hint returned as a fallback on empty Enter (unless ``required``,
    which then blocks an empty confirm). Enter confirms, Esc cancels, Ctrl+B
    steps back.
    """
    field = TextArea(
        text=default or "",
        multiline=False,
        wrap_lines=False,
    )
    # Put the cursor at the end so a prefilled default is editable / appendable.
    field.buffer.cursor_position = len(field.text)

    base_hint = _dialog_hint("Enter to confirm", allow_back)
    if suggestion:
        base_hint = f"Suggestion: {suggestion}  ·  " + base_hint
    hint_label = Label(text=base_hint)

    def _resolve() -> str:
        # Empty box + suggestion → use the suggestion, unless required.
        text = field.text
        if not text.strip() and suggestion and not required:
            return suggestion
        return text

    def _ok() -> None:
        value = _resolve()
        if required and not value.strip():
            hint_label.text = "This field is required — please enter a value."
            return
        get_app().exit(result=value)

    def _cancel() -> None:
        get_app().exit(result=_DIALOG_CANCEL)

    def _back() -> None:
        get_app().exit(result=_DIALOG_BACK)

    dialog = Dialog(
        title=title,
        body=HSplit([hint_label, field], padding=1),
        buttons=_dialog_buttons(_ok, _cancel, _back if allow_back else None),
        with_background=True,
    )

    kb = KeyBindings()

    @kb.add("enter")
    def _(event) -> None:
        _ok()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _cancel()

    if allow_back:

        @kb.add("c-b")
        def _(event) -> None:
            _back()

    app = Application(
        layout=Layout(dialog),
        key_bindings=kb,
        mouse_support=False,
        full_screen=True,
    )
    return app.run()


def _dialog_radio(
    title: str, options: list, default=None, info: str = "", allow_back: bool = False
):
    """Centered single-choice list (↑/↓ move, Enter confirms, Esc cancels);
    returns the chosen value, ``_DIALOG_CANCEL``, or ``_DIALOG_BACK``.

    ``options`` is ``[(value, label), …]``. ``info`` (optional) is shown above
    the list to surface the "Current setup" overview inside the dialog.

    ``select_on_focus`` is REQUIRED, not cosmetic — the same reason it is on
    ``tui._radio_pick``: a ``RadioList`` tracks the highlighted row separately from
    its committed ``current_value``, and the enter override below shadows the one
    binding that reconciles them. Without it the ``(*)`` marker stayed on the row
    it opened at while the arrows moved only the highlight, so a pick had to be
    committed with Space first (which nothing on screen says) and Enter otherwise
    confirmed a row the user had already moved off. It only covers the arrow and
    number keys, though, so the confirm reads :func:`highlighted_value` and
    :func:`commit_paging` extends the same reconciliation to PgUp/PgDn.
    """
    options = [
        (value, ANSI(label) if isinstance(label, str) and "\x1b[" in label else label)
        for value, label in options
    ]
    radio = RadioList(values=options, default=default, select_on_focus=True)

    def _ok() -> None:
        get_app().exit(result=highlighted_value(radio))

    def _cancel() -> None:
        get_app().exit(result=_DIALOG_CANCEL)

    def _back() -> None:
        get_app().exit(result=_DIALOG_BACK)

    # Bind Enter on the control itself (RadioList shadows a global Enter binding).
    widget_bindings(radio).add("enter")(lambda event: _ok())
    commit_paging(radio)

    body_items = []
    if info:
        body_items.append(Label(text=ANSI(info) if "\x1b[" in info else info))
    body_items.append(Label(text=_dialog_hint("↑/↓ move · Enter confirm", allow_back)))
    body_items.append(radio)

    dialog = Dialog(
        title=title,
        body=HSplit(body_items, padding=1),
        buttons=_dialog_buttons(_ok, _cancel, _back if allow_back else None),
        with_background=True,
    )

    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _cancel()

    if allow_back:

        @kb.add("c-b")
        def _(event) -> None:
            _back()

    app = Application(
        layout=Layout(dialog),
        key_bindings=kb,
        mouse_support=False,
        full_screen=True,
    )
    return app.run()


def _dialog_checkbox(title: str, options: list, checked: list, info: str = ""):
    """Centered multi-select checklist (↑/↓ move, Space toggle, Enter save, Esc
    cancels); returns the list of checked values, or ``_DIALOG_CANCEL``.

    ``options`` is ``[(value, label), …]``; ``checked`` is the initially-ticked
    values. Used by /features to flip the ENABLE_* toggles in one screen."""
    cb = CheckboxList(values=options)
    cb.current_values = list(checked)

    def _ok() -> None:
        get_app().exit(result=list(cb.current_values))

    def _cancel() -> None:
        get_app().exit(result=_DIALOG_CANCEL)

    # CheckboxList binds Enter to toggle; rebind it to save (Space still toggles).
    widget_bindings(cb).add("enter")(lambda event: _ok())

    body_items = []
    if info:
        body_items.append(Label(text=info))
    body_items.append(Label(text="  ↑/↓ move · Space toggle · Enter save · Esc cancel"))
    body_items.append(cb)

    dialog = Dialog(
        title=title,
        body=HSplit(body_items, padding=1),
        buttons=_dialog_buttons(_ok, _cancel),
        with_background=True,
    )

    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _cancel()

    app = Application(
        layout=Layout(dialog),
        key_bindings=kb,
        mouse_support=False,
        full_screen=True,
    )
    return app.run()


def _dialog_yesno(title: str, default: bool, allow_back: bool = False):
    """Centered yes/no dialog (Y/N or ←/→ + Enter); True/False,
    ``_DIALOG_CANCEL`` on Esc (distinct from "No"), or ``_DIALOG_BACK``."""

    def _yes() -> None:
        get_app().exit(result=True)

    def _no() -> None:
        get_app().exit(result=False)

    def _cancel() -> None:
        get_app().exit(result=_DIALOG_CANCEL)

    def _back() -> None:
        get_app().exit(result=_DIALOG_BACK)

    yes_btn = Button(text="Yes", handler=_yes)
    no_btn = Button(text="No", handler=_no)
    buttons = [yes_btn, no_btn]
    if allow_back:
        buttons.append(Button(text="Back", handler=_back))

    dialog = Dialog(
        title=title,
        body=HSplit(
            [Label(text=_dialog_hint("Y/N or ←/→ + Enter", allow_back))],
            padding=1,
        ),
        buttons=buttons,
        with_background=True,
    )

    kb = KeyBindings()

    @kb.add("y")
    @kb.add("Y")
    def _(event) -> None:
        _yes()

    @kb.add("n")
    @kb.add("N")
    def _(event) -> None:
        _no()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _cancel()

    if allow_back:

        @kb.add("c-b")
        def _(event) -> None:
            _back()

    app = Application(
        layout=Layout(dialog),
        key_bindings=kb,
        mouse_support=False,
        full_screen=True,
    )
    # Focus the default button so Tab/←/→ + Enter still works intuitively.
    app.layout.focus(yes_btn if default else no_btn)
    result = app.run()
    if result in (_DIALOG_CANCEL, _DIALOG_BACK):
        return result
    return bool(result)


def _ask(
    prompt: str,
    default: Optional[str] = None,
    suggestion: Optional[str] = None,
    required: bool = False,
    allow_back: bool = False,
) -> Optional[str]:
    """Prompt for a value, returning ``default`` on empty input/EOF/cancel.

    ``suggestion`` proposes a value without prefilling (empty Enter falls back to
    it, unless ``required`` — then it's display-only and an empty value re-asks).
    Cancelling raises ``_Cancelled``; stepping back raises ``_GoBack``.
    """
    if _is_tty():
        val = _dialog_input(
            prompt,
            default,
            suggestion=suggestion,
            required=required,
            allow_back=allow_back,
        )
        if val is _DIALOG_CANCEL:
            raise _Cancelled()
        if val is _DIALOG_BACK:
            raise _GoBack()
        val = val.strip()
        return val or default or (None if required else suggestion)

    # Non-TTY: show the suggestion in the bracket hint, but keep no prefill.
    hint = default or suggestion
    suffix = f" [{hint}]" if hint else ""
    while True:
        try:
            val = input(f"  {prompt}{suffix}: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise _Cancelled()
        resolved = val or default or (None if required else suggestion)
        if required and not (resolved and str(resolved).strip()):
            print("  This field is required — please enter a value.")
            continue
        return resolved


def _ask_required(
    prompt: str, default: Optional[str] = None, allow_back: bool = False
) -> str:
    """Prompt for a value; empty input keeps ``default``, or (with no default)
    re-asks. Cancelling raises ``_Cancelled``; stepping back raises ``_GoBack``."""
    if _is_tty():
        val = _dialog_input(
            prompt, default, required=default is None, allow_back=allow_back
        )
        if val is _DIALOG_CANCEL:
            raise _Cancelled()
        if val is _DIALOG_BACK:
            raise _GoBack()
        return val.strip() or (default or "")

    suffix = f" [{default}]" if default else ""
    while True:
        try:
            val = input(f"  {prompt}{suffix}: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise _Cancelled()
        resolved = val or (default or "")
        if not resolved and default is None:
            print("  This field is required — please enter a value.")
            continue
        return resolved


def _ask_choice(
    prompt: str,
    valid: set,
    default: Optional[str] = None,
    labels: Optional[dict] = None,
    info: str = "",
    allow_back: bool = False,
) -> str:
    """Prompt for one of ``valid`` keys, re-asking on an invalid entry.

    On a TTY with ``labels`` (``{key: human_label}``) this is a single-choice
    dialog (``info`` shown inside it); else a plain ``input()`` re-ask loop.
    Cancelling raises ``_Cancelled``; stepping back raises ``_GoBack``.
    """
    if _is_tty() and labels:
        # Preserve labels' insertion order.
        options = [(k, labels.get(k, k)) for k in labels if k in valid]
        chosen = _dialog_radio(
            prompt,
            options,
            default=default if default in valid else None,
            info=info,
            allow_back=allow_back,
        )
        if chosen is _DIALOG_CANCEL:
            raise _Cancelled()
        if chosen is _DIALOG_BACK:
            raise _GoBack()
        return chosen

    while True:
        answer = _ask_required(prompt, default, allow_back=allow_back)
        if answer in valid:
            return answer
        print(
            f"  '{answer}' is not a valid choice; please pick one of: "
            f"{', '.join(sorted(valid))}."
        )


def _ask_number(
    prompt: str,
    default: Optional[str] = None,
    kind: str = "int",
    allow_none: bool = False,
    allow_back: bool = False,
) -> Optional[str]:
    """Prompt for an int/float, re-asking until it parses.

    Enter/default returns ``default``; "none" returns None when ``allow_none``;
    a non-numeric entry re-prompts. Cancelling raises ``_Cancelled``; stepping
    back raises ``_GoBack``.
    """
    while True:
        answer = _ask_required(prompt, default, allow_back=allow_back)
        if allow_none and answer.strip().lower() == "none":
            return None
        try:
            if kind == "float":
                float(answer)
            elif kind in ("positive_int", "ollama_output"):
                value = _validate_param("", kind, answer)
                if value is None:
                    raise ValueError
                return value
            else:
                int(answer)
            return answer
        except ValueError:
            label = {
                "float": "a number",
                "positive_int": "a positive integer",
                "ollama_output": "a valid token limit (positive integer, -1 or -2)",
            }.get(kind, "an integer")
            # No scrollback in dialog mode → surface the error in the next title.
            msg = f"'{answer}' is not {label}" + (" (or 'none')" if allow_none else "")
            if _is_tty():
                prompt = f"{prompt.split(' — ')[0]} — {msg}"
            else:
                print(f"  {msg}; please try again.")


def _ask_bool(prompt: str, default: bool, allow_back: bool = False) -> bool:
    """Prompt yes/no, defaulting to ``default`` on empty input; cancelling raises
    ``_Cancelled``; stepping back raises ``_GoBack``."""
    if _is_tty():
        result = _dialog_yesno(prompt, default, allow_back=allow_back)
        if result is _DIALOG_CANCEL:
            raise _Cancelled()
        if result is _DIALOG_BACK:
            raise _GoBack()
        return result

    hint = "Y/n" if default else "y/N"
    try:
        val = input(f"  {prompt} ({hint}): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        raise _Cancelled()
    if not val:
        return default
    return val.startswith("y")


def _run_steps(text: str, steps: list) -> str:
    """Run a wizard's ordered steps with Back support, threading ``text`` through.

    Each step is ``fn(text, allow_back) -> text``: it prompts (passing
    ``allow_back`` to its ``_ask*`` call) and returns the patched text. Every
    step but the first is given ``allow_back=True``; a ``_GoBack`` from step *i*
    rewinds to step *i-1*, restoring the text as it was before that step ran so a
    re-answer replaces (not stacks on) the earlier one. ``_Cancelled`` propagates.
    """
    history = []  # text as it was BEFORE each executed step, indexed by step
    i = 0
    while i < len(steps):
        history = history[:i]
        history.append(text)
        try:
            text = steps[i](text, i > 0)
            i += 1
        except _GoBack:
            # Rewind to the previous step, restoring its pre-run text.
            i = max(0, i - 1)
            text = history[i]
    return text


def _set_bool(text: str, key: str, value: bool, section: Optional[str] = None) -> str:
    """Set a boolean toggle (``true``/``false``), top-level or within a section."""
    literal = "true" if value else "false"
    if section:
        return _set_in_section(text, section, key, literal)
    return _set_top_level(text, key, literal)


def _truthy(value: Optional[str]) -> bool:
    """Interpret a template's YAML scalar string as a bool (default True)."""
    return (value or "true").strip().lower() in ("true", "yes", "on", "1")


def _explicit_bool(value: Optional[str]) -> bool:
    """Like :func:`_truthy` but an ABSENT key is False (default off), for toggles
    whose default is off (memory auto-extraction, memory-write confirmation) —
    so a missing key prompts "No", not "Yes"."""
    return value is not None and value.strip().lower() in ("true", "yes", "on", "1")


def _prompt_provider_type(section: str, current: str) -> str:
    """Prompt for a provider TYPE (from the registry), returning the chosen
    canonical key; ``current`` is the default."""
    options = list(providers(_registry_section(section)))
    if current not in options:
        # Offer an unknown/legacy current value so it can be kept.
        options = [current] + options
    default_key = str(options.index(current) + 1)

    labels = {
        str(i): _PROVIDER_LABELS.get(prov, prov) for i, prov in enumerate(options, 1)
    }
    valid = set(labels)
    if not _is_tty():
        print(
            f"\n  Provider type for this model (current: {_PROVIDER_LABELS.get(current, current)})"
        )
        for k, lbl in labels.items():
            print(f"    {k}) {lbl}")
    choice = _ask_choice(
        f"Provider type (current: {_PROVIDER_LABELS.get(current, current)})",
        valid,
        default_key,
        labels=labels,
    )
    return options[int(choice) - 1]


def _prompt_mantle_protocol(text: str, section: str, allow_back: bool = False) -> str:
    """Prompt for and set ``section``'s Mantle API protocol; leaves an absent
    ``chat_completions`` (the default) unwritten so Enter-through is a no-op."""
    existing = _get_field(text, section, "API_PROTOCOL")
    current = existing or "chat_completions"
    default_key = next(
        (k for k, (v, _) in _MANTLE_PROTOCOLS.items() if v == current), "1"
    )
    labels = {k: desc for k, (_, desc) in _MANTLE_PROTOCOLS.items()}
    if not _is_tty():
        print("  Mantle API protocol:")
        for k, lbl in labels.items():
            print(f"    {k}) {lbl}")
    choice = _ask_choice(
        "Mantle API protocol",
        set(_MANTLE_PROTOCOLS),
        default_key,
        labels=labels,
        allow_back=allow_back,
    )
    chosen = _MANTLE_PROTOCOLS[choice][0]
    if chosen != existing and not (existing is None and chosen == "chat_completions"):
        text = _set_field(text, section, "API_PROTOCOL", chosen)
    return text


def _optional_field_step(section: str, key: str, prompt: str, default: str = ""):
    """A step for an optional connection field: set it only when non-blank
    (blank keeps the current value / the provider's env default). ``default`` is
    the suggestion when nothing is configured yet. Returns
    ``fn(text, allow_back)``."""

    def _step(text: str, allow_back: bool) -> str:
        v = _ask(
            prompt, _get_field(text, section, key) or default, allow_back=allow_back
        )
        return _set_field(text, section, key, v) if v else text

    return _step


def _connection_steps(section: str, provider: str) -> list:
    """Back-able steps for the connection/auth keys ``provider`` needs (per the
    registry). Each is ``fn(text, allow_back) -> text``; shared by /config, /models."""
    allowed = supported_keys(_registry_section(section), provider) or set()
    steps = []

    host_label, host_default, port_label, port_default = _HOST_PORT_PROMPTS.get(
        provider, _GENERIC_HOST_PORT
    )
    if "HOST" in allowed:
        steps.append(_optional_field_step(section, "HOST", host_label, host_default))
    if "PORT" in allowed:
        steps.append(_optional_field_step(section, "PORT", port_label, port_default))
    if "REGION" in allowed:
        steps.append(
            lambda t, b: _set_field(
                t,
                section,
                "REGION",
                _ask(
                    "AWS region",
                    _get_field(t, section, "REGION") or "us-east-1",
                    allow_back=b,
                )
                or "us-east-1",
            )
        )
    if "INPUT_FORMAT" in allowed:
        steps.append(
            lambda t, b: _set_field(
                t,
                section,
                "INPUT_FORMAT",
                _ask(
                    "Input format (openai_chat | huggingface)",
                    _get_field(t, section, "INPUT_FORMAT") or "openai_chat",
                    allow_back=b,
                )
                or "openai_chat",
            )
        )
    if "API_PROTOCOL" in allowed and provider == "mantle":
        # Mantle's protocol is a required 3-way choice; OpenAI's is an advanced
        # hand-set opt-in the configurator doesn't prompt for.
        steps.append(lambda t, b: _prompt_mantle_protocol(t, section, allow_back=b))
    if provider == "litellm":
        if "API_BASE" in allowed:
            steps.append(
                _optional_field_step(
                    section, "API_BASE", "LiteLLM API base URL (optional)"
                )
            )
        if "API_KEY" in allowed:
            steps.append(
                _optional_field_step(
                    section,
                    "API_KEY",
                    "LiteLLM API key (optional, or via the provider's env var)",
                )
            )
    if provider == "anthropic":
        if "API_KEY" in allowed:
            steps.append(
                _optional_field_step(
                    section,
                    "API_KEY",
                    "Anthropic API key (optional, or via ANTHROPIC_API_KEY env var)",
                )
            )
        if "ENDPOINT_URL" in allowed:
            steps.append(
                _optional_field_step(
                    section,
                    "ENDPOINT_URL",
                    "Anthropic base URL (optional, blank for api.anthropic.com)",
                )
            )
    if provider == "openai" and "API_BASE" in allowed:
        # Optional OpenAI-compatible server; blank keeps api.openai.com.
        steps.append(
            _optional_field_step(
                section,
                "API_BASE",
                "OpenAI-compatible base URL (optional, blank for the OpenAI API)",
            )
        )
        if "API_KEY" in allowed:
            steps.append(
                _optional_field_step(
                    section,
                    "API_KEY",
                    "API key (optional; blank uses OPENAI_API_KEY, local servers need none)",
                )
            )
    if provider == "mlx":
        # HOST/PORT above is the ordinary path; these cover a server behind a
        # proxy/path or an auth layer, so both are optional (blank = unused).
        if "API_BASE" in allowed:
            steps.append(
                _optional_field_step(
                    section,
                    "API_BASE",
                    "MLX base URL (optional; blank uses http://HOST:PORT/v1)",
                )
            )
        if "API_KEY" in allowed:
            steps.append(
                _optional_field_step(
                    section,
                    "API_KEY",
                    "API key (optional; a local MLX server needs none)",
                )
            )
    if provider == "gemini":

        def key_file(t, b):
            default = _get_field(t, section, "API_KEY_FILE")
            if not default and _effective_type(t, "MODEL_ID") == "gemini":
                default = _get_field(t, "MODEL_ID", "API_KEY_FILE")
            path = _ask(
                "Gemini API key file (optional; blank uses an environment key)",
                default or "",
                allow_back=b,
            )
            return _set_field(t, section, "API_KEY_FILE", path) if path else t

        steps.append(key_file)
    if provider == "nebius":
        steps.append(
            _optional_field_step(
                section,
                "API_BASE",
                "Nebius API base URL",
                nebius.DEFAULT_BASE_URL,
            )
        )
        steps.append(
            _optional_field_step(
                section,
                "API_KEY",
                "Nebius API key (optional; blank uses NEBIUS_API_KEY)",
            )
        )

    # Embeddings: optional real output dimension; blank uses runtime detection.
    if section == "EMBED_MODEL_ID":
        steps.append(
            _optional_field_step(
                section,
                "DIMENSION",
                "Embedding dimension (optional; blank = auto-detect)",
            )
        )

    return steps


def _print_credential_note(provider: str) -> None:
    """Print the env-based auth note for a provider (the configurator can't set
    these keys itself)."""
    if provider == "bedrock":
        print("  Note: Bedrock uses your AWS credentials (`aws configure`) or a")
        print("  Bedrock API key (AWS_BEARER_TOKEN_BEDROCK env var).")
    elif provider == "mantle":
        print("  Note: Mantle uses your AWS credentials, or a Bedrock API key")
        print("  (BEDROCK_API_KEY env var / MODEL_ID.API_KEY).")
    elif provider == "sagemaker":
        print("  Note: SageMaker uses your AWS credentials; NAME is the endpoint name.")
    elif provider == "openai":
        print("  Note: OpenAI reads the OPENAI_API_KEY environment variable")
        print("  (set it in your shell or the config ENV section).")
    elif provider == "gemini":
        print(
            "  Google AI Studio credentials: API_KEY_FILE, GOOGLE_API_KEY or GEMINI_API_KEY."
        )
    elif provider == "nebius":
        print("  Note: Nebius Token Factory reads NEBIUS_API_KEY, or API_KEY")
        print("  in the model section. Set the key in your shell or config ENV.")
    elif provider == "anthropic":
        print("  Note: Anthropic (Claude API) reads the ANTHROPIC_API_KEY env")
        print("  var, or MODEL_ID.API_KEY. This is the direct api.anthropic.com")
        print("  API — not Bedrock Mantle's 'anthropic' protocol.")
    elif provider == "mlx":
        print("  Note: the MLX server needs no credentials. Start it before use,")
        print("  and enter the model id it serves as NAME (its served name, or")
        print("  the model path/repo when no served name is set).")


def _build_config(
    provider: str, default_model: str, template_text: str, template_file: str = ""
) -> str:
    """Prompt for the fields that vary and patch them into the template.

    Only commonly-changed fields are prompted; the rest keep the template's
    values (each default read from it, so Enter-through works). openai/anthropic/
    sagemaker/litellm reuse the Ollama-shaped base and transform their sections;
    a provider shipping its own template is filled in place, with nothing pruned.
    """
    text = template_text
    transform_from_base = (
        template_file == "config.yaml.example" and provider != "ollama"
    )

    # Drop documentation-only STOP sequences from a generated config.
    text = _remove_field(text, "MODEL_ID", "STOP")
    text = _remove_field(text, "VISION_MODEL_ID", "STOP")

    # For providers reusing the Ollama-shaped base, set TYPE and prune unsupported
    # keys. OpenAI/Anthropic serve vision too, and an MLX server can host a
    # multimodal model, so mirror the vision section's TYPE to them (the user still
    # picks it in the vision prompts); SageMaker/LiteLLM leave vision as Ollama.
    if transform_from_base:
        text = _set_in_section(text, "MODEL_ID", "TYPE", provider)
        text = _prune_unsupported_params(text, "MODEL_ID", provider)
        if (
            provider in ("openai", "anthropic", "mlx")
            and _find_section(text.splitlines(), "VISION_MODEL_ID") >= 0
        ):
            text = _set_in_section(text, "VISION_MODEL_ID", "TYPE", provider)
            text = _prune_unsupported_params(text, "VISION_MODEL_ID", provider)

    # --- Chat model --- (name → connection → max_tokens → context, all Back-able)
    def _name_step(t, b):
        # default_model is an example (suggestion, not prefilled); name is mandatory.
        m = _ask(
            "Chat model name", suggestion=default_model, required=True, allow_back=b
        )
        return _set_in_section(t, "MODEL_ID", "NAME", m) if m else t

    text = _run_steps(
        text,
        [
            _name_step,
            *_connection_steps("MODEL_ID", provider),
            lambda t, b: _prompt_max_tokens(t, "MODEL_ID", allow_back=b),
            *(
                [lambda t, b: _prompt_num_batch(t, "MODEL_ID", allow_back=b)]
                if provider == "ollama"
                else []
            ),
            _prompt_context_window,
        ],
    )

    if provider == "gemini":
        key_path = _get_field(text, "MODEL_ID", "API_KEY_FILE")
        if key_path and _effective_type(text, "EMBED_MODEL_ID") == "gemini":
            text = _set_field(text, "EMBED_MODEL_ID", "API_KEY_FILE", key_path)

    # --- Vision model (optional) ---
    # Full section flow (provider choice + connection + Back), same as /models — so
    # vision isn't locked to the chat provider and each step is Back-able. The
    # template always carries a VISION_MODEL_ID block for the prompts to write into.
    if _ask_bool("Configure a vision model (for image description)?", True):
        text = _prompt_model_section(text, "VISION_MODEL_ID", is_llm=False)
    else:
        text = _remove_top_section(text, "VISION_MODEL_ID")

    # --- Embeddings model (optional; powers RAG + episodic memory) ---
    if _ask_bool("Configure an embeddings model (for RAG / episodic memory)?", True):
        text = _prompt_model_section(text, "EMBED_MODEL_ID", is_llm=False)

    # --- Profile ---
    profile = _ask("Profile name (isolates your data)", getpass.getuser() or "default")
    if profile:
        text = _set_in_section(text, "PROFILE", "NAME", profile)

    # --- Web search provider (independent of the chat model) ---
    text = _prompt_search_settings(text)

    # --- Other feature toggles (default from the template) ---
    text = _set_bool(
        text,
        "ENABLE_RAG",
        _ask_bool(
            "Enable RAG (document indexing & search)?",
            _truthy(_get_top_level(text, "ENABLE_RAG")),
        ),
    )
    text = _set_bool(
        text,
        "ENABLE_EPISODIC_MEMORY",
        _ask_bool(
            "Enable episodic memory (learn from past tasks)?",
            _truthy(_get_top_level(text, "ENABLE_EPISODIC_MEMORY")),
        ),
    )
    learning = _ask_bool(
        "Enable local playbook learning (no extra model calls)?",
        _truthy(_get_top_level(text, "ENABLE_PLAYBOOK")),
    )
    text = _set_bool(text, "ENABLE_PLAYBOOK", learning)
    reviewing = _ask_bool(
        "Enable supervised peer review (reviewer and chat-model correction rounds)?",
        _explicit_bool(_get_top_level(text, "ENABLE_REVIEW")),
    )
    text = _set_bool(text, "ENABLE_REVIEW", reviewing)
    memory = _ask_bool(
        "Enable persistent memory (agent curates MEMORY.md)?",
        _truthy(_get_top_level(text, "ENABLE_MEMORY")),
    )
    text = _set_bool(text, "ENABLE_MEMORY", memory)
    if memory:
        # Auto-extraction defaults OFF (writes without a confirmation prompt), so
        # an absent key means "not yet chosen" -> default the prompt to No.
        text = _set_bool(
            text,
            "ENABLE_MEMORY_AUTO_EXTRACTION",
            _ask_bool(
                "Auto-extract durable facts to MEMORY.md after each turn (no prompt)?",
                _explicit_bool(_get_top_level(text, "ENABLE_MEMORY_AUTO_EXTRACTION")),
            ),
        )
    text = _set_bool(
        text,
        "ENABLE_SKILLS",
        _ask_bool(
            "Enable agent skills (SKILL.md instruction packs)?",
            _truthy(_get_top_level(text, "ENABLE_SKILLS")),
        ),
    )
    text = _set_bool(
        text,
        "ENABLE_WEB_CRAWL",
        _ask_bool(
            "Enable web crawler (fetch URLs)?",
            _truthy(_get_top_level(text, "ENABLE_WEB_CRAWL")),
        ),
    )

    routing = _ask_bool(
        "Enable query routing (route queries to tool subsets)?",
        _truthy(_get_top_level(text, "ENABLE_ROUTING")),
    )
    text = _set_bool(text, "ENABLE_ROUTING", routing)
    if routing:
        orchestration = _ask_bool(
            "Enable orchestration (decompose complex tasks)?",
            _truthy(_get_top_level(text, "ENABLE_ORCHESTRATION")),
        )
    else:
        orchestration = False
    text = _set_bool(text, "ENABLE_ORCHESTRATION", orchestration)

    # --- Per-area models (the internal calls that run beside the answer) ---
    # Only for the areas whose feature was just switched ON — a model for a call
    # that never happens is dead config. Each offers "same as chat" first, and
    # answering yes writes NOTHING (absence is what makes the area follow the chat
    # model), so Enter-through leaves the template exactly as it was. SUMMARY has
    # no toggle to hang off, so it stays a /models-only choice.
    for area, enabled in (
        ("ROUTER", routing),
        ("ORCHESTRATOR", orchestration),
        ("REVIEWER", reviewing),
    ):
        if enabled:
            text = _prompt_model_section(text, area, is_llm=False)
    if reviewing:
        text = _prompt_review_settings(text)

    text = _set_bool(
        text,
        "USE_PROFILING",
        _ask_bool(
            "Enable user profiling (personalized responses)?",
            _truthy(_get_in_section(text, "PROFILE", "USE_PROFILING")),
        ),
        section="PROFILE",
    )

    text = _set_bool(
        text,
        "REQUIRE_BASH_CONFIRMATION",
        _ask_bool(
            "Ask for confirmation before each shell command (execute_bash)?",
            _truthy(_get_top_level(text, "REQUIRE_BASH_CONFIRMATION")),
        ),
    )
    text = _set_bool(
        text,
        "REQUIRE_WRITE_CONFIRMATION",
        _ask_bool(
            "Ask for confirmation before each file write (fs_write/file_edit)?",
            _truthy(_get_top_level(text, "REQUIRE_WRITE_CONFIRMATION")),
        ),
    )
    # Memory-write confirmation defaults OFF (the agent auto-saves), so an absent
    # key means "not chosen" -> default the prompt to No.
    text = _set_bool(
        text,
        "REQUIRE_MEMORY_CONFIRMATION",
        _ask_bool(
            "Ask for confirmation before each memory write?",
            _explicit_bool(_get_top_level(text, "REQUIRE_MEMORY_CONFIRMATION")),
        ),
    )
    text = _set_bool(
        text,
        "REQUIRE_GIT_CONFIRMATION",
        _ask_bool(
            "Ask for confirmation before overriding a git safety refusal?",
            _truthy(_get_top_level(text, "REQUIRE_GIT_CONFIRMATION")),
        ),
    )

    return text


def _run_configurator(dest: Path) -> Optional[Path]:
    """Pick a provider, fill the template, write to ``dest`` (caller handles
    first-run/overwrite gating); returns the Path, or None if a template's missing."""
    original = dest.read_text() if dest.exists() else None
    provider_labels = {k: label for k, (_, _, label, _) in _PROVIDERS.items()}
    if not _is_tty():
        print(_CANCEL_HINT)
        print("\n  Choose your LLM provider:")
        for k, lbl in provider_labels.items():
            print(f"    {k}) {lbl}")
    choice = _ask_choice(
        "Choose your LLM provider", set(_PROVIDERS), "1", labels=provider_labels
    )

    provider, template_file, label, default_model = _PROVIDERS[choice]
    template_path = _templates_dir() / template_file
    if not template_path.is_file():
        print_error(f"Template not found: {template_path}. Cannot continue setup.")
        return None

    template_text = template_path.read_text()
    config_text = _build_config(provider, default_model, template_text, template_file)

    if not _save_config_update(dest, original, config_text):
        return None

    print(f"\n  Config written to:\n    {dest}")
    # Env-based auth reminder survives to scrollback after the restart.
    _print_credential_note(provider)
    print(
        f"\n  This file lives in the config/ folder of your app home ({dest.parent.parent}),"
    )
    print("  which also holds the rest of your runtime data (plans, tasks,")
    print("  conversations, RAG indexes, episodic memory, the ACE playbook, and")
    print("  an mcp/ folder for external MCP servers).")
    print("\n  Only the most common settings were configured here. The file")
    print("  contains many more options you can edit any time — per-model")
    print("  inference parameters (temperature, top_p, penalties, …), the")
    print("  embedding model, RAG / episodic-memory / playbook tuning, retry and")
    print("  compaction limits, and the routing / orchestrator / system prompts.")
    print("  See the README's 'Model Parameters' and 'Configuration' sections")
    print("  for the full list of arguments per provider.")
    print("=" * 64 + "\n")
    return dest


def run_first_run_setup() -> Optional[Path]:
    """Interactively create a first ``config.yaml``; returns the Path or None."""
    dest = _config_to_edit()

    # On a TTY the confirm dialog carries the framing; only the non-TTY fallback
    # prints the banner (a full-screen dialog would wipe it anyway).
    if not _is_tty():
        print()
        print("=" * 64)
        print("  Welcome to Mnemo AI — first-run setup")
        print("=" * 64)
        print(f"  No config found. Let's create one at:\n    {dest}\n")

    try:
        answer = _ask("Set up a config now? (Y/n)", "Y")
        if answer and answer.strip().lower().startswith("n"):
            print("  Skipped. Copy a template to that path manually to get started.")
            return None

        return _run_configurator(dest)
    except (KeyboardInterrupt, _Cancelled):
        print("\n  Setup cancelled. No config was written.")
        return None


_PLAYBOOK_SETTINGS = {
    "MAX_ENTRIES": ("Active notes before archival (at least 1)", 500, "int", 1, None),
    "MAX_INJECT": (
        "Candidate notes per turn (0 = none; at most 2 per outcome)",
        10,
        "int",
        0,
        None,
    ),
}


def _settings_options(text: str, section: str) -> dict:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a mapping")
    options = data.get(section)
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError(f"{section} must be a mapping")
    return options


def _set_settings_option(text: str, section: str, key: str, value: str) -> str:
    """Edit a direct child only, retaining unrelated fields and block comments."""
    lines = text.splitlines()
    idx = next(
        (
            i
            for i, line in enumerate(lines)
            if re.match(rf"^{re.escape(section)}\s*:", line)
        ),
        -1,
    )
    if idx < 0:
        return (
            text
            + ("" if text.endswith("\n") else "\n")
            + f"{section}:\n  {key}: {value}\n"
        )
    tail = lines[idx].split(":", 1)[1].split(" #", 1)[0].strip()
    if tail and not tail.startswith("#"):
        # A flow mapping needs expansion before individual fields can be edited.
        if tail not in ("{}", "null", "~") and not (
            tail.startswith("{") and tail.endswith("}")
        ):
            raise ValueError(
                f"Expand {section} into a block mapping before editing its settings"
            )
        options = _settings_options(text, section)
        options[key] = yaml.safe_load(value)
        expanded = yaml.safe_dump({section: options}, sort_keys=False)
        expanded_lines = expanded.rstrip().splitlines()
        comment = lines[idx].partition(" #")[2]
        if comment:
            expanded_lines[0] += f" #{comment}"
        lines[idx : idx + 1] = expanded_lines
    else:
        end = idx + 1
        while end < len(lines):
            if (
                lines[end].strip()
                and not lines[end].lstrip().startswith("#")
                and _indent_of(lines[end]) == 0
            ):
                break
            end += 1
        indent = min(
            (
                _indent_of(line)
                for line in lines[idx + 1 : end]
                if line.strip() and not line.lstrip().startswith("#")
            ),
            default=2,
        )
        found = next(
            (
                j
                for j in range(idx + 1, end)
                if _indent_of(lines[j]) == indent
                and re.match(rf"\s*{re.escape(key)}:", lines[j])
            ),
            None,
        )
        if found is None:
            lines.insert(idx + 1, f"{' ' * indent}{key}: {value}")
        else:
            last = found + 1
            while (
                last < end and lines[last].strip() and _indent_of(lines[last]) > indent
            ):
                last += 1
            comment = lines[found].partition(" #")[2]
            lines[found:last] = [
                f"{' ' * indent}{key}: {value}" + (f" #{comment}" if comment else "")
            ]
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _prompt_playbook_settings(text: str) -> str:
    current = _get_top_level(text, "ENABLE_PLAYBOOK")
    enabled = _truthy(current) if current is not None else True
    selected = _ask_bool(
        "Enable local playbook learning (no extra model calls)?", enabled
    )
    if selected != enabled:
        text = _set_top_level_or_add(
            text, "ENABLE_PLAYBOOK", "true" if selected else "false"
        )
    return _prompt_scoped_settings(text, "PLAYBOOK", _PLAYBOOK_SETTINGS)


def _prompt_review_settings(text: str) -> str:
    return _prompt_scoped_settings(text, "REVIEW", _REVIEW_SETTINGS)


def _prompt_scoped_settings(text: str, section: str, specs: dict) -> str:
    steps = []
    for key, spec in specs.items():

        def step(current, back, key=key, spec=spec):
            label, default, kind, minimum, maximum = spec
            options = _settings_options(current, section)
            hint = str(options.get(key, default))
            while True:
                raw = _ask_number(label, default=hint, kind=kind, allow_back=back)
                try:
                    parsed = (
                        (int(raw) if kind == "int" else float(raw))
                        if raw is not None
                        else None
                    )
                except (ValueError, TypeError, OverflowError):
                    parsed = None
                if (
                    parsed is not None
                    and math.isfinite(parsed)
                    and parsed >= minimum
                    and (maximum is None or parsed <= maximum)
                ):
                    if key in options and parsed == options[key]:
                        return current
                    literal = str(int(parsed)) if parsed == int(parsed) else str(parsed)
                    return _set_settings_option(current, section, key, literal)
                hint = str(default)
                label = spec[0] + " — value outside the allowed range"

        steps.append(step)
    return _run_steps(text, steps)


def run_playbook_settings() -> Optional[Path]:
    """Enable/disable and tune local learning without model settings."""
    return _run_scoped_settings("playbook", _prompt_playbook_settings)


def run_review_settings() -> Optional[Path]:
    """Tune only review budgets; keep the session and its on/off choice."""
    return _run_scoped_settings("review", _prompt_review_settings)


def run_search_settings() -> Optional[Path]:
    """Select a search provider and key without rewriting model configuration."""
    return _run_scoped_settings("search", _prompt_search_settings)


def _prompt_search_settings(text: str) -> str:
    settings = yaml.safe_load(text) or {}
    current = str(settings.get("WEB_SEARCH_PROVIDER") or "brave").lower()
    provider = _ask_choice(
        "Web search provider",
        {"brave", "tavily", "off"},
        default=current if current in SEARCH_PROVIDERS else "brave",
        labels={**SEARCH_PROVIDERS, "off": "Disable web search"},
        info="Tavily also offers advanced search and Extract/Crawl/Map. API credits apply.",
    )
    if provider == "off":
        return _set_top_level_or_add(text, "ENABLE_WEB_SEARCH", "false")
    text = _set_top_level_or_add(text, "WEB_SEARCH_PROVIDER", provider)
    key_name = KEY_NAMES[provider]
    existing = api_key_for(provider, settings)
    replace = existing and _ask_bool(
        f"Replace the saved {SEARCH_PROVIDERS[provider]} API key?", False
    )
    if not existing or replace:
        key = usable_key(
            _ask(
                f"{SEARCH_PROVIDERS[provider]} API key (blank to keep existing or skip)",
                "",
            )
        )
        if key:
            # Quote the scalar so punctuation can never change the YAML structure.
            text = _set_top_level_or_add(text, key_name, json.dumps(key))
            existing = key
    if not existing:
        print(f"  No {key_name} set — web search remains disabled.")
    return _set_top_level_or_add(
        text, "ENABLE_WEB_SEARCH", "true" if existing else "false"
    )


def _run_scoped_settings(label, prompt) -> Optional[Path]:
    dest = _config_to_edit()
    if not dest.is_file():
        print_error("No config.yaml found. Run /config first.")
        return None
    text = dest.read_text()
    try:
        new_text = prompt(text)
    except (KeyboardInterrupt, _Cancelled):
        print_notice(f"Cancelled; {label} settings unchanged.")
        return None
    except yaml.YAMLError:
        print_error(f"Cannot parse config.yaml; {label} settings unchanged.")
        return None
    except ValueError as e:
        print_error(f"{label.capitalize()} settings unchanged: {e}")
        return None
    if new_text == text:
        print_notice(f"{label.capitalize()} settings unchanged.")
        return None
    return dest if _save_config_update(dest, text, new_text) else None


def _save_config_update(dest: Path, original: Optional[str], updated: str) -> bool:
    """Publish one dialog's edit only if its input still matches the live file."""
    try:
        if not isinstance(yaml.safe_load(updated), dict):
            raise ValueError("Configuration must be a YAML mapping")
        target = dest.resolve()
        with file_lock(str(target) + ".lock"):
            current = target.read_text() if target.exists() else None
            if current != original:
                print_error(
                    "Configuration changed while the dialog was open; please try again."
                )
                return False
            atomic_write_text(str(target), updated, preserve_mode=True)
        return True
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print_error(
            f"Could not save configuration ({type(exc).__name__}); original preserved."
        )
        return False


def run_reconfigure() -> Optional[Path]:
    """Re-run the configurator over an existing config (``/config``), confirming
    the overwrite first; returns the written Path or None."""
    dest = _config_to_edit()

    # On a TTY the dialogs carry the caveat, so only the non-TTY fallback prints
    # the banner/WARNING here.
    if not _is_tty():
        print()
        print("=" * 64)
        print("  Reconfigure Mnemo AI")
        print("=" * 64)
        if dest.is_file():
            print(
                f"  WARNING: this will OVERWRITE your existing config at:\n    {dest}"
            )
            print("  Your current settings will be replaced by the answers you give")
            print(
                "  now. (Other runtime data — conversations, memory, etc. — is kept.)"
            )
        else:
            print(f"  No config found yet; this will create one at:\n    {dest}")

    # Fold the overwrite caveat into the confirmation so a TTY still sees it.
    if dest.is_file():
        confirm_q = "Reconfigure now? This OVERWRITES your existing config (y/N)"
    else:
        confirm_q = "Create a new config now? (y/N)"

    try:
        answer = _ask(confirm_q, "N")
        if not (answer and answer.strip().lower().startswith("y")):
            print("  Cancelled. Existing config left untouched.")
            return None

        return _run_configurator(dest)
    except (KeyboardInterrupt, _Cancelled):
        print("\n  Reconfigure cancelled. Existing config left untouched.")
        return None


# /models-overridable sections: key -> (config section, label, is_chat_llm — the
# LLM also gets the context-window prompt).
_MODEL_SECTIONS = {
    "1": ("MODEL_ID", "Chat model", True),
    "2": ("VISION_MODEL_ID", "Vision model", False),
    "3": ("EMBED_MODEL_ID", "Embeddings model", False),
    # The internal calls that may run on their own model (AREA_MODELS). Each is a
    # partial MODEL_ID, so they reuse the chat model's provider table; the job
    # wording is the area registry's, so /models and /doctor say the same thing.
    "4": ("ROUTER", f"Router model — {AREA_DESCRIPTIONS['ROUTER']}", False),
    "5": (
        "ORCHESTRATOR",
        f"Orchestrator model — {AREA_DESCRIPTIONS['ORCHESTRATOR']}",
        False,
    ),
    "6": ("SUMMARY", f"Summary model — {AREA_DESCRIPTIONS['SUMMARY']}", False),
    "8": ("REVIEWER", f"Reviewer model — {AREA_DESCRIPTIONS['REVIEWER']}", False),
}

# The feature each area's work depends on: area -> (toggle, its name in a prompt).
# A model for an area whose feature is off would never run, so the row SAYS so
# rather than disappearing — a missing row reads as a missing feature. SUMMARY has
# no gate: compaction always runs.
_AREA_FEATURE = {
    "ROUTER": ("ENABLE_ROUTING", "Query routing"),
    "ORCHESTRATOR": ("ENABLE_ORCHESTRATION", "Orchestration"),
    "REVIEWER": ("ENABLE_REVIEW", "Peer review"),
}


class ModelOverride(NamedTuple):
    """What ``/models`` wrote: the file, plus what it takes to apply the change.

    A bare Path can only say "something changed", which leaves the caller no
    option but the broadest apply there is. ``section`` names the block that was
    edited — one of the registry sections, or an ``AREA_MODELS`` area — and
    ``enabled_feature`` says whether the area's feature toggle was turned on in
    the same edit (an area model alone is re-pointable in a running process; the
    feature behind it is wired at startup).
    """

    path: Path
    section: str
    enabled_feature: bool = False
    # Presentation metadata only. The caller still chooses the same reload or
    # restart path using section/enabled_feature.
    label: str = "Model"
    model_name: str = ""
    model_type: str = ""
    parameters_reset: bool = False
    follows_chat: bool = False


def _parameters_were_reset(before: str, after: str, section: str) -> bool:
    """True only for cleared inference keys that remain absent after the edit.

    The vision shortcut can copy Chat's values back in after clearing its old
    parameters; those copied values are not a reset to provider defaults.
    """
    cleared = _clear_inference_params(before, section)
    removed = set(_list_section_keys(before, section)) - set(
        _list_section_keys(cleared, section)
    )
    return bool(removed - set(_list_section_keys(after, section)))


def _area_gate(text: str, section: str) -> Optional[tuple]:
    """``(toggle, name)`` when ``section`` is an area whose feature is currently
    off, else None (not an area, or already enabled)."""
    entry = _AREA_FEATURE.get(section)
    if entry and not _truthy(_get_top_level(text, entry[0])):
        return entry
    return None


def _section_summary(text: str, section: str, fallback_type: str = "") -> Optional[str]:
    """One-line summary of a model section (e.g. ``bedrock-mantle / … (us-east-1,
    anthropic)``), or None if not configured. ``fallback_type`` names the provider
    when the section itself doesn't (an area inherits the chat model's)."""
    name = _get_field(text, section, "NAME")
    if not name:
        return None
    raw_type = _get_field(text, section, "TYPE") or fallback_type or "?"
    typ = _PROVIDER_LABELS.get(raw_type, raw_type)
    extras = []
    host = _get_field(text, section, "HOST")
    port = _get_field(text, section, "PORT")
    if host:
        extras.append(f"{host}:{port}" if port else host)
    region = _get_field(text, section, "REGION")
    if region:
        extras.append(region)
    protocol = _get_field(text, section, "API_PROTOCOL")
    if protocol:
        extras.append(protocol)
    suffix = f" ({', '.join(extras)})" if extras else ""
    return f"{typ} / {name}{suffix}"


def _prompt_max_tokens(text: str, section: str, allow_back: bool = False) -> str:
    """Prompt for the optional MAX_TOKENS of a section (Enter/'none' → remove the
    key = provider default; a number → set it)."""
    answer = _ask_number(
        "Max output tokens per reply (MAX_TOKENS, 'none' for provider default)",
        default="none",
        kind=(
            "ollama_output"
            if _effective_type(text, section) == "ollama"
            else "positive_int"
        ),
        allow_none=True,
        allow_back=allow_back,
    )
    if answer is None:
        return _remove_field(text, section, "MAX_TOKENS")
    return _set_field(text, section, "MAX_TOKENS", answer)


def _use_named_ollama_limit(text: str, native_key: str) -> str:
    """Move a raw chat limit to its editable setting, preserving other options."""
    chat = yaml.safe_load(text).get("MODEL_ID") or {}
    extra = chat.get("EXTRA_PARAMS")
    if chat.get("TYPE") != "ollama" or not isinstance(extra, dict) or native_key not in extra:
        return text
    value = extra.pop(native_key)
    if extra:
        text = _set_field(text, "MODEL_ID", "EXTRA_PARAMS", json.dumps(extra, ensure_ascii=False))
    else:
        text = _remove_field(text, "MODEL_ID", "EXTRA_PARAMS")
    if native_key == "num_ctx":
        if value is None:
            value = DEFAULT_CONVERSATION_TOKENS
        return _set_top_level_or_add(text, "MAX_CONVERSATION_TOKENS", str(value))
    if value is None:
        return _remove_field(text, "MODEL_ID", "MAX_TOKENS")
    return _set_field(text, "MODEL_ID", "MAX_TOKENS", str(value))


def _prompt_context_window(text: str, allow_back: bool) -> str:
    original = text
    text = _use_named_ollama_limit(text, "num_ctx")
    current = str(conversation_window(yaml.safe_load(text)))
    value = _ask_number(
        "Max context window (MAX_CONVERSATION_TOKENS)",
        default=current,
        kind="positive_int",
        allow_back=allow_back,
    )
    if value == current and _get_top_level(text, "MAX_CONVERSATION_TOKENS") in (None, current):
        return original
    text = _set_top_level_or_add(text, "MAX_CONVERSATION_TOKENS", value or current)
    return _sync_doc_max_tokens(text)


def _reset_chat_limits(text: str) -> str:
    text = _use_named_ollama_limit(text, "num_ctx")
    text = _use_named_ollama_limit(text, "num_predict")
    text = _remove_field(text, "MODEL_ID", "MAX_TOKENS")
    text = _set_top_level_or_add(
        text, "MAX_CONVERSATION_TOKENS", str(DEFAULT_CONVERSATION_TOKENS)
    )
    return _sync_doc_max_tokens(text)


def _chat_limit_steps(provider: str) -> list:
    """Offer the chat reply limit and conversation window as adjacent wizard steps."""
    steps = []
    if "MAX_TOKENS" in (tunable_params("MODEL_ID", provider) or ()):
        steps.append(lambda text, back: _prompt_reply_limit(text, "MODEL_ID", back))
    steps.append(_prompt_context_window)
    return steps


def _area_summary(text: str, area: str) -> Optional[str]:
    """One-line summary of an area override — block form or the bare-name
    shorthand — or None when the area has none (it uses the chat model)."""
    chat_type = (_get_field(text, "MODEL_ID", "TYPE") or "").lower()
    inline = _get_field(text, AREA_SECTION, area)
    if inline:
        return f"{_PROVIDER_LABELS.get(chat_type, chat_type or '?')} / {inline}"
    return _section_summary(text, area, fallback_type=chat_type)


def _current_setup_text(text: str) -> str:
    """The "Current setup" overview (the three models + every per-area override)
    as a string, so it can print to scrollback (non-TTY) or render inside the
    selection dialog. Areas are always listed — "same as chat" is the answer to
    "which model does the router use", not an omission."""
    rows = [
        ("Chat (LLM)", _section_summary(text, "MODEL_ID") or "(not set)"),
        ("Vision", _section_summary(text, "VISION_MODEL_ID") or "(not configured)"),
        ("Embeddings", _section_summary(text, "EMBED_MODEL_ID") or "(not configured)"),
    ]
    for area in AREAS:
        summary = _area_summary(text, area) or "same as chat"
        gate = _area_gate(text, area)
        if gate:
            summary += f"  ({gate[1].lower()} is off)"
        rows.append((area.capitalize(), summary))
    width = max(len(name) for name, _ in rows) + 1
    body = "\n".join(f"  {name + ':':<{width}} {value}" for name, value in rows)
    return f"Current setup:\n{body}"


def _print_current_setup(text: str) -> None:
    """Print the current models + per-area overrides (indented for scrollback)."""
    for line in _current_setup_text(text).splitlines():
        print(f"  {line}")


def _vision_model_identity(settings: dict) -> tuple:
    """Compare effective model endpoints when preserving a vision-specific override."""
    kind = str(settings.get("TYPE") or "ollama").lower()
    url = str(settings.get("API_BASE") or settings.get("ENDPOINT_URL") or "").rstrip("/")
    if not url and kind in ("ollama", "mlx"):
        host = settings.get("HOST") or ("localhost" if kind == "ollama" else "127.0.0.1")
        port = settings.get("PORT") or (11434 if kind == "ollama" else 8000)
        url = f"http://{host}:{port}" + ("/v1" if kind == "mlx" else "")
    region = settings.get("REGION", "us-east-1") if kind in ("bedrock", "mantle", "sagemaker") else None
    protocol = settings.get("API_PROTOCOL", "chat_completions") if kind == "mantle" else None
    return kind, settings.get("NAME"), url, region, protocol


def _copy_chat_to_vision(text: str) -> str:
    """Point VISION_MODEL_ID at the SAME model as the chat LLM (a /models shortcut).

    Copies the chat section's provider (TYPE), NAME, and supported non-reasoning
    settings for that provider (region, Mantle protocol,
    max_tokens, host/port, keys, …) — provider-agnostic, so it works for any
    chat provider that's also vision-capable. Vision keys not supported by the
    new provider are pruned, and stale vision inference params are cleared first.
    """
    chat_type = (_get_field(text, "MODEL_ID", "TYPE") or "ollama").lower()
    document = yaml.safe_load(text)
    chat_settings = document["MODEL_ID"]
    previous = document.get("VISION_MODEL_ID") or {}
    # Old configs do not record whether an explicit effort was typed or copied.
    # Retain vision's own overrides when reselecting the same model and endpoint.
    vision = previous if _vision_model_identity(previous) == _vision_model_identity(chat_settings) else {}

    # Reset the vision section to the chat provider, then copy the fields the
    # vision section accepts for that provider (plus NAME/TYPE always).
    for key in connection_keys("VISION_MODEL_ID") | {"EXTRA_PARAMS"}:
        text = _remove_field(text, "VISION_MODEL_ID", key)
    text = _set_field(text, "VISION_MODEL_ID", "TYPE", chat_type)
    text = _prune_unsupported_params(text, "VISION_MODEL_ID", chat_type)
    text = _clear_inference_params(text, "VISION_MODEL_ID")

    allowed = supported_keys("VISION_MODEL_ID", chat_type) or set()
    # NAME + the connection/param keys vision honors; TYPE already set above.
    for key in {"NAME"} | allowed:
        if key == "EXTRA_PARAMS":
            extras = independent_extras(extra_params(chat_settings), extra_params(vision))
            val = json.dumps(extras, ensure_ascii=False) if extras else None
        elif key in REASONING_KEYS:
            val = json.dumps(vision[key]) if vision.get(key) is not None else None
        elif isinstance(chat_settings.get(key), (list, dict)):
            val = json.dumps(chat_settings[key], ensure_ascii=False)
        else:
            val = _get_field(text, "MODEL_ID", key)
        if val is not None:
            text = _set_field(text, "VISION_MODEL_ID", key, val)
    return text


def _prompt_model_section(
    text: str, section: str, is_llm: bool, *, show_credential_note: bool = True
) -> str:
    """Prompt for one model section (provider type included, so it can switch
    providers) and patch ``text``; context window only for the chat LLM.

    The provider type is the anchor (chosen first, no Back into it — switching it
    invalidates the provider-dependent steps that follow); every step after it
    supports Back (Ctrl+B)."""
    # Vision shortcut: offer to reuse the chat model wholesale (same provider,
    # name, connection + max_tokens) instead of re-entering everything — the
    # common case when the chat model is already multimodal (Claude, GPT, …).
    if section == "VISION_MODEL_ID":
        chat_type = (_get_field(text, "MODEL_ID", "TYPE") or "").lower()
        chat_name = _get_field(text, "MODEL_ID", "NAME") or ""
        if chat_name and _ask_bool(
            f"Use the same model as Chat?  ({chat_type} / {chat_name})",
            default=chat_type != "nebius",
        ):
            return _copy_chat_to_vision(text)

    # Same offer for an internal-call area — but "same as chat" REMOVES the
    # override instead of copying the chat block, because absence is what makes
    # the area follow the chat model (see _clear_area_override). Defaults to Yes
    # only when the area has no model of its own yet.
    if section in AREAS:
        chat_type = (_get_field(text, "MODEL_ID", "TYPE") or "").lower()
        chat_name = _get_field(text, "MODEL_ID", "NAME") or ""
        if chat_name and _ask_bool(
            f"{section.capitalize()} — use the same model as Chat?"
            f"  ({chat_type} / {chat_name})",
            default=not _area_configured(text, section),
        ):
            return _clear_area_override(text, section)
        text = _ensure_area_section(text, section)

    # Embeddings can be (re)configured even with RAG off, when its block may not
    # exist yet — scaffold it so the prompts below have somewhere to write.
    if section == "EMBED_MODEL_ID":
        text = _ensure_embed_section(text)

    cur_type = _effective_type(text, section)
    new_type = _prompt_provider_type(section, cur_type)
    text = _set_field(text, section, "TYPE", new_type)

    # On a provider switch, strip keys the new provider doesn't consume. Clear
    # model-specific inference params on any change (a value tuned for one model
    # may be rejected by another); MAX_TOKENS is prompted below. Done before the
    # prompts so the connection steps re-add exactly the right keys.
    if new_type != cur_type:
        for key in connection_keys(_registry_section(section)) | {"EXTRA_PARAMS"}:
            text = _remove_field(text, section, key)
        text = _prune_unsupported_params(text, section, new_type)
    text = _clear_inference_params(text, section, keep={"MAX_TOKENS"})

    def _name_step(t, b):
        name = _ask("Model name", _get_field(t, section, "NAME"), allow_back=b)
        if name == "/browse":
            return _browse_model(t, section, manual_setup=is_llm)
        return _set_field(t, section, "NAME", name) if name else t

    steps = [_name_step, *_connection_steps(section, new_type)]
    if is_llm:
        text = _reset_chat_limits(text)
        steps.extend(_chat_limit_steps(new_type))
    elif section in ("MODEL_ID", "VISION_MODEL_ID") or section in AREAS:
        steps.append(lambda t, b: _prompt_max_tokens(t, section, allow_back=b))
    if new_type == "ollama":
        steps.append(lambda t, b: _prompt_num_batch(t, section, allow_back=b))
    text = _run_steps(text, steps)
    if section in AREAS and not _get_field(text, section, "NAME"):
        # Nothing named — drop the block rather than leave one that says nothing
        # (the reader would ignore it anyway, but it would still read as an
        # override the area doesn't have).
        print(f"  No model name given — {section.capitalize()} keeps the chat model.")
        return _clear_area_override(text, section)
    if show_credential_note:
        _print_credential_note(new_type)
    return text


# --- /params: tune a model's inference parameters ---------------------------
# (kind, hint) per tunable key — kind drives validation, hint is the prompt.
# Which keys are offered comes from the registry's tunable set; this only says
# how to prompt/validate each. kind: float | int | positive_int | bool | list | enum:a,b,c
_PARAM_META = {
    "TEMPERATURE": ("float", "sampling temperature, e.g. 0.7"),
    "TOP_P": ("float", "nucleus sampling, 0-1"),
    "TOP_K": ("int", "top-k sampling, e.g. 40"),
    "MIN_P": ("float", "min-p sampling, e.g. 0.05 (0 disables)"),
    "MAX_TOKENS": ("int", "max tokens generated per reply"),
    "NUM_BATCH": (
        "positive_int",
        f"Ollama prompt-processing batch size; default {DEFAULT_OLLAMA_NUM_BATCH}; "
        "smaller values can reduce memory use",
    ),
    "MAX_INPUT_TOKENS": ("int", "embedding input token limit"),
    "MAX_INPUT_CHARS": ("int", "embedding input character limit"),
    "PRESENCE_PENALTY": ("float", "e.g. 0.0-2.0"),
    "FREQUENCY_PENALTY": ("float", "e.g. 0.0-2.0"),
    "REPETITION_PENALTY": ("float", "e.g. 1.0-1.3"),
    "STOP": ("list", "comma-separated stop sequences"),
    "STREAM": ("bool", "stream tokens as they generate"),
    "REASONING": ("bool", "enable extended thinking"),
    "REASONING_EFFORT": (
        "enum:none,minimal,low,medium,high,xhigh,max",
        "reasoning effort (provider-dependent; e.g. low|medium|high)",
    ),
    "THINKING_TOKENS": ("int", "budget for thinking tokens"),
    "PROMPT_CACHE": ("bool", "cache the stable prompt prefix (on where supported)"),
    "PROMPT_CACHE_TTL": (
        "enum:5m,1h",
        "how long a cached prefix lives (1h costs more to write)",
    ),
    "KEEP_ALIVE": (
        "duration",
        "how long the server keeps the model loaded, e.g. 30m | 0 (unload now) | -1 (pin)",
    ),
    "DIMENSION": (
        "int",
        "embedding vector size (match your embedder; for the fallback)",
    ),
}

# Order params are prompted in (registry membership decides which appear).
_PARAM_ORDER = [
    "TEMPERATURE",
    "TOP_P",
    "TOP_K",
    "MIN_P",
    "MAX_TOKENS",
    "NUM_BATCH",
    "MAX_INPUT_TOKENS",
    "MAX_INPUT_CHARS",
    "PRESENCE_PENALTY",
    "FREQUENCY_PENALTY",
    "REPETITION_PENALTY",
    "STOP",
    "REASONING",
    "REASONING_EFFORT",
    "THINKING_TOKENS",
    "STREAM",
    "PROMPT_CACHE",
    "PROMPT_CACHE_TTL",
    "KEEP_ALIVE",
    "DIMENSION",
]

# /params-tunable sections: key -> (config section, label). Provider membership
# decides which generation and runtime controls each section exposes.
_PARAM_SECTIONS = {
    "1": ("MODEL_ID", "Chat model (LLM)"),
    "2": ("VISION_MODEL_ID", "Vision model"),
    "3": ("EMBED_MODEL_ID", "Embeddings model"),
    # An area is offered only once it HAS a model of its own; until then its
    # params ARE the chat model's, tuned on row 1.
    "4": ("ROUTER", "Router model"),
    "5": ("ORCHESTRATOR", "Orchestrator model"),
    "6": ("SUMMARY", "Summary model"),
    "8": ("REVIEWER", "Reviewer model"),
}


def _validate_param(key: str, kind: str, raw: str) -> Optional[str]:
    """Return the YAML scalar to write for a param answer, or None if invalid
    for the kind (caller re-asks)."""
    raw = raw.strip()
    if kind == "float":
        try:
            float(raw)
            return raw
        except ValueError:
            return None
    if kind in ("int", "positive_int", "ollama_output"):
        try:
            value = int(raw)
            if kind == "positive_int":
                return str(value) if value > 0 else None
            if kind == "ollama_output":
                return str(value) if value > 0 or value in (-1, -2) else None
            return raw
        except ValueError:
            return None
    if kind == "bool":
        low = raw.lower()
        if low in ("true", "yes", "y", "on", "1"):
            return "true"
        if low in ("false", "no", "n", "off", "0"):
            return "false"
        return None
    if kind == "list":
        items = [p.strip() for p in raw.split(",") if p.strip()]
        if not items:
            return None
        return "[" + ", ".join('"' + it.replace('"', '\\"') + '"' for it in items) + "]"
    if kind == "duration":
        # KEEP_ALIVE: bare seconds (negative = keep loaded indefinitely) or one or
        # more unit-suffixed parts (30m, 1h30m, 500ms) — the forms the MLX server
        # parses, so a typo is caught here instead of failing the first request.
        low = raw.lower()
        if re.fullmatch(r"-?\d+(?:\.\d+)?", low) or re.fullmatch(
            r"(?:\d+(?:\.\d+)?(?:ms|s|m|h|d))+", low
        ):
            return low
        return None
    if kind.startswith("enum:"):
        allowed = kind.split(":", 1)[1].split(",")
        return raw if raw in allowed else None
    return raw


def _prompt_num_batch(text: str, section: str, allow_back: bool = False) -> str:
    """Use the same optional Ollama setting in /config, /models and /params."""
    return _prompt_one_param(
        text, section, "NUM_BATCH", *_PARAM_META["NUM_BATCH"], allow_back=allow_back
    )


def _prompt_reply_limit(text: str, section: str, allow_back: bool) -> str:
    if section == "MODEL_ID":
        text = _use_named_ollama_limit(text, "num_predict")
    hint = "maximum output per reply"
    kind = (
        "ollama_output"
        if _effective_type(text, section) == "ollama"
        else "positive_int"
    )
    return _prompt_one_param(text, section, "MAX_TOKENS", kind, hint, allow_back)


def _prompt_one_param(
    text: str, section: str, key: str, kind: str, hint: str, allow_back: bool = False
) -> str:
    """Prompt for one inference param (prefilled with the current value) and
    patch ``text``: unchanged/empty keeps it, ``none`` clears it, a valid value
    sets it (re-asks on invalid), Esc cancels, Ctrl+B steps back."""
    current = _get_field(text, section, key)
    clear_hint = "'none' to clear"
    if key == "MAX_TOKENS":
        if current is None or current.lower() in ("null", "~"):
            current = "none"
        clear_hint = "'none' to inherit" if section in AREAS else "'none' for provider default"
    if key == "NUM_BATCH" and (current is None or current.lower() in ("null", "~")):
        current = str(DEFAULT_OLLAMA_NUM_BATCH)
    base_hint = hint
    if kind.startswith("enum:"):
        base_hint = f"{hint} ({kind.split(':', 1)[1].replace(',', ' | ')})"
    elif kind == "bool":
        base_hint = f"{hint} (true/false)"

    prompt_hint = base_hint
    while True:
        answer = _ask(
            f"{key} [{prompt_hint}] ({clear_hint})",
            default=current,
            allow_back=allow_back,
        )
        if answer is None:
            return text
        answer = answer.strip()
        if answer == "" or answer == (current or ""):
            return text  # unchanged → keep
        if answer.lower() == "none":
            return _remove_field(text, section, key)
        value = _validate_param(key, kind, answer)
        if value is None:
            # Surface the error in the next prompt (a dialog hides any print()).
            kind_label = {
                "positive_int": "positive integer",
                "ollama_output": "token limit (positive integer, -1 or -2)",
            }.get(kind, kind.split(":", 1)[0])
            err = f"'{answer}' is not a valid {kind_label} value"
            if _is_tty():
                prompt_hint = f"{base_hint} — {err}, try again"
            else:
                print(f"    {err}; try again.")
            continue
        return _set_field(text, section, key, value)


def _prompt_inference_params(text: str, section: str) -> str:
    """Edit provider-supported parameters, starting with both limits for Chat."""
    if section in AREAS:
        # A bare-name area override has no block to write params into.
        text = _ensure_area_section(text, section)
    provider = _effective_type(text, section)
    tunable = tunable_params(_registry_section(section), provider)
    if not tunable:
        print(f"  Provider '{provider}' exposes no tunable inference parameters here.")
        return text

    def _step(key, kind, hint):
        return lambda t, back: _prompt_one_param(t, section, key, kind, hint, back)

    steps = _chat_limit_steps(provider) if section == "MODEL_ID" else []
    for key in _PARAM_ORDER:
        if key not in tunable:
            continue
        if provider == "ollama" and key == "REASONING_EFFORT":
            steps.append(lambda t, back: _prompt_ollama_effort(t, section, back))
            continue
        if key == "MAX_TOKENS":
            if section != "MODEL_ID":
                steps.append(lambda t, back: _prompt_reply_limit(t, section, back))
            continue
        kind, hint = _PARAM_META.get(key, ("str", key))
        steps.append(_step(key, kind, hint))
    return _run_steps(text, steps)


def _prompt_ollama_effort(text: str, section: str, allow_back: bool) -> str:
    """Offer the selected model's native think values, preserving their JSON types."""
    import httpx

    from mnemoai.client.provider_status import (
        CatalogModel,
        describe_model,
        effective_settings,
    )

    doc = yaml.safe_load(text)
    settings = effective_settings(doc, section)
    model = CatalogModel(str(settings.get("NAME") or ""))
    try:
        model = describe_model(settings, model)
    except (httpx.HTTPError, ValueError):
        pass  # Older or offline servers may not advertise levels.

    key = "REASONING_EFFORT"
    raw = _get_field(text, section, key)
    current = yaml.safe_load(raw) if raw else None
    values = model.thinking_values
    unsupported = (
        model.capabilities is not None and "thinking" not in model.capabilities
    )
    if not values and unsupported and current is None:
        return text
    if not values and not unsupported:
        values = ("low", "medium", "high", "xhigh", True, False)

    default_label = "Use model default"
    inherited = (doc.get("MODEL_ID") or {}).get(key) if section in AREAS else None
    if section == "VISION_MODEL_ID":
        automatic = lowest_effort(model.thinking_values) if not unsupported else None
        value = "off" if automatic is False else automatic or "provider default"
        default_label = f"Automatic for vision ({value})"
    elif inherited is not None:
        default_label = f"Inherit chat setting ({inherited})"
    elif model.thinking_default is not None:
        default_label += f" ({model.thinking_default})"
    # Keep menu actions distinct from native strings such as "none" or "default".
    options = {str(i): value for i, value in enumerate(values, start=1)}
    labels = {
        "0": default_label,
        **{k: str(v).lower() if isinstance(v, bool) else v for k, v in options.items()},
    }
    selected = next((k for k, value in options.items() if value == current), "0")
    if current is not None and selected == "0":
        selected = "keep"
        labels[selected] = f"Keep configured value ({current})"
    info = (
        ""
        if model.thinking_values or unsupported
        else "Ollama did not report supported levels. Availability depends on the model."
    )
    prompt = f"{key} · {model.name}"
    if not _is_tty():
        print(f"  {prompt}: " + " · ".join(f"{k}) {v}" for k, v in labels.items()))
        if info:
            print(f"  {info}")
    choice = _ask_choice(
        prompt, set(labels), selected, labels=labels, info=info, allow_back=allow_back
    )
    if choice == selected:
        return text
    if choice == "0":
        return _remove_field(text, section, key)
    return _set_field(
        text, section, key, json.dumps(options[choice], ensure_ascii=False)
    )


class ParamsOverride(NamedTuple):
    """The changed section identifies which process owns the cached model."""

    path: Path
    section: str


def _chat_window_settings(text: str) -> tuple:
    """Both the conversation budget and Ollama's native window affect the running chat."""
    document = yaml.safe_load(text)
    chat = document.get("MODEL_ID") or {}
    native = extra_params(chat).get("num_ctx") if chat.get("TYPE") == "ollama" else None
    return conversation_window(document), native


def run_params_override() -> Optional[ParamsOverride]:
    """Tune a configured model's inference parameters (``/params``); edits only
    those keys (use /models for provider/name/connection). Returns change metadata, or
    None if cancelled or unchanged."""
    dest = _config_to_edit()
    if not dest.is_file():
        print_error("No config.yaml found. Run /config to create one first.")
        return None

    text = dest.read_text()

    available = {
        "1": _get_field(text, "MODEL_ID", "NAME") is not None,
        "2": _get_field(text, "VISION_MODEL_ID", "NAME") is not None,
        "3": _get_field(text, "EMBED_MODEL_ID", "NAME") is not None,
    }
    for key, (section, _) in _PARAM_SECTIONS.items():
        if section in AREAS:
            available[key] = _area_configured(text, section)

    labels = {k: label for k, (_, label) in _PARAM_SECTIONS.items() if available.get(k)}
    if available["1"]:
        chat_limits = {"1": labels.pop("1")}
        provider = _effective_type(text, "MODEL_ID")
        if "MAX_TOKENS" in (tunable_params("MODEL_ID", provider) or ()):
            output = _get_field(text, "MODEL_ID", "MAX_TOKENS") or "provider default"
            chat_limits["o"] = f"Maximum output per reply (Chat) · {output}"
        window = str(conversation_window(yaml.safe_load(text)))
        chat_limits["c"] = f"Conversation window (Chat) · {window}"
        labels = {**chat_limits, **labels}
    # On a TTY the picker dialog carries the title + overview (info=), so only
    # the non-TTY fallback prints them here.
    if not _is_tty():
        print()
        print("=" * 64)
        print("  Tune inference parameters")
        print("=" * 64)
        _print_current_setup(text)
        print("\n  Choose a model or edit a chat limit directly.\n")
        for k, lbl in labels.items():
            print(f"    {k}) {lbl}")
        print(_CANCEL_HINT)
    try:
        valid = set(labels)
        choice = _ask_choice(
            "Which model's parameters to tune?",
            valid,
            "1",
            labels=labels,
            info=_current_setup_text(text),
        )
        if choice == "o":
            section, label = "MODEL_ID", "Chat reply limit"
            new_text = _prompt_reply_limit(text, section, False)
        elif choice == "c":
            section, label = "MAX_CONVERSATION_TOKENS", "Conversation window"
            new_text = _prompt_context_window(text, False)
        else:
            section, label = _PARAM_SECTIONS[choice]
            new_text = _prompt_inference_params(text, section)
    except (KeyboardInterrupt, _Cancelled):
        print("\n  Cancelled. Config left untouched.")
        return None

    if new_text == text:
        print("  No changes made.")
        return None

    if section == "MODEL_ID" and _chat_window_settings(text) != _chat_window_settings(new_text):
        section = "MAX_CONVERSATION_TOKENS"
    if not _save_config_update(dest, text, new_text):
        return None
    print(f"\n  Updated {label} parameters in:\n    {dest}")
    # No "reload to apply" note: the only caller (/params) reloads the params in
    # place and says so, so telling the user to reload contradicts what happens
    # next. It was left behind when /params stopped restarting the app.
    print("=" * 64 + "\n")
    return ParamsOverride(dest, section)


def _prompt_enable_embedding_features(text: str) -> str:
    """After the embeddings model is set, offer to turn on the features that
    consume it — RAG, then episodic memory — when they're currently off.

    An embeddings model on its own does nothing; RAG (document search) and
    episodic memory (similar-past-task recall) are what use it. A prompt is
    skipped only when the feature is EXPLICITLY on (an absent key is treated as
    off, so we still ask). ``_Cancelled`` (Esc) propagates to the caller, which
    leaves the whole change untouched."""

    def _explicitly_on(key: str) -> bool:
        val = _get_top_level(text, key)
        return val is not None and val.strip().lower() in ("true", "yes", "on", "1")

    if not _explicitly_on("ENABLE_RAG"):
        if _ask_bool(
            "Enable RAG (document indexing + search) with this embeddings model?",
            default=True,
        ):
            text = _set_top_level_or_add(text, "ENABLE_RAG", "true")
    if not _explicitly_on("ENABLE_EPISODIC_MEMORY"):
        if _ask_bool(
            "Enable episodic memory (recall of similar past tasks)?",
            default=True,
        ):
            text = _set_top_level_or_add(text, "ENABLE_EPISODIC_MEMORY", "true")
    return text


def _browse_model(text, section, *, manual_setup=False):
    from mnemoai.client import provider_status as status

    document = yaml.safe_load(text)
    settings = status.effective_settings(document, section)
    notice = ""
    try:
        records = status.catalog(settings)
    except Exception as exc:
        notice = (
            f"Catalog unavailable ({type(exc).__name__}). You can enter the model ID."
        )
        records = []
    try:
        favorites = status.model_preferences(settings)
    except (ValueError, OSError):
        favorites = []
    records.sort(key=lambda model: model.name not in favorites)
    while True:
        choices = {"0": "Enter a model ID manually"}
        options = [model for model in records if model.supports(section)]
        choices.update(
            {
                str(i): (tone("★ ", "warning") if model.name in favorites else "")
                + model.label()
                for i, model in enumerate(options, 1)
            }
        )
        if not _is_tty():
            for key, value in choices.items():
                print(f"  {key}) {value}")
        picked = _ask_choice(
            "Choose a model",
            set(choices),
            labels=choices,
            info=f"{tone(section, 'heading')} · {status.endpoint_label(settings)}\n{tone(notice, 'warning') if notice else ''}".rstrip(),
        )
        if picked == "0":
            name = _ask_required("Model ID", settings.get("NAME"))
            model = status.CatalogModel(name)
        else:
            model = options[int(picked) - 1]
            try:
                detailed = status.describe_model(settings, model)
                records[records.index(model)] = detailed
                model = detailed
            except Exception as exc:
                print_notice(f"Model details unavailable ({type(exc).__name__}).")
            if not model.supports(section):
                notice = f"{model.name} does not advertise support for {section}."
                print_notice(notice)
                continue
        if not model.name.isprintable():
            raise ValueError("Invalid model ID")
        info = f"{status.endpoint_label(settings)} · {model.label()}"
        reset_limits = section == "MODEL_ID" and (manual_setup or picked == "0")
        if section == "MODEL_ID":
            window = (
                DEFAULT_CONVERSATION_TOKENS
                if reset_limits
                else conversation_window(document)
            )
            action_label = "Reset" if reset_limits else "Keep"
            info += f"\n{action_label} conversation window (MAX_CONVERSATION_TOKENS)  {window}"
        if section != "EMBED_MODEL_ID":
            output = None if reset_limits else settings.get("MAX_TOKENS")
            limit = output if output is not None else "provider default"
            action_label = "Reset" if reset_limits else "Keep"
            info += f"\n{action_label} per-reply limit (MAX_TOKENS)  {limit}"
        if settings.get("NAME") != model.name:
            info += "\nChanging models clears model-specific tuning."
        print(info)
        actions = {
            "1": "Apply selection",
            "2": "Toggle favorite",
            "3": "Back to models",
        }
        if section == "MODEL_ID" and not reset_limits:
            actions["4"] = "Edit chat limits and apply"
        if not _is_tty():
            for key, label in actions.items():
                print(f"  {key}) {label}")
        action = _ask_choice(
            "Apply model selection?",
            set(actions),
            "1",
            labels=actions,
            info=info,
        )
        if action == "2":
            favorites = status.model_preferences(settings, favorite=model.name)
            records.sort(
                key=lambda item: (item.name not in favorites, item.name.casefold())
            )
            continue
        if action in ("1", "4"):
            if reset_limits and not manual_setup:
                text = _reset_chat_limits(text)
            if section in AREAS:
                text = _ensure_area_section(text, section)
            if section == "EMBED_MODEL_ID":
                text = _ensure_embed_section(text)
            if settings.get("NAME") != model.name:
                text = _clear_inference_params(text, section, keep={"MAX_TOKENS"})
            text = _set_field(text, section, "NAME", model.name)
            if not manual_setup and (reset_limits or action == "4"):
                text = _run_steps(text, _chat_limit_steps(_effective_type(text, section)))
            return text


def run_model_override(*, browse=False) -> Optional[ModelOverride]:
    """Override one model section in place (``/models``), preserving the rest;
    returns what was written, or None if cancelled or there's no config."""
    dest = _config_to_edit()
    if not dest.is_file():
        print_error("No config.yaml found. Run /config to create one first.")
        return None

    text = dest.read_text()

    # Everything is offered except vision, which is genuinely optional and has no
    # downstream toggle — it's shown only when configured. (Embeddings can be set
    # even with RAG off; its block may not exist yet, and we scaffold it. So can
    # an area whose feature is off: its row carries the reason and offers to turn
    # the feature on.)
    available = {k: True for k in _MODEL_SECTIONS}
    available["2"] = _get_field(text, "VISION_MODEL_ID", "NAME") is not None

    labels = {}
    for key, (section, label, _) in _MODEL_SECTIONS.items():
        if not available.get(key):
            continue
        gate = _area_gate(text, section)
        labels[key] = f"{label}  [{gate[1].lower()} is off]" if gate else label
    # On a TTY the picker dialog carries the title + overview (info=); print here
    # only for the non-TTY fallback.
    if not _is_tty():
        print()
        print("=" * 64)
        print("  Override a model")
        print("=" * 64)
        _print_current_setup(text)
        print("\n  Which model do you want to change? Only that section is edited;")
        print("  everything else in your config is left as-is.\n")
        for k, lbl in labels.items():
            print(f"    {k}) {lbl}")
        print(_CANCEL_HINT)
    try:
        valid = set(labels)
        choice = _ask_choice(
            "Which model to change?",
            valid,
            "1",
            labels=labels,
            info=_current_setup_text(text),
        )
        section, label, is_llm = _MODEL_SECTIONS[choice]
        # An area whose feature is off would never call its model, so offer to
        # turn the feature on rather than writing config that does nothing.
        # Threaded through `base` so `text` stays the original — flipping the
        # toggle alone still counts as a change worth saving.
        base = text
        enabled_feature = False
        gate = _area_gate(text, section)
        if gate:
            toggle, name = gate
            if not _ask_bool(
                f"{name} is off, so this model would never run. Enable it?",
                default=True,
            ):
                print(f"  Left unchanged — enable {toggle} (/features) first.")
                return None
            base = _set_top_level_or_add(base, toggle, "true")
            enabled_feature = True
        new_text = (
            _browse_model(base, section)
            if browse
            else _prompt_model_section(
                base, section, is_llm, show_credential_note=False
            )
        )
        # After configuring embeddings, offer to turn on the features that use
        # them if they're currently off (embeddings alone do nothing otherwise).
        if section == "EMBED_MODEL_ID":
            new_text = _prompt_enable_embedding_features(new_text)
    except (KeyboardInterrupt, _Cancelled):
        print_notice("Model change cancelled; configuration unchanged.")
        return None

    if new_text == text:
        print_notice("Model unchanged.")
        return None

    if not _save_config_update(dest, text, new_text):
        return None
    follows_chat = section in AREAS and not _area_configured(new_text, section)
    effective_section = "MODEL_ID" if follows_chat else section
    changed = ModelOverride(
        dest,
        section,
        enabled_feature,
        label=label.split(" — ")[0],
        model_name=_get_field(new_text, effective_section, "NAME") or "",
        model_type=_effective_type(new_text, effective_section),
        parameters_reset=(
            not follows_chat and _parameters_were_reset(text, new_text, section)
        ),
        follows_chat=follows_chat,
    )
    logger.info("Updated %s configuration in %s", changed.label, dest)
    # The command handler reports the outcome once it knows whether the runtime
    # applied the change in place or must restart.
    return changed


# --- /features: enable/disable app subsystems (the ENABLE_* toggles) ---------
# (config key, label) in display order. These are app capabilities, distinct from
# /models (which models) and /params (how a model generates).
_FEATURE_TOGGLES = [
    ("ENABLE_RAG", "RAG — index & search your documents"),
    ("ENABLE_EPISODIC_MEMORY", "Episodic memory — recall similar past tasks"),
    ("ENABLE_PLAYBOOK", "Local playbook learning — no extra model calls"),
    ("ENABLE_REVIEW", "Peer review — coding/document strategies and changes"),
    ("ENABLE_WEB_SEARCH", "Web search — Brave or Tavily API key"),
    ("ENABLE_WEB_CRAWL", "Web crawler — fetch & read pages"),
    ("ENABLE_ROUTING", "Query routing — per-query tool subsets"),
    ("ENABLE_ORCHESTRATION", "Orchestrator — decompose complex tasks"),
    ("ENABLE_MEMORY", "Curated memory (MEMORY.md)"),
    ("ENABLE_MEMORY_AUTO_EXTRACTION", "Memory auto-extraction (background)"),
    ("ENABLE_SKILLS", "Agent skills (SKILL.md packs)"),
]


def _is_placeholder_brave_key(val: Optional[str]) -> bool:
    """True if the Brave key is missing or still the template placeholder."""
    return not usable_key(val)


def _prompt_feature_dependencies(text: str, newly_on: set) -> str:
    """For each feature just turned ON that needs extra info, gather it inline.

    - Web search → choose Brave or Tavily and supply its key if not already set.
    - RAG / episodic memory → an embeddings model (``RAG.EMBED_MODEL_ID``) if none
      is configured; reuses the normal embeddings section flow.
    ``_Cancelled`` (Esc) propagates so the whole change is left untouched.
    """
    if "ENABLE_WEB_SEARCH" in newly_on:
        settings = yaml.safe_load(text) or {}
        try:
            ready = api_key_for(provider_for(settings), settings)
        except ValueError:
            ready = False
        if not ready:
            text = _prompt_search_settings(text)

    needs_embed = {"ENABLE_RAG", "ENABLE_EPISODIC_MEMORY"} & newly_on
    if needs_embed and not _get_field(text, "EMBED_MODEL_ID", "NAME"):
        print(
            "  "
            + " and ".join(sorted(needs_embed))
            + " need an embeddings model — let's set one."
        )
        text = _prompt_model_section(text, "EMBED_MODEL_ID", is_llm=False)
    if "ENABLE_REVIEW" in newly_on:
        text = _prompt_model_section(text, "REVIEWER", is_llm=False)
        text = _prompt_review_settings(text)
    return text


class FeatureOverride(NamedTuple):
    path: Path
    changed_features: frozenset


def run_features_override() -> Optional[FeatureOverride]:
    """Enable/disable app features (``/features``): a checklist of the ENABLE_*
    toggles, writing just those keys back. Prompts for any info a newly-enabled
    feature needs (search-provider key, embeddings model). Returns the written path and
    changed toggle names, or None if cancelled or unchanged."""
    dest = _config_to_edit()
    if not dest.is_file():
        print_error("No config.yaml found. Run /config to create one first.")
        return None

    text = dest.read_text()

    # Local learning is on by default; other toggles keep their existing defaults.
    def _on(key: str) -> bool:
        val = _get_top_level(text, key)
        if val is None and key == "ENABLE_PLAYBOOK":
            return True
        return val is not None and val.strip().lower() in ("true", "yes", "on", "1")

    options = [(key, label) for key, label in _FEATURE_TOGGLES]
    checked = [key for key, _ in _FEATURE_TOGGLES if _on(key)]

    if not _is_tty():
        # Non-TTY: no interactive checklist — report and bail (scripts edit YAML).
        print("  /features needs an interactive terminal; edit config.yaml directly.")
        return None

    try:
        result = _dialog_checkbox(
            "Features — enable/disable",
            options,
            checked,
            info="  Space toggles a feature; Enter saves.",
        )
        if result is _DIALOG_CANCEL:
            print("\n  Cancelled. Config left untouched.")
            return None
        selected = set(result)

        new_text = text
        for key, _ in _FEATURE_TOGGLES:
            want = key in selected
            if want != (key in set(checked)):
                new_text = _set_top_level_or_add(
                    new_text, key, "true" if want else "false"
                )

        # Gather info for features that were just turned ON.
        newly_on = selected - set(checked)
        new_text = _prompt_feature_dependencies(new_text, newly_on)
    except (KeyboardInterrupt, _Cancelled):
        print("\n  Cancelled. Config left untouched.")
        return None

    if new_text == text:
        print("  No changes made.")
        return None

    if not _save_config_update(dest, text, new_text):
        return None
    print(f"\n  Updated features in:\n    {dest}")
    print("=" * 64 + "\n")
    return FeatureOverride(dest, frozenset(selected.symmetric_difference(checked)))
