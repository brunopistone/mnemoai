import json
import sys
import time
from types import SimpleNamespace

import pytest

from mnemoai.client.mcp import mcp_browser, mcp_config
from mnemoai.client.mcp.mcp_tool_wrapper import MultiMCPClient
from mnemoai.client.ui import tui


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "home"))
    script = tmp_path / "catalog.py"
    script.write_text("""
from mcp.server.fastmcp import Context, FastMCP
app = FastMCP("example")
@app.resource("notes://guide/main")
def guide() -> str:
    return "Guide text @local_private.txt"
@app.resource("notes://guide/{part}")
def chapter(part: str) -> str:
    return f"Chapter {part}"
@app.prompt()
def checklist(topic: str) -> str:
    return f"Check {topic} carefully"
@app.tool()
def old() -> str:
    return "old"

@app.tool()
async def replace(ctx: Context) -> str:
    app.remove_tool("old")
    def replacement() -> str:
        return "new"
    app.add_tool(replacement, name="new")
    await ctx.session.send_tool_list_changed()
    return "advertised"

app.run()
""")
    entry = mcp_config.add_server(
        "docs", {"command": sys.executable, "args": [str(script)]}
    )
    multi = MultiMCPClient(external_servers=[entry])
    try:
        multi.start_background()
        yield SimpleNamespace(mcp_client=multi)
    finally:
        multi.shutdown()


def test_live_data_and_prompt_are_previewed_before_submission(live, monkeypatch):
    answers = iter([False, True, True, True])
    monkeypatch.setattr(tui, "confirm_inline", lambda _: next(answers))
    assert mcp_browser.browse(live, "/mcp resources docs notes://guide/main") is None
    guide = mcp_browser.browse(live, "/mcp resources docs notes://guide/main")
    assert (
        guide
        == "MCP resource docs · notes://guide/main\n\nGuide text @local_private.txt"
    )
    result = mcp_browser.browse(
        live, '/mcp prompt docs checklist {"topic":"packaging"}'
    )
    assert result == "MCP prompt docs:checklist\n\nCheck packaging carefully"
    monkeypatch.setattr(mcp_browser, "_ask", lambda _: "three")
    chapter = mcp_browser.browse(live, "/mcp resource docs notes://guide/{part}")
    assert "Chapter three" in (chapter or "")
    with pytest.raises(ValueError, match="no longer listed"):
        mcp_browser.browse(live, "/mcp prompt docs removed")


def test_live_tool_list_changed_retires_old_binding(live):
    wrapper = live.mcp_client.connector("docs")
    old = next(t for t in wrapper._tools if t.name == "old")
    assert wrapper.call_tool_sync("replace", {}) == "advertised"
    limit = time.monotonic() + 5
    while "new" not in [t.name for t in wrapper._tools] and time.monotonic() < limit:
        time.sleep(0.02)
    assert "old" not in [t.name for t in wrapper._tools]
    with pytest.raises(Exception, match="schema.*changed"):
        old.invoke({})
    assert wrapper.call_tool_sync("new", {}) == "new"


def test_add_preserves_config_and_inspect_hides_credentials(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    path = mcp_config.effective_path()
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(
            {"other": "untouched", "mcpServers": {"old": {"command": "unchanged"}}}
        )
    )
    client = SimpleNamespace(mcp_client=None)
    mcp_browser.browse(
        client,
        '/mcp add disabled {"url":"https://example.test/mcp","disabled":true,"bearer_env":"PRIVATE_TOKEN"}',
    )
    mcp_browser.browse(client, "/mcp inspect disabled")
    assert "PRIVATE_TOKEN" not in capsys.readouterr().out
    doc = json.loads(path.read_text())
    assert doc["other"] == "untouched" and doc["mcpServers"]["old"] == {
        "command": "unchanged"
    }
    with pytest.raises(ValueError, match="already exists"):
        mcp_browser.browse(client, '/mcp add old {"command":"different"}')


def test_media_limits_and_confirmation_release_temporary_images(tmp_path, monkeypatch):
    import base64
    from contextlib import ExitStack
    from pathlib import Path

    from mnemoai.utils.config import config

    part = SimpleNamespace(
        mimeType="image/png", data=base64.b64encode(b"fixture image").decode()
    )
    monkeypatch.setitem(config._config_data, "VISION_MODEL_ID", {})
    with ExitStack() as files:
        assert mcp_browser._preview("server · uri", [part], files) is None
    monkeypatch.setitem(config._config_data, "VISION_MODEL_ID", {"NAME": "vision"})
    monkeypatch.setattr(tui, "confirm_inline", lambda _: False)
    with ExitStack() as files:
        assert mcp_browser._preview("server · uri", [part], files) is None
    monkeypatch.setattr(tui, "confirm_inline", lambda _: True)
    with ExitStack() as files:
        body = mcp_browser._preview("server · uri", [part], files)
        assert body and part.data not in body
        path = Path(body.rsplit(" on ", 1)[1].removesuffix("."))
        assert path.read_bytes() == b"fixture image"
    assert not path.exists()


def test_paginated_prompts_reject_repeat_and_selection_change(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    old = SimpleNamespace(name="one", description="", arguments=[])
    new = SimpleNamespace(name="two", description="", arguments=[])
    page = lambda entries, cursor=None: SimpleNamespace(
        prompts=entries, nextCursor=cursor
    )
    cycle = AsyncMock(return_value=page([], "cycle"))
    with pytest.raises(ValueError, match="cursor"):
        asyncio.run(mcp_browser._pages(cycle, "prompts"))
    session = SimpleNamespace(
        list_prompts=AsyncMock(
            side_effect=[page([old], "next"), page([new]), page([new])]
        ),
        get_prompt=AsyncMock(),
    )
    wrapper = SimpleNamespace(
        _session=session,
        _run_coroutine=asyncio.run,
        permission_rules=(),
        default_permission="allow",
    )
    client = SimpleNamespace(
        mcp_client=SimpleNamespace(connector=lambda *a, **kw: wrapper)
    )
    with pytest.raises(ValueError, match="changed"):
        mcp_browser.browse(client, "/mcp prompt example one")
    session.get_prompt.assert_not_awaited()


def test_required_permission_before_prompt_fetch(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    item = SimpleNamespace(name="report", description="", arguments=[])
    session = SimpleNamespace(
        list_prompts=AsyncMock(
            return_value=SimpleNamespace(prompts=[item], nextCursor=None)
        ),
        get_prompt=AsyncMock(),
    )
    wrapper = SimpleNamespace(
        _session=session,
        _run_coroutine=asyncio.run,
        default_permission="ask",
        server_name="one",
        permission_rules=(),
    )
    client = SimpleNamespace(
        mcp_client=SimpleNamespace(connector=lambda *a, **kw: wrapper)
    )
    monkeypatch.setattr(tui, "confirm_inline", lambda _: False)
    assert mcp_browser.browse(client, "/mcp prompt one report") is None
    session.get_prompt.assert_not_awaited()


def test_retry_reconnects_only_selected_server(live, tmp_path):
    first = live.mcp_client.connector("docs")
    other = mcp_config.add_server(
        "other-docs",
        {"command": sys.executable, "args": [str(tmp_path / "catalog.py")]},
    )
    live.mcp_client.add_member(other)
    neighbor = live.mcp_client.connector("other-docs")
    old, untouched = first._session, neighbor._session
    live.mcp_client.connector("docs", refresh=True)
    assert first._session is not old and neighbor._session is untouched
    assert neighbor.call_tool_sync("old", {}) == "old"


def test_preview_styles_its_source_only_for_display(monkeypatch, capsys):
    import sys

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(tui, "confirm_inline", lambda _: True)
    body = mcp_browser._preview("MCP resource docs", [SimpleNamespace(text="Evidence")])
    assert "\x1b[36mMCP resource docs" in capsys.readouterr().out
    assert body == "MCP resource docs\n\nEvidence"
