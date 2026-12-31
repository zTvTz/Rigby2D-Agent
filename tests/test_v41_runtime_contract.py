import asyncio
from types import SimpleNamespace

import pytest

from rigby2d_agent.mcp_runtime import MCPRuntime, MCPRuntimeError


SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}


class FakeSession:
    def __init__(self, tools):
        self.tools = tools
        self.calls = []

    async def list_tools(self):
        if isinstance(self.tools, Exception):
            raise self.tools
        return SimpleNamespace(tools=self.tools)

    async def call_tool(self, *, name, arguments):
        self.calls.append((name, arguments))
        return {
            "isError": False,
            "content": [{"type": "text", "text": "ok"}],
        }


def tool(name="inspect_project", schema=None):
    return {
        "name": name,
        "inputSchema": schema or SCHEMA,
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    }


def runtime_with(tools):
    runtime = MCPRuntime()
    runtime.session = FakeSession(tools)
    return runtime


@pytest.mark.asyncio
async def test_refresh_rejects_duplicate_names_and_preserves_snapshot():
    runtime = runtime_with([tool()])
    await runtime.refresh_tools()
    before = runtime.list_tools()

    runtime.session.tools = [tool(), tool()]
    with pytest.raises(MCPRuntimeError, match="重复"):
        await runtime.refresh_tools()

    assert runtime.list_tools() == before


@pytest.mark.asyncio
async def test_refresh_rejects_invalid_schema_and_preserves_snapshot():
    runtime = runtime_with([tool()])
    await runtime.refresh_tools()
    before = runtime.list_tools()

    runtime.session.tools = [tool(schema={"type": "object", "properties": {"x": {"type": "not-a-type"}}})]
    with pytest.raises(MCPRuntimeError):
        await runtime.refresh_tools()

    assert runtime.list_tools() == before


@pytest.mark.asyncio
async def test_refresh_failure_preserves_snapshot():
    runtime = runtime_with([tool()])
    await runtime.refresh_tools()
    before = runtime.list_tools()

    runtime.session.tools = RuntimeError("discovery failed")
    with pytest.raises(MCPRuntimeError):
        await runtime.refresh_tools()

    assert runtime.list_tools() == before


@pytest.mark.asyncio
async def test_accessors_return_deep_copies():
    runtime = runtime_with([tool()])
    await runtime.refresh_tools()

    listed = runtime.list_tools()
    listed[0]["inputSchema"]["properties"]["path"]["type"] = "integer"
    fetched = runtime.get_tool("inspect_project")
    fetched["annotations"]["readOnlyHint"] = False

    actual = runtime.get_tool("inspect_project")
    assert actual["inputSchema"] == SCHEMA
    assert actual["annotations"]["readOnlyHint"] is True


@pytest.mark.asyncio
async def test_call_tool_schema_guard_rejects_drift_without_call():
    runtime = runtime_with([tool()])
    await runtime.refresh_tools()

    changed = {
        "type": "object",
        "properties": {"path": {"type": "integer"}},
        "required": ["path"],
    }
    runtime.tools["inspect_project"]["inputSchema"] = changed

    with pytest.raises(MCPRuntimeError, match="schema 已变化"):
        await runtime.call_tool(
            "inspect_project",
            {"path": "a.psd"},
            expected_schema=SCHEMA,
        )

    assert runtime.session.calls == []


@pytest.mark.asyncio
async def test_call_tool_accepts_matching_schema_guard():
    runtime = runtime_with([tool()])
    await runtime.refresh_tools()

    result = await runtime.call_tool(
        "inspect_project",
        {"path": "a.psd"},
        expected_schema=SCHEMA,
    )

    assert result["isError"] is False
    assert len(runtime.session.calls) == 1


@pytest.mark.asyncio
async def test_refresh_tools_preserves_dictionary_return_contract():
    runtime = runtime_with([tool()])
    result = await runtime.refresh_tools()

    assert isinstance(result, dict)
    assert list(result) == ["inspect_project"]
    assert result["inspect_project"]["inputSchema"] == SCHEMA


@pytest.mark.asyncio
async def test_close_waits_for_inflight_runtime_lock():
    runtime = runtime_with([tool()])
    await runtime.refresh_tools()

    await runtime._tools_lock.acquire()
    close_task = asyncio.create_task(runtime.close())

    try:
        await asyncio.sleep(0)
        assert not close_task.done()
    finally:
        runtime._tools_lock.release()

    await close_task
    assert runtime.session is None
    assert runtime.tools == {}
