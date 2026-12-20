from rigby2d_agent.mcp_runtime import MCPRuntime


def test_list_tools_preserves_annotations():
    runtime = MCPRuntime()
    runtime.tools = {
        "inspect_project": {
            "name": "inspect_project",
            "description": "Inspect",
            "inputSchema": {"type": "object"},
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
            },
        }
    }

    listed = runtime.list_tools()

    assert listed[0]["annotations"]["readOnlyHint"] is True
    assert listed[0]["annotations"]["destructiveHint"] is False


def test_get_tool_preserves_annotations():
    runtime = MCPRuntime()
    runtime.tools = {
        "inspect_project": {
            "name": "inspect_project",
            "description": "Inspect",
            "inputSchema": {"type": "object"},
            "annotations": {"readOnlyHint": True},
        }
    }

    tool = runtime.get_tool("inspect_project")

    assert tool["annotations"]["readOnlyHint"] is True