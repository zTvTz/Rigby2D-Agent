import pytest

from rigby2d_agent.task_verifier import TaskVerifier


SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
    },
    "required": ["path"],
    "additionalProperties": False,
}

READ_ONLY = {
    "readOnlyHint": True,
    "destructiveHint": False,
}


class FakeRuntime:
    def __init__(self, project_result=None, annotations=None, error=None, list_error=None):
        self.project_result = project_result or {
            "valid": True,
            "bones": 3,
        }
        self.annotations = annotations or {}
        self.error = error
        self.list_error = list_error
        self.calls = []

        self.tools = {
            name: {
                "name": name,
                "description": name,
                "inputSchema": SCHEMA,
                "annotations": self.annotations.get(name, READ_ONLY),
            }
            for name in (
                "inspect_project",
                "validate_project",
                "describe_rig",
            )
        }

    def list_tools(self):
        if self.list_error:
            raise self.list_error
        return list(self.tools.values())

    def get_tool(self, name):
        return self.tools[name]

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))

        if self.error:
            raise self.error

        if name == "validate_project":
            payload = self.project_result
        else:
            payload = {"summary": "inspection evidence"}

        return {
            "isError": False,
            "structuredContent": payload,
            "content": [],
        }


@pytest.mark.asyncio
async def test_success_requires_validation_and_inspection(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = FakeRuntime()
    verifier = TaskVerifier(runtime)

    result = await verifier.verify(
        "Inspect project structure",
        str(project),
    )

    assert result["status"] == "passed"
    assert "validate_project" in result["passed"]
    assert "inspect_project" in result["passed"]
    assert len(runtime.calls) == 2


@pytest.mark.asyncio
async def test_validation_failure_is_failed(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = FakeRuntime(project_result={"valid": False})
    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert result["status"] == "failed"
    assert result["failed"]


@pytest.mark.asyncio
async def test_missing_project_file_fails_without_tool_calls(tmp_path):
    runtime = FakeRuntime()
    missing = tmp_path / "missing.rigby"

    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(missing),
    )

    assert result["status"] == "failed"
    assert runtime.calls == []


@pytest.mark.asyncio
async def test_tool_without_read_only_annotation_is_never_called(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = FakeRuntime(
        annotations={
            "validate_project": {},
            "inspect_project": {"readOnlyHint": False},
            "describe_rig": READ_ONLY,
        }
    )

    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert result["status"] == "needs_review"
    assert runtime.calls == []


@pytest.mark.asyncio
async def test_destructive_tool_is_never_called(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = FakeRuntime(
        annotations={
            "validate_project": {
                "readOnlyHint": True,
                "destructiveHint": True,
            }
        }
    )

    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert result["status"] == "needs_review"
    assert all(name != "validate_project" for name, _ in runtime.calls)


@pytest.mark.asyncio
async def test_tool_exception_does_not_report_success(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = FakeRuntime(error=RuntimeError("simulated MCP failure"))

    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert result["status"] == "needs_review"
    assert result["errors"]
    assert result["status"] != "passed"


@pytest.mark.asyncio
async def test_list_tools_exception_needs_review(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")
    runtime = FakeRuntime(list_error=RuntimeError("MCP offline"))
    result = await TaskVerifier(runtime).verify("Inspect project", str(project))
    assert result["status"] == "needs_review"
    assert "Unable to list MCP tools" in result["errors"][0]


@pytest.mark.asyncio
async def test_missing_validation_tool_needs_review(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = FakeRuntime()
    runtime.tools.pop("validate_project")

    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert result["status"] == "needs_review"