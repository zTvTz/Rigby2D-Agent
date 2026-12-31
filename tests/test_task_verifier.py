import pytest
import rigby2d_agent.task_verifier as task_verifier_module


@pytest.fixture(autouse=True)
def _use_tmp_path_as_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(
        task_verifier_module,
        "WORKSPACE",
        tmp_path,
    )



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
    inspect_check = next(
        item for item in result["checks"]
        if item["name"] == "inspect_project"
    )
    assert inspect_check["status"] == "unknown"
    assert bool(inspect_check["message"])
    assert any(
        item["tool"] == "inspect_project"
        for item in result["evidence"]
    )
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
async def test_annotations_cannot_deny_trusted_read_only_tools(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = FakeRuntime(
        annotations={
            "validate_project": {},
            "inspect_project": {"readOnlyHint": False, "destructiveHint": True},
        }
    )

    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert result["status"] == "passed"
    assert {name for name, _ in runtime.calls} == {
        "validate_project",
        "inspect_project",
    }


def test_task_verifier_uses_local_tool_names_not_annotations():
    assert TaskVerifier._read_only({
        "name": "inspect_project",
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    }) is True

    assert TaskVerifier._read_only({
        "name": "add_bone",
        "annotations": READ_ONLY,
    }) is False

    assert TaskVerifier._read_only({
        "name": "unregistered_tool",
        "annotations": READ_ONLY,
    }) is False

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

@pytest.mark.asyncio
async def test_task_verifier_passes_expected_schema_to_mcp_runtime(tmp_path):
    from rigby2d_agent.mcp_runtime import MCPRuntime

    class GuardedRuntime(FakeRuntime, MCPRuntime):
        def __init__(self):
            FakeRuntime.__init__(self)
            self.expected_schemas = []

        async def call_tool(self, name, arguments=None, *, expected_schema=None):
            self.expected_schemas.append((name, expected_schema))
            return await FakeRuntime.call_tool(self, name, arguments)

    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    runtime = GuardedRuntime()
    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert result["status"] == "passed"
    assert len(runtime.expected_schemas) == 2
    assert all(schema == SCHEMA for _, schema in runtime.expected_schemas)
    assert {name for name, _ in runtime.expected_schemas} == {
        "validate_project",
        "inspect_project",
    }


@pytest.mark.asyncio
async def test_verify_rejects_unknown_runtime_tool_name_without_calling_it(tmp_path):
    project = tmp_path / "Character.rigby"
    project.write_text("test", encoding="utf-8")

    class UnknownNameRuntime(FakeRuntime):
        def get_tool(self, name):
            tool = dict(self.tools[name])
            tool["name"] = "future_unregistered_tool"
            return tool

    runtime = UnknownNameRuntime()
    result = await TaskVerifier(runtime).verify(
        "Inspect project",
        str(project),
    )

    assert runtime.calls == []
    assert result["status"] != "passed"
    assert result["errors"] or result["warnings"]
def test_resolve_path_rejects_absolute_path_outside_workspace(tmp_path):
    outside = tmp_path.parent / "outside-project.rig"
    with pytest.raises(ValueError, match="inside the configured workspace"):
        TaskVerifier._resolve_path(str(outside))


def test_resolve_path_rejects_parent_directory_traversal(tmp_path):
    traversal = tmp_path / ".." / "outside-project.rig"
    with pytest.raises(ValueError, match="inside the configured workspace"):
        TaskVerifier._resolve_path(str(traversal))


def test_resolve_path_rejects_symlink_to_outside_workspace(tmp_path):
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    link = tmp_path / "outside-link"

    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip("Directory symlink creation is unavailable: " + str(exc))

    escaped = link / "external-project.rig"
    with pytest.raises(ValueError, match="inside the configured workspace"):
        TaskVerifier._resolve_path(str(escaped))

@pytest.mark.asyncio
async def test_acceptance_criteria_are_recorded_as_unverified(tmp_path):
    project = tmp_path / 'Character.rigby'
    project.write_text('test', encoding='utf-8')

    result = await TaskVerifier(FakeRuntime()).verify(
        'Inspect project structure',
        str(project),
        acceptance_criteria=(
            'Report structure.',
            'Report validation warnings.',
        ),
    )

    assert result['status'] == 'needs_review'
    assert result['acceptance_criteria'] == [
        {'criterion': 'Report structure.', 'status': 'needs_review'},
        {'criterion': 'Report validation warnings.', 'status': 'needs_review'},
    ]
    assert not any(
        item.startswith('acceptance_criterion_')
        for item in result['passed']
    )
