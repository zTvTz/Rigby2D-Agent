"""Read-only task acceptance verifier for Rigby2D projects."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rigby2d_agent.mcp_runtime import MCPRuntime, WORKSPACE
from rigby2d_agent.tool_permissions import is_read_only_tool


class TaskVerifier:
    """Verify project results using explicitly read-only MCP tools."""

    BASE_TOOLS = ("inspect_project", "validate_project")

    RIG_TOOLS = ("describe_rig",)
    ANIMATION_TOOLS = ("describe_animation", "sample_pose")

    def __init__(self, mcp_runtime):
        if not callable(getattr(mcp_runtime, "list_tools", None)):
            raise TypeError("mcp_runtime must implement list_tools().")

        if not callable(getattr(mcp_runtime, "get_tool", None)):
            raise TypeError("mcp_runtime must implement get_tool().")

        if not callable(getattr(mcp_runtime, "call_tool", None)):
            raise TypeError("mcp_runtime must implement call_tool().")

        self.runtime = mcp_runtime

    @staticmethod
    def _resolve_path(project_path: str) -> Path:
        if not isinstance(project_path, str) or not project_path.strip():
            raise ValueError("project_path must be a non-empty string.")

        workspace = Path(WORKSPACE).resolve()
        path = Path(project_path)

        if not path.is_absolute():
            path = workspace / path

        resolved = path.resolve()

        try:
            resolved.relative_to(workspace)
        except ValueError as exc:
            raise ValueError(
                "project_path must resolve inside the configured workspace."
            ) from exc

        return resolved

    @staticmethod
    def _task_kind(task: str) -> str:
        text = task.lower()

        if any(word in text for word in (
            "动画", "关键帧", "animation", "keyframe",
            "animate", "motion",
        )):
            return "animation"

        if any(word in text for word in (
            "绑骨", "骨骼绑定", "自动绑定", "autorig",
            "rigging", "skeleton", "骨骼",
            "网格", "蒙皮", "mesh", "skinning",
            "物理", "physics",
        )):
            return "rig"

        return "project"

    @staticmethod
    def _read_only(tool: Mapping[str, Any]) -> bool:
        """Trust only the local read-only tool inventory."""
        return is_read_only_tool(tool.get("name"))

    @staticmethod
    def _extract_payload(result: Any) -> Any:
        if not isinstance(result, Mapping):
            return None

        if result.get("isError") is True:
            return None

        structured = result.get("structuredContent")

        if structured is not None:
            return structured

        content = result.get("content")

        if not isinstance(content, list):
            return None

        for item in content:
            if not isinstance(item, Mapping):
                continue

            text = item.get("text")

            if not isinstance(text, str):
                continue

            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                continue

        return None

    @staticmethod
    def _make_result():
        return {
            "status": "needs_review",
            "passed": [],
            "failed": [],
            "checks": [],
            "errors": [],
            "warnings": [],
            "evidence": [],
        }

    def _record(
        self,
        result: dict[str, Any],
        name: str,
        status: str,
        message: str,
        evidence: Any = None,
    ):
        check = {
            "name": name,
            "status": status,
            "message": message,
        }

        result["checks"].append(check)

        if status == "passed":
            result["passed"].append(name)
        elif status == "failed":
            result["failed"].append(name)

        if evidence is not None:
            result["evidence"].append({
                "tool": name,
                "data": evidence,
            })

    async def verify(
        self,
        task: str,
        project_path: str,
        acceptance_criteria: tuple[str, ...] | list[str] | None = None,
        animation_name: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string.")

        if acceptance_criteria is None:
            criteria = ()
        elif isinstance(acceptance_criteria, (tuple, list)) and all(
            isinstance(item, str) and item.strip()
            for item in acceptance_criteria
        ):
            criteria = tuple(item.strip() for item in acceptance_criteria)
        else:
            raise TypeError(
                'acceptance_criteria must be a list or tuple of non-empty strings.'
            )

        result = self._make_result()
        result['acceptance_criteria'] = []
        for index, criterion in enumerate(criteria, start=1):
            result['acceptance_criteria'].append({
                'criterion': criterion,
                'status': 'needs_review',
            })
            self._record(
                result,
                f'acceptance_criterion_{index}',
                'unknown',
                f'验收条件尚未自动验证：{criterion}',
            )
        if criteria:
            result['warnings'].append(
                'Task-level acceptance criteria were recorded but remain unverified.'
            )

        try:
            path = self._resolve_path(project_path)
        except Exception as exc:
            result["status"] = "failed"
            result["errors"].append(str(exc))
            return result

        if not path.is_file():
            result["status"] = "failed"
            result["errors"].append(
                f"Project file does not exist: {path}"
            )
            self._record(
                result,
                "project_file",
                "failed",
                "待验收项目文件不存在。",
            )
            return result

        self._record(
            result,
            "project_file",
            "passed",
            "待验收项目文件存在。",
            {"path": str(path), "size": path.stat().st_size},
        )

        try:
            available = {
                item["name"]: item
                for item in self.runtime.list_tools()
                if isinstance(item, Mapping)
                and isinstance(item.get("name"), str)
            }
        except Exception as exc:
            # MCP availability failures do not prove project failure.
            result["status"] = "needs_review"
            result["errors"].append(
                f"Unable to list MCP tools: {type(exc).__name__}: {exc}"
            )
            return result

        kind = self._task_kind(task)

        required = list(self.BASE_TOOLS)

        if kind == "rig":
            required.extend(self.RIG_TOOLS)

        if kind == "animation":
            required.extend(self.RIG_TOOLS)

            if animation_name:
                required.append("describe_animation")
                required.append("sample_pose")
            else:
                result["warnings"].append(
                    "动画任务未提供 animation_name，跳过指定动画时间线检查。"
                )

        required = list(dict.fromkeys(required))

        passed_validation = False
        validation_explicitly_failed = False
        has_inspection = False
        required_evidence_complete = True

        for name in required:
            try:
                tool = available.get(name)

                if tool is None:
                    result["warnings"].append(
                        f"运行时没有注册验收工具：{name}"
                    )
                    required_evidence_complete = False
                    self._record(
                        result,
                        name,
                        "skipped",
                        "工具未注册，无法执行该项验收。",
                    )
                    continue

                # Always retrieve the authoritative current definition.
                tool = self.runtime.get_tool(name)

                if not isinstance(tool, Mapping):
                    raise TypeError("get_tool() did not return a mapping.")

                if not self._read_only(tool):
                    result["warnings"].append(
                        f"拒绝调用本地权限名单之外的验收工具：{name}"
                    )
                    required_evidence_complete = False
                    self._record(
                        result,
                        name,
                        "skipped",
                        "工具不在本地可信只读工具名单中。",
                    )
                    continue

                schema = tool.get("inputSchema")

                if not isinstance(schema, Mapping):
                    raise ValueError("Tool has no valid inputSchema.")

                properties = schema.get("properties", {})
                required_args = schema.get("required", [])

                if not isinstance(properties, Mapping):
                    raise ValueError("Tool schema properties is invalid.")

                arguments = {}

                if "path" in properties:
                    arguments["path"] = str(path)

                if name == "describe_animation":
                    if not animation_name:
                        required_evidence_complete = False
                        self._record(
                            result,
                            name,
                            "skipped",
                            "缺少 animation_name，无法满足工具参数。",
                        )
                        continue

                    arguments["animation"] = animation_name

                if name == "sample_pose":
                    if animation_name and "animation" in properties:
                        arguments["animation"] = animation_name

                    if "time" in properties:
                        arguments["time"] = 0

                missing = [
                    arg for arg in required_args
                    if arg not in arguments
                ]

                if missing:
                    required_evidence_complete = False
                    result["warnings"].append(
                        f"{name} 缺少无法安全推导的必需参数：{missing}"
                    )
                    self._record(
                        result,
                        name,
                        "skipped",
                        "无法安全构造完整的工具参数。",
                    )
                    continue

                # Only arguments derived from the inspected schema are passed.
                if not isinstance(arguments, dict):
                    raise TypeError("Tool arguments must be a dict.")

                if isinstance(self.runtime, MCPRuntime):
                    raw = await self.runtime.call_tool(
                        name,
                        arguments,
                        expected_schema=schema,
                    )
                else:
                    raw = await self.runtime.call_tool(name, arguments)

                if isinstance(raw, Mapping) and raw.get("isError") is True:
                    raise RuntimeError("MCP returned isError=True.")

                payload = self._extract_payload(raw)

                if not isinstance(payload, Mapping) or not payload:
                    required_evidence_complete = False
                    result["warnings"].append(
                        f"{name} 没有返回可识别的结构化验收证据。"
                    )
                    self._record(
                        result,
                        name,
                        "unknown",
                        "工具已调用，但返回结果缺少可判定的结构化证据。",
                    )
                    continue

                if name == "validate_project":
                    valid = payload.get("valid")

                    if valid is True:
                        passed_validation = True
                        self._record(
                            result,
                            name,
                            "passed",
                            "validate_project 明确返回 valid=True。",
                            payload,
                        )
                    elif valid is False:
                        validation_explicitly_failed = True
                        self._record(
                            result,
                            name,
                            "failed",
                            "validate_project 明确返回 valid=False。",
                            payload,
                        )
                        result["errors"].append(
                            "Rigby2D 项目验证未通过。"
                        )
                    else:
                        required_evidence_complete = False
                        self._record(
                            result,
                            name,
                            "unknown",
                            "验证结果没有明确的 valid 布尔值。",
                            payload,
                        )

                elif name == "inspect_project":
                    has_inspection = True
                    self._record(
                        result,
                        name,
                        "unknown",
                        "已取得项目结构检查数据；这只证明证据已检索，不代表任务验收条件通过。",
                        payload,
                    )

                else:
                    self._record(
                        result,
                        name,
                        "unknown",
                        "已取得只读工具返回的数据；这只证明证据已检索，不代表任务验收条件通过。",
                        payload,
                    )

            except Exception as exc:
                required_evidence_complete = False
                result["errors"].append(
                    f"{name}: {type(exc).__name__}: {exc}"
                )
                self._record(
                    result,
                    name,
                    "unknown",
                    f"工具调用或结果处理异常，无法完成验收：{type(exc).__name__}: {exc}",
                )

        if validation_explicitly_failed:
            result["status"] = "failed"
        elif (
            passed_validation
            and has_inspection
            and required_evidence_complete
            and not result["failed"]
        ):
            result["status"] = "passed"
        else:
            result["status"] = "needs_review"

        if criteria and result['status'] == 'passed':
            result['status'] = 'needs_review'
        return result