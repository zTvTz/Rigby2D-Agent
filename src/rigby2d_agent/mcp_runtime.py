import argparse
import asyncio
import copy
import json
import shutil
import sys
import traceback
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from jsonschema import Draft202012Validator


MCP_SERVER = Path(r"D:\AIProjects\Rigby2D-MCP\src\mcp\server.js")
WORKSPACE = Path(r"D:\AIProjects\RigbyProjects")


class MCPRuntimeError(Exception):
    pass


class MCPRuntime:

    def __init__(self):
        self.session = None
        self.tools = {}
        self._stack = None
        self._tools_lock = asyncio.Lock()

    async def connect(self):
        if self.session is not None:
            return self

        node = shutil.which("node")

        if not node:
            raise MCPRuntimeError("找不到 Node.js，请检查 PATH")

        if not MCP_SERVER.is_file():
            raise FileNotFoundError(
                f"MCP Server 不存在：{MCP_SERVER}"
            )

        if not WORKSPACE.is_dir():
            raise FileNotFoundError(
                f"工作区不存在：{WORKSPACE}"
            )

        params = StdioServerParameters(
            command=node,
            args=[
                str(MCP_SERVER),
                "--root",
                str(WORKSPACE),
            ],
        )

        self._stack = AsyncExitStack()

        try:
            read, write = await self._stack.enter_async_context(
                stdio_client(params)
            )

            self.session = await self._stack.enter_async_context(
                ClientSession(read, write)
            )

            init = await self.session.initialize()

            print(
                f"[MCP] 协议初始化成功：{init.protocol_version}"
            )

            await self.refresh_tools()

            return self

        except Exception:
            await self.close()
            raise

    async def close(self):
        async with self._tools_lock:
            if self._stack is not None:
                await self._stack.aclose()

            self._stack = None
            self.session = None
            self.tools.clear()

    async def __aenter__(self):
        return await self.connect()

    async def __aexit__(self, exc_type, exc_value, tb):
        await self.close()

    @staticmethod
    def _to_dict(value):
        if hasattr(value, "model_dump"):
            return value.model_dump(
                by_alias=True,
                exclude_none=True,
            )

        if isinstance(value, dict):
            return value

        return {"value": str(value)}

    async def refresh_tools(self):
        if self.session is None:
            raise MCPRuntimeError("MCP 尚未连接")

        async with self._tools_lock:
            candidate = {}

            try:
                response = await self.session.list_tools()
                discovered = response.tools
                for tool in discovered:
                    data = copy.deepcopy(self._to_dict(tool))
                    name = data.get("name")

                    if not isinstance(name, str) or not name.strip():
                        raise MCPRuntimeError("发现没有有效名称的 MCP 工具")
                    if name in candidate:
                        raise MCPRuntimeError(f"发现重复的 MCP 工具名称：{name}")

                    schema = data.get("inputSchema")
                    if not isinstance(schema, dict):
                        raise MCPRuntimeError(
                            f"MCP 工具 {name!r} 缺少有效 inputSchema"
                        )
                    if schema.get("type") != "object":
                        raise MCPRuntimeError(
                            f"MCP 工具 {name!r} 的 inputSchema 根类型必须为 object"
                        )

                    try:
                        Draft202012Validator.check_schema(schema)
                    except Exception as exc:
                        raise MCPRuntimeError(
                            f"MCP 工具 {name!r} 的 inputSchema 无效：{exc}"
                        ) from exc

                    candidate[name] = data
            except MCPRuntimeError:
                raise
            except Exception as exc:
                raise MCPRuntimeError(
                    f"MCP 工具发现或校验失败：{type(exc).__name__}: {exc}"
                ) from exc

            # Publish only after the complete candidate snapshot is valid.
            self.tools = candidate

            print(f"[MCP] 工具缓存完成：{len(candidate)} 个")
            return copy.deepcopy(candidate)

    def list_tools(self):
        return copy.deepcopy(list(self.tools.values()))

    def get_tool(self, name):
        tool = self.tools.get(name)
        if tool is None:
            raise MCPRuntimeError(f"不存在 MCP 工具：{name}")
        return copy.deepcopy(tool)

    async def call_tool(self, name, arguments=None, *, expected_schema=None):
        async with self._tools_lock:
            if self.session is None:
                raise MCPRuntimeError("MCP 尚未连接")

            current = self.tools.get(name)
            if current is None:
                raise MCPRuntimeError(f"不存在 MCP 工具：{name}")

            if expected_schema is not None:
                if current.get("inputSchema") != expected_schema:
                    raise MCPRuntimeError(
                        f"MCP 工具 {name!r} 的 schema 已变化，拒绝执行"
                    )

            if arguments is None:
                arguments = {}

            if not isinstance(arguments, dict):
                raise TypeError("工具参数必须是 JSON 对象（Python dict）")

            try:
                json.dumps(arguments, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"工具参数不是有效 JSON：{exc}") from exc

            print(f"[MCP] 正在调用：{name}")
            result = await self.session.call_tool(
                name=name,
                arguments=arguments,
            )

            data = self._to_dict(result)
            output = {
                "tool": name,
                "isError": bool(data.get("isError", False)),
                "content": data.get("content", []),
            }

            structured = data.get("structuredContent")
            if structured is not None:
                output["structuredContent"] = structured

            if output["isError"]:
                raise MCPRuntimeError(
                    "MCP 工具执行失败："
                    + json.dumps(output, ensure_ascii=False, default=str)
                )

            return output


async def main():
    parser = argparse.ArgumentParser(
        description="Rigby2D MCP Runtime"
    )

    parser.add_argument(
        "--call",
        help="MCP 工具名称",
    )

    parser.add_argument(
        "--arguments",
        default="{}",
        help="工具参数 JSON",
    )

    args = parser.parse_args()

    async with MCPRuntime() as runtime:

        if args.call:
            arguments = json.loads(args.arguments)

            if not isinstance(arguments, dict):
                raise ValueError(
                    "--arguments 必须是 JSON 对象"
                )

            result = await runtime.call_tool(
                args.call,
                arguments,
            )

            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            )

        else:
            tools = runtime.list_tools()

            print("\n========== MCP 工具列表 ==========")

            for index, tool in enumerate(tools, 1):
                print(
                    f"{index:02d}. {tool['name']}"
                )

            print(
                f"\n工具总数：{len(tools)}"
            )

            if "inspect_project" in runtime.tools:
                print(
                    "\n========== inspect_project Schema =========="
                )

                print(
                    json.dumps(
                        runtime.get_tool(
                            "inspect_project"
                        )["inputSchema"],
                        ensure_ascii=False,
                        indent=2,
                    )
                )

            print("\nMCPRuntime 测试通过。")


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except Exception as exc:
        print(
            "\nMCPRuntime 执行失败：",
            file=sys.stderr,
        )

        traceback.print_exception(
            type(exc),
            exc,
            exc.__traceback__,
        )

        sys.exit(1)
