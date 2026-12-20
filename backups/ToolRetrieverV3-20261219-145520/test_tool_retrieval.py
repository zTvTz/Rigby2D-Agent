import asyncio
import sys

from rigby2d_agent.mcp_runtime import MCPRuntime
from rigby2d_agent.tool_retriever import ToolRetriever


TASKS = [
    {
        "name": "PSD 自动绑骨",
        "task": "检查 PSD 分层角色图片，识别身体部位并自动绑定骨骼",
        "expected": ["autorig", "detect_parts"],
    },
    {
        "name": "网格权重",
        "task": "创建角色网格顶点，自动计算骨骼权重并平滑权重",
        "expected": [
            "make_mesh", "auto_weight",
            "set_weights", "smooth_weights",
        ],
    },
    {
        "name": "动画制作",
        "task": "制作角色骨骼动画，设置关键帧并检查动画质量",
        "expected": [
            "add_animation", "set_bone_key",
            "lint_animations",
        ],
    },
    {
        "name": "多角色场景",
        "task": "把多个角色加入场景，为演员安排动画片段和镜头",
        "expected": ["add_actor", "add_clip", "set_actor"],
    },
    {
        "name": "音频口型",
        "task": "导入配音音频并进行口型同步",
        "expected": ["add_audio_track", "lip_sync"],
    },
    {
        "name": "物理模拟",
        "task": "为角色头发添加物理模拟并进行物理烘焙",
        "expected": ["bake_physics"],
    },
]


async def main():
    retriever = ToolRetriever(default_top_k=8, min_score=20)
    passed = 0
    failed = 0

    async with MCPRuntime() as runtime:
        tools = runtime.list_tools()
        available = {tool["name"] for tool in tools}

        print(f"\nMCP 工具总数：{len(tools)}")

        for case in TASKS:
            result = retriever.retrieve(case["task"], tools)
            selected_names = {
                item["name"] for item in result["selected"]
            }

            expected_available = [
                name for name in case["expected"]
                if name in available
            ]

            missing = [
                name for name in expected_available
                if name not in selected_names
            ]

            print("\n" + "=" * 65)
            print(f"任务：{case['name']}")
            print(f"识别方向：{result['matchedProfiles']}")
            print(
                f"候选工具：{result['selectedCount']}"
                f" / {result['totalAvailable']}"
            )

            for item in result["selected"]:
                print(
                    f"{item['name']:<25}"
                    f"评分={item['score']:<5}"
                    f"来源={item['source']}"
                )

            if missing:
                failed += 1
                print(f"[失败] 预期工具未进入候选：{missing}")
            else:
                passed += 1
                print("[通过] 预期工具检索检查")

            unavailable = [
                name for name in case["expected"]
                if name not in available
            ]
            if unavailable:
                print(f"[提示] MCP 实际不存在这些预期名称：{unavailable}")

        print("\n" + "=" * 65)
        print(f"通过：{passed}")
        print(f"失败：{failed}")

        if failed:
            raise RuntimeError("部分任务未能检索到预期工具")

        print("\nToolRetriever V2 测试通过。")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"\n测试失败：{exc}", file=sys.stderr)
        raise
