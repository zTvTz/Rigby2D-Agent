import asyncio
import sys

from rigby2d_agent.mcp_runtime import MCPRuntime
from rigby2d_agent.tool_retriever import ToolRetriever


TASKS = [
    {
        "name": "中文 PSD 自动绑骨",
        "task": "为角色 PSD 自动绑定骨骼",
        "profiles": ["autorig"],
        "expected": ["autorig", "detect_parts"],
    },
    {
        "name": "中文网格权重",
        "task": "为角色创建网格并优化蒙皮权重",
        "profiles": ["mesh"],
        "expected": [
            "make_mesh", "auto_weight",
            "set_weights", "smooth_weights",
        ],
    },
    {
        "name": "中文动画",
        "task": "为角色制作骨骼动画和关键帧",
        "profiles": ["animation"],
        "expected": [
            "add_animation", "set_bone_key",
            "describe_animation",
        ],
    },
    {
        "name": "中文多角色场景",
        "task": "制作多个角色的场景表演",
        "profiles": ["scene"],
        "expected": ["add_actor", "add_clip", "set_actor"],
    },
    {
        "name": "中文音频口型",
        "task": "制作语音口型同步",
        "profiles": ["audio"],
        "expected": ["lip_sync", "add_audio_track"],
    },
    {
        "name": "中文物理模拟",
        "task": "配置头发和衣服的物理模拟",
        "profiles": ["physics"],
        "expected": ["bake_physics", "add_constraint"],
    },
    {
        "name": "英文 PSD 自动绑骨",
        "task": "Create a 2D character PSD and automatically rig its skeleton",
        "profiles": ["autorig"],
        "expected": ["autorig", "detect_parts"],
    },
    {
        "name": "英文网格权重",
        "task": "Create mesh and optimize skin weights",
        "profiles": ["mesh"],
        "expected": [
            "make_mesh", "auto_weight",
            "set_weights", "smooth_weights",
        ],
    },
    {
        "name": "英文骨骼动画",
        "task": "Create skeletal animation and keyframes",
        "profiles": ["animation"],
        "expected": ["add_animation", "set_bone_key"],
    },
    {
        "name": "英文多角色场景",
        "task": "Create a multi-character scene",
        "profiles": ["scene"],
        "expected": ["add_actor", "add_clip"],
    },
    {
        "name": "英文音频口型",
        "task": "Create audio lip sync",
        "profiles": ["audio"],
        "expected": ["lip_sync", "add_audio_track"],
    },
    {
        "name": "英文物理模拟",
        "task": "Configure hair and cloth physics simulation",
        "profiles": ["physics"],
        "expected": ["bake_physics", "add_constraint"],
    },
    {
        "name": "跨专业：绑骨和网格",
        "task": (
            "Create a PSD character, rig its skeleton, "
            "create mesh and optimize skin weights"
        ),
        "profiles": ["autorig", "mesh"],
        "expected": [
            "autorig", "detect_parts",
            "make_mesh", "auto_weight",
        ],
    },
    {
        "name": "跨专业：场景和动画",
        "task": (
            "Create a multi-character scene and animate "
            "the actors with skeletal keyframes"
        ),
        "profiles": ["scene", "animation"],
        "expected": [
            "add_actor", "add_animation", "set_bone_key",
        ],
        "top_k": 12,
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
        print(f"测试任务数：{len(TASKS)}")

        for case in TASKS:
            result = retriever.retrieve(
                case["task"],
                tools,
                case.get("top_k"),
            )

            selected_names = {
                item["name"] for item in result["selected"]
            }

            missing_tools = [
                name for name in case["expected"]
                if name in available and name not in selected_names
            ]

            missing_profiles = [
                profile for profile in case["profiles"]
                if profile not in result["matchedProfiles"]
            ]

            print("\n" + "=" * 70)
            print(f"任务：{case['name']}")
            print(f"识别专业：{result['matchedProfiles']}")
            print(
                f"候选工具：{result['selectedCount']}"
                f" / {result['totalMatched']}"
                f" / {result['totalAvailable']}"
            )
            print("工具：", [
                item["name"] for item in result["selected"]
            ])

            if missing_profiles or missing_tools:
                failed += 1
                print("[失败]")

                if missing_profiles:
                    print("未识别专业：", missing_profiles)

                if missing_tools:
                    print("缺少候选工具：", missing_tools)
            else:
                passed += 1
                print("[通过]")

        print("\n" + "=" * 70)
        print(f"通过：{passed}")
        print(f"失败：{failed}")

        if failed:
            raise RuntimeError("ToolRetriever V3 测试未全部通过")

        print("\nToolRetriever V3 测试通过。")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"\n测试失败：{exc}", file=sys.stderr)
        raise