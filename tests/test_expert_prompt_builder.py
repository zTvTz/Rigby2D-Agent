import unittest

from rigby2d_agent.expert_prompt_builder import (
    ExpertPromptBuilder,
    ExpertPromptBuilderError,
)


class ExpertPromptBuilderTests(unittest.TestCase):

    def setUp(self):
        self.builder = ExpertPromptBuilder()

    def make_retrieval(self, profile, names):
        return {
            "matchedProfiles": [profile] if profile else [],
            "selected": [
                {
                    "name": name,
                    "description": f"{name} tool",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "project": {"type": "string"},
                        },
                        "required": ["project"],
                    },
                }
                for name in names
            ],
        }

    def test_six_expert_profiles(self):
        cases = [
            ("autorig", "2D 角色拆图与自动骨骼绑定专家"),
            ("mesh", "2D 角色网格与蒙皮权重专家"),
            ("animation", "2D 骨骼动画专家"),
            ("scene", "2D 多角色场景与表演编排专家"),
            ("audio", "2D 角色音频与口型同步专家"),
            ("physics", "2D 角色物理与动态模拟专家"),
        ]

        for profile, expected_role in cases:
            with self.subTest(profile=profile):
                retrieval = self.make_retrieval(
                    profile,
                    ["inspect_project", "validate_project"],
                )

                prompt = self.builder.build(
                    "完成当前项目任务",
                    retrieval,
                )

                self.assertIn(expected_role, prompt)
                self.assertIn("Execution Protocol", prompt)
                self.assertIn("Phase 1: Understand", prompt)
                self.assertIn("Phase 6: Verify", prompt)

    def test_unknown_task_uses_general_expert(self):
        retrieval = self.make_retrieval(
            None,
            ["inspect_project"],
        )

        prompt = self.builder.build(
            "检查一个尚未支持的项目类型",
            retrieval,
        )

        self.assertIn(
            "Rigby2D 项目自动化与制作专家",
            prompt,
        )

    def test_task_is_preserved(self):
        task = "为 TestCharacter 制作完整角色动画"
        retrieval = self.make_retrieval(
            "animation",
            ["add_animation"],
        )

        prompt = self.builder.build(task, retrieval)

        self.assertIn(task, prompt)

    def test_tool_schema_is_preserved(self):
        schema = {
            "type": "object",
            "properties": {
                "project": {"type": "string"},
                "enabled": {"type": "boolean"},
            },
            "required": ["project", "enabled"],
        }

        retrieval = {
            "matchedProfiles": ["animation"],
            "selected": [{
                "name": "test_tool",
                "description": "Test tool",
                "inputSchema": schema,
            }],
        }

        prompt = self.builder.build("测试任务", retrieval)

        self.assertIn('"enabled"', prompt)
        self.assertIn('"type": "boolean"', prompt)

        self.assertIn('"project"', prompt)
        self.assertIn('"boolean"', prompt)
        self.assertIn('"required"', prompt)

    def test_only_retrieved_tools_are_included(self):
        retrieval = self.make_retrieval(
            "scene",
            ["add_actor", "add_clip"],
        )

        prompt = self.builder.build("制作场景", retrieval)

        self.assertIn('"add_actor"', prompt)
        self.assertIn('"add_clip"', prompt)
        self.assertNotIn('"autorig"', prompt)
        self.assertNotIn('"make_mesh"', prompt)

    def test_empty_task_rejected(self):
        retrieval = self.make_retrieval(
            "scene",
            ["add_actor"],
        )

        with self.assertRaises(ExpertPromptBuilderError):
            self.builder.build("", retrieval)

    def test_empty_tools_rejected(self):
        retrieval = {
            "matchedProfiles": ["scene"],
            "selected": [],
        }

        with self.assertRaises(ExpertPromptBuilderError):
            self.builder.build("制作场景", retrieval)

    def test_invalid_schema_rejected(self):
        retrieval = {
            "matchedProfiles": ["scene"],
            "selected": [{
                "name": "bad_tool",
                "description": "",
                "inputSchema": [],
            }],
        }

        with self.assertRaises(ExpertPromptBuilderError):
            self.builder.build("制作场景", retrieval)

    def test_duplicate_tools_removed(self):
        retrieval = self.make_retrieval(
            "scene",
            ["add_actor", "add_actor"],
        )

        prompt = self.builder.build("制作场景", retrieval)

        self.assertEqual(
            prompt.count('"name": "add_actor"'),
            1,
        )

    def test_schema_budget_rejected_without_truncation(self):
        builder = ExpertPromptBuilder(max_schema_chars=1000)

        retrieval = self.make_retrieval(
            "scene",
            ["add_actor"],
        )

        retrieval["selected"][0]["inputSchema"] = {
            "type": "object",
            "properties": {
                "large_field": {
                    "type": "string",
                    "description": "x" * 2000,
                }
            },
        }

        with self.assertRaises(ExpertPromptBuilderError):
            builder.build("制作场景", retrieval)


if __name__ == "__main__":
    unittest.main(verbosity=2)
