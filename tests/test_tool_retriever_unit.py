from rigby2d_agent.tool_retriever import ToolRetriever


TOOLS = [
    {"name": "inspect_project", "description": "Inspect project files and structure."},
    {"name": "describe_rig", "description": "Describe the rig hierarchy and bones."},
    {"name": "validate_project", "description": "Validate project consistency."},
    {"name": "describe_animation", "description": "Describe animation details."},
    {"name": "sample_pose", "description": "Sample a character pose."},
    {"name": "add_animation", "description": "Create and add an animation."},
    {"name": "set_bone_key", "description": "Set an animation bone key."},
]


def test_english_directory_scan_prefers_inspection_tools():
    retriever = ToolRetriever(default_top_k=5, min_score=20)

    result = retriever.retrieve(
        "Perform initial directory structure scan of the project folder",
        TOOLS,
    )

    names = {item["name"] for item in result["selected"]}
    assert "inspection" in result["matchedProfiles"]
    assert "inspect_project" in names
    assert "describe_rig" in names
    assert "add_animation" not in names
    assert "set_bone_key" not in names


def test_chinese_project_inspection_matches_inspection_profile():
    retriever = ToolRetriever(default_top_k=5, min_score=20)

    result = retriever.retrieve(
        "\u68c0\u67e5\u9879\u76ee\u7ed3\u6784\uff0c\u5206\u6790\u9aa8\u9abc\u5c42\u7ea7\u5e76\u9a8c\u8bc1\u9879\u76ee",
        TOOLS,
    )

    names = {item["name"] for item in result["selected"]}
    assert "inspection" in result["matchedProfiles"]
    assert "inspect_project" in names
    assert "validate_project" in names
    assert "add_animation" not in names
