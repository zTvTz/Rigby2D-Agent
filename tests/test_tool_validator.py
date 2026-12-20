import pytest

from rigby2d_agent.llm_client import ToolCall
from rigby2d_agent.tool_validator import (
    ToolValidationError,
    ToolValidator,
)


def make_retrieval():
    return {
        "selected": [
            {
                "name": "make_mesh",
                "description": "Create a character mesh.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "character_id": {"type": "string"},
                        "density": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                        },
                        "points": {
                            "type": "array",
                            "items": {
                                "type": "number",
                            },
                        },
                    },
                    "required": ["character_id", "density"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "inspect_project",
                "description": "Inspect the current project.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        ]
    }


def test_valid_arguments_pass():
    validator = ToolValidator(make_retrieval())

    assert validator.validate(
        "make_mesh",
        {
            "character_id": "hiyori",
            "density": 50,
            "points": [1, 2.5, 3],
        },
    )


def test_tool_call_object_passes():
    validator = ToolValidator(make_retrieval())

    call = ToolCall(
        id="call_001",
        name="inspect_project",
        arguments={"path": "Character.psd"},
    )

    assert validator.validate_call(call)


def test_unlisted_tool_is_rejected():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="allowlist"):
        validator.validate("autorig", {})


def test_missing_required_field_is_rejected():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="required"):
        validator.validate("make_mesh", {"character_id": "hiyori"})


def test_wrong_type_is_rejected():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="not of type"):
        validator.validate(
            "make_mesh",
            {
                "character_id": "hiyori",
                "density": "high",
            },
        )


def test_number_outside_range_is_rejected():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="maximum"):
        validator.validate(
            "make_mesh",
            {
                "character_id": "hiyori",
                "density": 101,
            },
        )


def test_additional_property_is_rejected():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="Additional properties"):
        validator.validate(
            "make_mesh",
            {
                "character_id": "hiyori",
                "density": 50,
                "unexpected": True,
            },
        )


def test_nested_array_item_type_is_checked():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="not of type"):
        validator.validate(
            "make_mesh",
            {
                "character_id": "hiyori",
                "density": 50,
                "points": [1, "invalid", 3],
            },
        )


def test_arguments_must_be_mapping():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="JSON object"):
        validator.validate("make_mesh", "invalid")


def test_invalid_json_value_is_rejected():
    validator = ToolValidator(make_retrieval())

    with pytest.raises(ToolValidationError, match="JSON-compatible"):
        validator.validate(
            "make_mesh",
            {
                "character_id": "hiyori",
                "density": 50,
                "points": [float("nan")],
            },
        )


def test_invalid_schema_is_rejected_at_initialization():
    retrieval = {
        "selected": [
            {
                "name": "broken_tool",
                "description": "Invalid schema.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "not-a-real-json-schema-type",
                        }
                    },
                },
            }
        ]
    }

    with pytest.raises(ToolValidationError, match="invalid JSON Schema"):
        ToolValidator(retrieval)


def test_non_object_root_schema_is_rejected():
    retrieval = {
        "selected": [
            {
                "name": "invalid_root",
                "description": "Invalid root.",
                "inputSchema": {
                    "type": "string",
                },
            }
        ]
    }

    with pytest.raises(ToolValidationError, match="root type"):
        ToolValidator(retrieval)


def test_duplicate_allowlist_names_are_rejected():
    retrieval = make_retrieval()
    retrieval["selected"].append(retrieval["selected"][0])

    with pytest.raises(ToolValidationError, match="Duplicate"):
        ToolValidator(retrieval)


def test_empty_allowlist_is_rejected():
    with pytest.raises(ToolValidationError, match="non-empty"):
        ToolValidator({"selected": []})


def test_allowed_names_are_exposed():
    validator = ToolValidator(make_retrieval())

    assert validator.allowed_tool_names == (
        "make_mesh",
        "inspect_project",
    )