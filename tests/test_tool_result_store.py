import json

import pytest

from rigby2d_agent.tool_result_store import (
    ToolResultStore,
    ToolResultStoreError,
)


def test_put_get_and_manifest_round_trip(tmp_path):
    store = ToolResultStore(tmp_path)
    original = {
        "structuredContent": {
            "bones": [{"name": "root"}, {"name": "arm"}],
            "slots": [{"name": "body"}],
        },
        "isError": False,
    }

    manifest = store.put(
        task_id="task-001",
        step_id="inspect",
        tool_call_id="call_001",
        tool_name="describe_rig",
        result=original,
    )

    assert store.get("task-001", manifest["artifact_id"]) == original
    assert manifest["tool_name"] == "describe_rig"
    assert manifest["size_bytes"] > 0
    assert len(manifest["sha256"]) == 64


def test_read_supports_field_paths_and_array_pagination(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-001",
        step_id="inspect",
        tool_call_id="call_001",
        tool_name="describe_rig",
        result={
            "structuredContent": {
                "bones": [{"name": "root"}, {"name": "arm"}, {"name": "hand"}]
            }
        },
    )

    page = store.read(
        "task-001",
        manifest["artifact_id"],
        path="structuredContent.bones",
        offset=1,
        limit=1,
    )

    assert page["total"] == 3
    assert page["items"] == [{"name": "arm"}]


def test_manifest_does_not_return_full_result(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-001",
        step_id="inspect",
        tool_call_id="call_001",
        tool_name="inspect_project",
        result={"large": ["x"] * 100},
    )

    loaded = store.manifest("task-001", manifest["artifact_id"])
    assert "result" not in loaded
    assert loaded["top_level_keys"] == ["large"]


def test_corrupted_artifact_is_rejected(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-001",
        step_id="inspect",
        tool_call_id="call_001",
        tool_name="inspect_project",
        result={"ok": True},
    )
    path = tmp_path / "task-001" / f'{manifest["artifact_id"]}.json'
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["result"]["ok"] = False
    path.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(ToolResultStoreError, match="SHA-256"):
        store.get("task-001", manifest["artifact_id"])


def test_invalid_ids_and_missing_paths_are_rejected(tmp_path):
    store = ToolResultStore(tmp_path)

    with pytest.raises(ToolResultStoreError):
        store.put(
            task_id="../outside",
            step_id="inspect",
            tool_call_id="call_001",
            tool_name="inspect_project",
            result={"ok": True},
        )

    manifest = store.put(
        task_id="task-001",
        step_id="inspect",
        tool_call_id="call_001",
        tool_name="inspect_project",
        result={"ok": True},
    )

    with pytest.raises(ToolResultStoreError, match="not found"):
        store.read("task-001", manifest["artifact_id"], path="missing")


def test_same_call_is_idempotent_but_conflicting_result_is_rejected(tmp_path):
    store = ToolResultStore(tmp_path)
    kwargs = {
        "task_id": "task-001",
        "step_id": "inspect",
        "tool_call_id": "call_001",
        "tool_name": "inspect_project",
    }

    first = store.put(**kwargs, result={"ok": True})
    second = store.put(**kwargs, result={"ok": True})
    assert first["artifact_id"] == second["artifact_id"]

    with pytest.raises(ToolResultStoreError, match="conflicting retry"):
        store.put(**kwargs, result={"ok": False})

def test_read_pagination_handles_end_and_beyond_end_offsets(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-page", step_id="inspect",
        tool_call_id="call-page", tool_name="describe_rig",
        result={"bones": [{"id": 1}, {"id": 2}, {"id": 3}]},
    )
    end_page = store.read(
        "task-page", manifest["artifact_id"],
        path="bones", offset=3, limit=2,
    )
    beyond_page = store.read(
        "task-page", manifest["artifact_id"],
        path="bones", offset=20, limit=2,
    )
    assert end_page["total"] == 3
    assert end_page["items"] == []
    assert beyond_page["items"] == []


@pytest.mark.parametrize(
    ("offset", "limit"),
    [(-1, 10), (True, 10), (1.5, 10), (0, 0), (0, 501), (0, True)],
)
def test_read_rejects_invalid_pagination_arguments(tmp_path, offset, limit):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-limits", step_id="inspect",
        tool_call_id="call-limits", tool_name="inspect_project",
        result={"items": [1, 2]},
    )
    with pytest.raises(ToolResultStoreError):
        store.read(
            "task-limits", manifest["artifact_id"],
            path="items", offset=offset, limit=limit,
        )


def test_read_returns_nested_scalar_and_rejects_scalar_offset(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-scalar", step_id="inspect",
        tool_call_id="call-scalar", tool_name="inspect_project",
        result={"structuredContent": {"bones_count": 36}},
    )
    value = store.read(
        "task-scalar", manifest["artifact_id"],
        path="structuredContent.bones_count",
    )
    assert value["value"] == 36

    with pytest.raises(ToolResultStoreError, match="only valid for list"):
        store.read(
            "task-scalar", manifest["artifact_id"],
            path="structuredContent.bones_count", offset=1,
        )

    with pytest.raises(ToolResultStoreError, match="Field path"):
        store.read(
            "task-scalar", manifest["artifact_id"],
            path="structuredContent..bones_count",
        )


def test_artifacts_are_isolated_by_task_id(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-owner", step_id="inspect",
        tool_call_id="call-owner", tool_name="inspect_project",
        result={"private_result": True},
    )
    with pytest.raises(ToolResultStoreError, match="does not exist"):
        store.get("task-other", manifest["artifact_id"])


def test_size_tampering_is_rejected_even_when_result_hash_matches(tmp_path):
    import json

    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-size", step_id="inspect",
        tool_call_id="call-size", tool_name="inspect_project",
        result={"valid": True},
    )
    artifact = tmp_path / "task-size" / (manifest["artifact_id"] + ".json")
    envelope = json.loads(artifact.read_text(encoding="utf-8"))
    envelope["size_bytes"] += 1
    artifact.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(ToolResultStoreError, match="size"):
        store.get("task-size", manifest["artifact_id"])


def test_task_metadata_tampering_is_rejected(tmp_path):
    import json

    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="task-metadata", step_id="inspect",
        tool_call_id="call-metadata", tool_name="inspect_project",
        result={"valid": True},
    )
    artifact = tmp_path / "task-metadata" / (manifest["artifact_id"] + ".json")
    envelope = json.loads(artifact.read_text(encoding="utf-8"))
    envelope["task_id"] = "task-forged"
    artifact.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(ToolResultStoreError, match="task_id mismatch"):
        store.get("task-metadata", manifest["artifact_id"])
