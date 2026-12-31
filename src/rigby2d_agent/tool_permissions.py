"""Trusted local permission policy for registered Rigby2D MCP tools."""

READ_ONLY_TOOL_NAMES = frozenset({
    "inspect_project",
    "describe_rig",
    "describe_animation",
    "sample_pose",
    "validate_project",
    "detect_parts",
    "map_bones",
    "world_to_local",
    "lint_animations",
    "lint_state_machines",
})

MUTATING_TOOL_NAMES = frozenset({
    "convert_project",
    "export_defold_model",
    "export_sprite_sheet",
    "add_bone",
    "set_bone_setup",
    "add_animation",
    "set_bone_key",
    "delete_bone_key",
    "set_attachment_key",
    "set_event_key",
    "add_constraint",
    "set_constraint",
    "delete_constraint",
    "set_constraint_key",
    "set_ik_target_key",
    "add_skin",
    "delete_skin",
    "duplicate_attachment",
    "make_mesh",
    "auto_weight",
    "set_weights",
    "smooth_weights",
    "bake_physics",
    "add_turn",
    "set_turn",
    "set_turn_key",
    "shape_turn_side",
    "delete_turn",
    "add_slot_group",
    "set_slot_group",
    "delete_slot_group",
    "batch_edit",
    "set_workspace",
    "set_output",
    "save_pose",
    "apply_pose",
    "delete_pose",
    "add_face_control",
    "set_face_control",
    "delete_face_control",
    "add_audio_track",
    "set_audio_track",
    "remove_audio_track",
    "lip_sync",
    "rename_bone",
    "rename_animation",
    "delete_animation",
    "set_slot",
    "set_film_effects",
    "set_layer_effects",
    "set_emitter",
    "autorig",
    "import_aseprite",
    "retarget_animation",
    "add_actor",
    "add_clip",
    "remove_clip",
    "set_actor",
    "set_layer_depth",
    "run_script",
})


def is_read_only_tool(name: object) -> bool:
    """Return whether a name is explicitly trusted as read-only."""
    return isinstance(name, str) and name in READ_ONLY_TOOL_NAMES


def is_tool_permitted(
    name: object,
    *,
    allow_project_edits: bool,
    allow_destructive_actions: bool,
) -> bool:
    """Authorize only names in the local inventory, never remote annotations."""
    if is_read_only_tool(name):
        return True

    if not isinstance(name, str) or name not in MUTATING_TOOL_NAMES:
        return False

    return allow_project_edits and allow_destructive_actions
