from pathlib import Path
import ast
import sys

ROOT = Path(__file__).resolve().parent

FILES = {
    "task_state": ROOT / "src/rigby2d_agent/task_state.py",
    "execution_tests": ROOT / "tests/test_execution_controller.py",
    "loop_tests": ROOT / "tests/test_tool_execution_loop.py",
    "state_tests": ROOT / "tests/test_task_state.py",
}

def read_file(path):
    if not path.exists():
        print(f"\n[MISSING] {path}")
        return None
    return path.read_text(encoding="utf-8-sig")

def show_class_methods(source, class_name, method_names):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            print(f"\n{'=' * 90}\nCLASS: {class_name}")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name in method_names:
                        print(f"\n--- {item.name} (lines {item.lineno}-{item.end_lineno}) ---")
                        print(ast.get_source_segment(source, item))

def show_matching_tests(source, keywords):
    tree = ast.parse(source)
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("test_"):
                continue
            if any(word in node.name.lower() for word in keywords):
                found += 1
                print(f"\n--- {node.name} (lines {node.lineno}-{node.end_lineno}) ---")
                print(ast.get_source_segment(source, node))
    if found == 0:
        print("No matching test methods found.")

def show_test_inventory(source):
    tree = ast.parse(source)
    print("\nTest method inventory:")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                print(f"  line {node.lineno}: {node.name}")

def main():
    print("=" * 90)
    print("RIGBY2D V2.4.2 COMPATIBILITY AUDIT")
    print("READ ONLY - NO PROJECT FILES WILL BE MODIFIED")
    print("=" * 90)

    source = read_file(FILES["task_state"])
    if source is None:
        return 2

    show_class_methods(
        source,
        "TaskState",
        {"from_dict", "to_dict"},
    )

    show_class_methods(
        source,
        "TaskStateStore",
        {"save", "transition_task", "transition_step", "apply_replan"},
    )

    audit_specs = [
        ("execution_tests", ["replan", "failure", "completed", "report", "factory", "persist"]),
        ("loop_tests", ["tool", "failure", "permission", "validation", "limit", "duplicate"]),
        ("state_tests", ["save", "transition", "replan", "integrity", "revision"]),
    ]

    for file_key, keywords in audit_specs:
        path = FILES[file_key]
        test_source = read_file(path)
        if test_source is None:
            continue

        print("\n" + "=" * 90)
        print(f"TEST FILE: {path.name}")
        show_test_inventory(test_source)

        print("\nSELECTED TEST IMPLEMENTATIONS:")
        show_matching_tests(test_source, keywords)

    print("\n" + "=" * 90)
    print("AUDIT COMPLETE")
    print("=" * 90)
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"\nAUDIT ERROR: {type(exc).__name__}: {exc}")
        sys.exit(1)
