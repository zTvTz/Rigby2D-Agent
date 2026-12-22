from pathlib import Path
import ast
import sys

ROOT = Path(__file__).resolve().parent

TARGETS = {
    "src/rigby2d_agent/task_state.py": {
        "TaskStateStore": {
            "__init__", "load", "save", "transition_task",
            "transition_step", "apply_replan", "_write_atomic",
            "_lock_for",
        },
    },
    "src/rigby2d_agent/tool_execution_loop.py": {
        "ToolExecutionLoop": {"__init__", "run"},
    },
    "src/rigby2d_agent/execution_controller.py": {
        "ExecutionReport": {"__init__", "to_dict"},
        "ExecutionController": {"__init__", "_make_loop", "run"},
    },
}

TEST_FILES = [
    "tests/test_task_state.py",
    "tests/test_tool_execution_loop.py",
    "tests/test_execution_controller.py",
]

def dump_methods(source, tree, targets):
    for class_name, methods in targets.items():
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                print(f"\n--- CLASS {class_name}: lines {node.lineno}-{node.end_lineno} ---")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name in methods:
                            print(f"\n--- METHOD {item.name}: lines {item.lineno}-{item.end_lineno} ---")
                            print(ast.get_source_segment(source, item))

def main():
    print("=" * 100)
    print("V2.4.2 STATE PERSISTENCE IMPLEMENTATION AUDIT")
    print("READ ONLY")
    print("=" * 100)

    for relative, targets in TARGETS.items():
        path = ROOT / relative
        print(f"\n\n{'#' * 100}\nFILE: {relative}")

        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)

        print("\n--- MODULE IMPORTS ---")
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                print(ast.get_source_segment(source, node))

        dump_methods(source, tree, targets)

    for relative in TEST_FILES:
        path = ROOT / relative
        print(f"\n\n{'#' * 100}\nTEST FILE: {relative}")

        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                print(f"\nTEST CLASS {node.name}: lines {node.lineno}-{node.end_lineno}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        print(f"  {item.name}: lines {item.lineno}-{item.end_lineno}")

    print("\n\nAUDIT COMPLETE")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"AUDIT ERROR: {type(exc).__name__}: {exc}")
        sys.exit(1)
