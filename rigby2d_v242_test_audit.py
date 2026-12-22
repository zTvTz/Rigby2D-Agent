from pathlib import Path
import ast
import sys

ROOT = Path(__file__).resolve().parent

FILES = [
    "src/rigby2d_agent/task_state.py",
    "tests/test_task_state.py",
    "tests/test_tool_execution_loop.py",
    "tests/test_execution_controller.py",
]

for relative in FILES:
    path = ROOT / relative
    print("\n" + "=" * 100)
    print("FILE:", relative)

    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            print(
                f"\n--- MODULE FUNCTION {node.name}: "
                f"lines {node.lineno}-{node.end_lineno} ---"
            )
            if relative.endswith("task_state.py") and node.name == "_lock_for":
                print(ast.get_source_segment(source, node))
            elif relative.startswith("tests/"):
                print(ast.get_source_segment(source, node))

        elif isinstance(node, ast.ClassDef) and relative.startswith("tests/"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    print(
                        f"TEST METHOD {node.name}.{item.name}: "
                        f"lines {item.lineno}-{item.end_lineno}"
                    )

print("\nSUPPLEMENTARY AUDIT COMPLETE")
