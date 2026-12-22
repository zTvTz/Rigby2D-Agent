from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parent

targets = [
    "src/rigby2d_agent/task_state.py",
    "tests/test_execution_controller.py",
    "tests/test_tool_execution_loop.py",
]

for relative in targets:
    path = ROOT / relative
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    print("\n" + "=" * 100)
    print("FILE:", relative)

    if relative.endswith("task_state.py"):
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                print(ast.get_source_segment(source, node))

            if isinstance(node, ast.ClassDef) and node.name == "TaskState":
                print("\n--- TASKSTATE ---")
                print(ast.get_source_segment(source, node))

    else:
        print("--- MODULE HELPERS ---")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("test_"):
                    print(ast.get_source_segment(source, node))

print("\nFINAL AUDIT COMPLETE")
