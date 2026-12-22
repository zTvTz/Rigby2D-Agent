from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parent

TARGETS = [
    "tests/test_execution_controller.py",
    "tests/test_tool_execution_loop.py",
]

for relative in TARGETS:
    path = ROOT / relative
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    print("\n" + "=" * 100)
    print("FILE:", relative)
    print("--- IMPORTS ---")

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            print(ast.get_source_segment(source, node))

    print("--- TEST FUNCTIONS ---")

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                print(ast.get_source_segment(source, node))

        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("test_"):
                        print(ast.get_source_segment(source, item))

print("\n" + "=" * 100)
print("TASK STATE LOCK IMPLEMENTATION")

state_path = ROOT / "src/rigby2d_agent/task_state.py"
state_source = state_path.read_text(encoding="utf-8-sig")
state_tree = ast.parse(state_source)

for node in state_tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.name == "_lock_for":
            print(ast.get_source_segment(state_source, node))

print("\nCOMPATIBILITY AUDIT COMPLETE")
