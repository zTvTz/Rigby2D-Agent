from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parent

TARGETS = {
    "src/rigby2d_agent/task_state.py": {
        "classes": {"TaskStateStore"},
        "methods": {"create", "_path"},
    },
    "src/rigby2d_agent/execution_controller.py": {
        "classes": {"ExecutionController", "ExecutionReport"},
        "methods": set(),
    },
    "src/rigby2d_agent/tool_execution_loop.py": {
        "classes": {"ToolExecutionLoop", "ToolExecutionResult"},
        "methods": set(),
    },
}

for relative, target in TARGETS.items():
    path = ROOT / relative
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    print("\n" + "=" * 100)
    print("FILE:", relative)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in target["methods"]:
                print(ast.get_source_segment(source, node))

        elif isinstance(node, ast.ClassDef):
            if node.name in target["classes"]:
                print(
                    f"\n--- CLASS {node.name}: "
                    f"lines {node.lineno}-{node.end_lineno} ---"
                )
                print(ast.get_source_segment(source, node))

print("\nSOURCE EXTRACTION COMPLETE")
