"""Only package-rendered programs are ever executed; model output never is."""
import ast
import inspect
from pathlib import Path

import compassays
from compassays import oracle_exec

PKG = Path(compassays.__file__).parent


def test_no_exec_or_eval_outside_the_oracle_harness():
    for p in PKG.rglob("*.py"):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("exec", "eval"):
                raise AssertionError(f"{p}: direct {node.func.id}() call")


def test_executor_public_api_takes_items():
    sig = inspect.signature(oracle_exec.verify)
    assert list(sig.parameters)[0] == "items"
    assert "Item" in str(sig.parameters["items"].annotation)
    public = [n for n in dir(oracle_exec) if not n.startswith("_") and callable(getattr(oracle_exec, n))]
    assert "verify" in public
    # the harness subprocess is only fed jobs built by _jobs_for from an Item's IR
    src = inspect.getsource(oracle_exec.verify)
    assert "_jobs_for(it)" in src
