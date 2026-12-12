"""Executable cross-checks of the reference oracles.

Each family's interpreter is an independent reference oracle over the IR.
This module checks it against the real language runtimes by executing the
*rendered* programs:

* Python, ``comment`` format: the exact raw prompt plus the answer is run as a
  script; its stdout must equal the answer text.
* Python, ``doctest`` format: the exact transcript plus the expected output
  line is run through ``doctest``; it must pass.
* Python/JavaScript ``chat`` format: the fenced program is run; stdout must
  equal the answer text.
* JavaScript ``comment`` format: run with Node's ``vm`` module.
* Bracket closure: the completed expression must compile, and each wrong
  closer must not (``compile`` in Python, ``vm.Script`` in Node).
* Induction: an independent text-level oracle (successor of the current word's
  first occurrence in the prompt words).

Only programs rendered here from the package's own IR are executed, in
isolated subprocesses (``python -I -S``, empty environment, temporary working
directory, time limit). This module takes :class:`Item` objects, never strings:
model outputs are compared as text or token IDs and are never executed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile

from .families import get
from .families.bracket_closure import remaining_closers
from .item import Item
from .render import display, value_from_key

_PY_HARNESS = r'''
import contextlib, doctest, io, json, sys
jobs = json.load(sys.stdin)
out = []
for j in jobs:
    buf = io.StringIO()
    try:
        if j["mode"] == "script":
            with contextlib.redirect_stdout(buf):
                exec(compile(j["code"], "<assay>", "exec"), {"__builtins__": __builtins__, "__name__": "assay"})
            out.append({"ok": True, "stdout": buf.getvalue()})
        elif j["mode"] == "doctest":
            parser = doctest.DocTestParser()
            test = parser.get_doctest(j["code"], {}, "assay", None, 0)
            runner = doctest.DocTestRunner(verbose=False)
            with contextlib.redirect_stdout(buf):
                res = runner.run(test)
            out.append({"ok": res.failed == 0 and res.attempted > 0, "stdout": buf.getvalue(),
                        "attempted": res.attempted, "failed": res.failed})
        elif j["mode"] == "compile":
            try:
                compile(j["code"], "<assay>", "exec")
                out.append({"ok": True, "compiles": True})
            except SyntaxError:
                out.append({"ok": True, "compiles": False})
    except Exception as e:
        out.append({"ok": False, "error": repr(e), "stdout": buf.getvalue()})
json.dump(out, sys.stdout)
'''

_JS_HARNESS = r'''
const vm = require("vm");
let data = "";
process.stdin.on("data", c => data += c);
process.stdin.on("end", () => {
  const jobs = JSON.parse(data);
  const out = [];
  for (const j of jobs) {
    if (j.mode === "compile") {
      try { new vm.Script(j.code); out.push({ok: true, compiles: true}); }
      catch (e) { out.push({ok: true, compiles: !(e instanceof SyntaxError)}); }
      continue;
    }
    const lines = [];
    const sandbox = {console: {log: (...a) => lines.push(a.map(String).join(" "))}};
    try {
      vm.runInNewContext(j.code, sandbox, {timeout: 5000});
      out.push({ok: true, stdout: lines.map(l => l + "\n").join("")});
    } catch (e) {
      out.push({ok: false, error: String(e)});
    }
  }
  process.stdout.write(JSON.stringify(out));
});
'''


def _run(cmd: list[str], jobs: list[dict], timeout: int = 300) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run(cmd, input=json.dumps(jobs), capture_output=True, text=True,
                           cwd=tmp, env={"PATH": "/usr/bin:/bin"}, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} harness failed: {p.stderr[-2000:]}")
    res = json.loads(p.stdout)
    if len(res) != len(jobs):
        raise RuntimeError("harness returned a different number of results")
    return res


def node_binary() -> str | None:
    return shutil.which("node") or shutil.which("nodejs")


def _jobs_for(item: Item) -> list[tuple[str, dict, object]]:
    """(language, job, expected) triples rendered from the item's own IR."""
    fam = get(item.family)
    v = value_from_key(item.answer["value_key"])
    jobs = []
    if item.family == "induction":
        return jobs
    if item.family == "bracket_closure":
        remaining = remaining_closers(item.program)
        for lang in fam.formats:
            text = fam.assemble_item(item.program, item.tmpl, lang, "plain").text
            jobs.append((lang, {"mode": "compile", "code": text + "".join(remaining) + "\n"}, True))
            for wrong in sorted(set(")]}") - {v}):
                jobs.append((lang, {"mode": "compile", "code": text + wrong + "".join(remaining[1:]) + "\n"}, False))
        return jobs
    for lang, fmts in fam.formats.items():
        for fmt in fmts:
            asm = fam.assemble_item(item.program, item.tmpl, lang, fmt)
            if fmt == "comment":
                ans = display(v, lang, fmt)
                jobs.append((lang, {"mode": "script", "code": asm.text + asm.separator + ans + "\n"}, ans + "\n"))
            elif fmt == "doctest":
                ans = display(v, lang, fmt)
                jobs.append((lang, {"mode": "doctest", "code": asm.text + ans + "\n"}, True))
            elif fmt == "chat":
                fence = "```" + lang + "\n"
                code = asm.text.split(fence, 1)[1].rsplit("\n```", 1)[0] + "\n"
                ans = display(v, lang, "comment")
                jobs.append((lang, {"mode": "script", "code": code}, ans + "\n"))
    return jobs


def _induction_text_oracle(item: Item) -> str:
    fam = get("induction")
    words = fam.assemble_item(item.program, item.tmpl, "text", "plain").text.split(" ")
    cur = words[-1]
    first = words.index(cur)
    if words.count(cur) != 2 or first == len(words) - 1:
        raise AssertionError("induction prompt does not repeat the cue word exactly once")
    return words[first + 1]


def verify(items: list[Item], use_node: bool = True) -> dict:
    """Run every executable check; return counts and failures."""
    failures: list[dict] = []
    py_jobs, py_meta, js_jobs, js_meta = [], [], [], []
    n_checks = 0
    for it in items:
        fam = get(it.family)
        # the reference interpreter must reproduce the recorded answer
        from .render import value_key
        if value_key(fam.interpret(it.program)) != it.answer["value_key"]:
            failures.append({"item": it.item_id, "check": "interpreter", "detail": "answer mismatch"})
        n_checks += 1
        if it.family == "induction":
            n_checks += 1
            if "str:" + _induction_text_oracle(it) != it.answer["value_key"]:
                failures.append({"item": it.item_id, "check": "induction_text_oracle"})
        for lang, job, expected in _jobs_for(it):
            if lang == "python":
                py_jobs.append(job)
                py_meta.append((it.item_id, job["mode"], expected))
            elif use_node:
                js_jobs.append(job)
                js_meta.append((it.item_id, job["mode"], expected))
    results = []
    if py_jobs:
        results += list(zip(py_meta, _run([sys.executable, "-I", "-S", "-c", _PY_HARNESS], py_jobs), ["python"] * len(py_jobs)))
    skipped_js = 0
    if js_jobs:
        node = node_binary()
        if node is None:
            skipped_js = len(js_jobs)
        else:
            results += list(zip(js_meta, _run([node, "-e", _JS_HARNESS], js_jobs), ["javascript"] * len(js_jobs)))
    for (item_id, mode, expected), r, lang in results:
        n_checks += 1
        if mode == "compile":
            ok = r.get("ok") and r.get("compiles") == expected
        elif mode == "doctest":
            ok = bool(r.get("ok"))
        else:
            ok = r.get("ok") and r.get("stdout") == expected
        if not ok:
            failures.append({"item": item_id, "check": f"{lang}:{mode}", "expected": expected, "got": r})
    return {"n_items": len(items), "n_checks": n_checks, "n_failures": len(failures),
            "failures": failures[:50], "javascript_skipped": skipped_js}
