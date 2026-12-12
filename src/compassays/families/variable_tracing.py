"""Variable tracing with an explicit SSA dependency graph.

Program IR (JSON)::

    {"statements": [
        {"var": "x", "expr": {"op": "const", "c": 3}},
        {"var": "y", "expr": {"op": "add", "src": "x", "c": 4}},     # y = x + 4
        {"var": "x", "expr": {"op": "sub", "src": "y", "c": 5}},     # x = y - 5
        {"var": "z", "expr": {"op": "sum", "a": "x", "b": "y"}},     # z = x + y
        {"var": "w", "expr": {"op": "copy", "src": "z"}}],           # w = z
     "query": {"var": "x"}}

Every intermediate value lies in 0..9, so every answer is one digit. All
operations are injective in each argument (copy, +c, -c, a+b), so a statement
structurally upstream of a variable always changes that variable's value when
it changes: :func:`downstream` (graph reachability) and :func:`counterfactual`
(re-execution with a perturbed value) agree exactly. ``tests`` assert this.

Difficulty: ``chain_depth`` (operations between the root constant and the
answer), ``n_distractors`` (statements outside the query's cone; with
``distractor_reads_chain`` they read chain values, giving variables that are
downstream of a chain statement but not of the query), ``reuse`` and
``self_update`` (reassignment/shadowing of names), ``ops`` and ``sum_prob``.

Minimal-pair axes: ``constant`` (one constant in the chain changes; the edit
step is controllable for temporal-specificity designs) and ``source`` (one
chain statement reads a different, single-letter variable).
"""
from __future__ import annotations

import copy as _copy

from ..render import Assembled, Line, Script, assemble
from ..rng import DetRNG
from ..templates import TRACE_NAMES, Template, draw_template

name = "variable_tracing"
formats = {"python": ("comment", "doctest", "chat"), "javascript": ("comment", "chat")}

defaults = {
    "chain_depth": 3,
    "ops": ["copy", "add", "sub"],
    "sum_prob": [0, 1],             # exact probability as [num, den]
    "n_distractors": 2,
    "distractor_reads_chain": [1, 2],
    "reuse": [1, 2],
    "self_update": [1, 2],
    "axis": "constant",             # constant | source
    "edit_step": None,              # chain step whose constant is edited (constant axis); None: random
}


def factors(params: dict) -> dict[str, list]:
    return {"answer_a": list(range(10))}


# ----------------------------------------------------------- interpreter ----

def _eval(expr: dict, env: dict[str, int]) -> int:
    op = expr["op"]
    if op == "const":
        return expr["c"]
    if op == "copy":
        return env[expr["src"]]
    if op == "add":
        return env[expr["src"]] + expr["c"]
    if op == "sub":
        return env[expr["src"]] - expr["c"]
    if op == "sum":
        return env[expr["a"]] + env[expr["b"]]
    raise ValueError(op)


def _reads(expr: dict) -> list[str]:
    op = expr["op"]
    if op == "const":
        return []
    if op == "sum":
        return [expr["a"], expr["b"]]
    return [expr["src"]]


def run(program: dict, override: dict[int, int] | None = None, check_range: bool = True):
    """Execute; return (values per statement, deps per statement, final env).

    ``override`` maps a statement index to a value delta, for counterfactuals.
    """
    env: dict[str, int] = {}
    last_def: dict[str, int] = {}
    values, deps = [], []
    for i, st in enumerate(program["statements"]):
        reads = _reads(st["expr"])
        for r in reads:
            if r not in env:
                raise ValueError(f"statement {i} reads unbound {r}")
        v = _eval(st["expr"], env)
        if override and i in override:
            v += override[i]
        if check_range and not 0 <= v <= 9:
            raise ValueError(f"statement {i} value {v} outside 0..9")
        deps.append(sorted({last_def[r] for r in reads}))
        env[st["var"]] = v
        last_def[st["var"]] = i
        values.append(v)
    return values, deps, env, last_def


def interpret(program: dict) -> int:
    _, _, env, _ = run(program)
    return env[program["query"]["var"]]


def candidates(program: dict) -> list:
    return list(range(10))


def _descendants(deps: list[list[int]], k: int) -> set[int]:
    out = {k}
    for i in range(k + 1, len(deps)):
        if any(d in out for d in deps[i]):
            out.add(i)
    return out


def _ancestors(deps: list[list[int]], k: int) -> set[int]:
    out, stack = set(), [k]
    while stack:
        i = stack.pop()
        if i in out:
            continue
        out.add(i)
        stack.extend(deps[i])
    return out


def downstream(program: dict, k: int) -> dict:
    """Structural effect of statement k on the final variables."""
    _, deps, env, last_def = run(program)
    desc = _descendants(deps, k)
    affected = sorted(v for v, d in last_def.items() if d in desc)
    return {"stmt": k, "descendants": sorted(desc),
            "final_affected": affected,
            "final_unaffected": sorted(v for v in last_def if v not in affected)}


def counterfactual(program: dict, k: int, delta: int = 1) -> dict:
    """Re-execute with statement k's value shifted by delta (no range check)."""
    _, _, env0, _ = run(program, check_range=False)
    _, _, env1, _ = run(program, override={k: delta}, check_range=False)
    changed = sorted(v for v in env0 if env0[v] != env1[v])
    return {"stmt": k, "delta": delta, "final_changed": changed,
            "final_unchanged": sorted(v for v in env0 if v not in changed)}


def dependency(program: dict) -> dict:
    values, deps, env, last_def = run(program)
    q = program["query"]["var"]
    qdef = last_def[q]
    n = len(values)
    return {
        "kind": "ssa",
        "nodes": [{"stmt": i, "var": st["var"], "value": values[i], "deps": deps[i]}
                  for i, st in enumerate(program["statements"])],
        "query_def": qdef,
        "query_ancestors": sorted(_ancestors(deps, qdef)),
        "query_independent": sorted(set(range(n)) - _ancestors(deps, qdef)),
        "final_vars": {v: {"def": d, "value": env[v], "ancestors": sorted(_ancestors(deps, d))}
                       for v, d in sorted(last_def.items())},
        "downstream": [downstream(program, k) for k in range(n)],
    }


# -------------------------------------------------------------- rendering ----

def _expr_text(expr: dict) -> tuple[str, dict[str, tuple[int, int]]]:
    op = expr["op"]
    if op == "const":
        t = str(expr["c"])
        return t, {"c": (0, len(t))}
    if op == "copy":
        return expr["src"], {"r0": (0, len(expr["src"]))}
    if op in ("add", "sub"):
        sign = "+" if op == "add" else "-"
        t = f"{expr['src']} {sign} {expr['c']}"
        return t, {"r0": (0, len(expr["src"])), "c": (len(t) - len(str(expr["c"])), len(t))}
    t = f"{expr['a']} + {expr['b']}"
    return t, {"r0": (0, len(expr["a"])), "r1": (len(t) - len(expr["b"]), len(t))}


def script(program: dict, template: Template, language: str) -> Script:
    hdr = template.header(language)
    lines = [Line(hdr, spans={"header": (0, len(hdr))})]
    declared: set[str] = set()
    for i, st in enumerate(program["statements"]):
        et, esp = _expr_text(st["expr"])
        if language == "python":
            prefix, suffix = f"{st['var']} = ", ""
        else:
            decl = "" if st["var"] in declared else "let "
            declared.add(st["var"])
            prefix, suffix = f"{decl}{st['var']} = ", ";"
        t = prefix + et + suffix
        spans = {f"s{i}": (0, len(t)), f"s{i}.var": (len(prefix) - len(st["var"]) - 3, len(prefix) - 3)}
        for k, (a, b) in esp.items():
            spans[f"s{i}.{k}"] = (len(prefix) + a, len(prefix) + b)
        lines.append(Line(t, spans=spans))
    v = program["query"]["var"]
    return Script(language, lines, v, {"query_var": (0, len(v))})


def assemble_item(program: dict, template: Template, language: str, fmt: str) -> Assembled:
    return assemble(script(program, template, language), fmt,
                    template.instruction(language) if fmt == "chat" else None)


# -------------------------------------------------------------- generation ----

class _Retry(Exception):
    pass


def _frac(rng: DetRNG, f) -> bool:
    return rng.bernoulli(f[0], f[1])


def generate_pair(rng: DetRNG, split: str, params: dict, cell: dict):
    for attempt in range(500):
        try:
            return _generate(rng.child("attempt", attempt), split, params, cell)
        except _Retry:
            continue
    raise RuntimeError("variable_tracing: could not satisfy constraints")


def _chain_op(rng: DetRNG, v: int, ops: list[str]) -> tuple[str, int | None]:
    feasible = [o for o in ops if o == "copy" or (o == "add" and v < 9) or (o == "sub" and v > 0)]
    op = rng.choice(feasible)
    if op == "copy":
        return op, None
    if op == "add":
        return op, rng.randint(1, 9 - v)
    return op, rng.randint(1, v)


def _generate(rng: DetRNG, split: str, p: dict, cell: dict):
    D = p["chain_depth"]
    pool = TRACE_NAMES[split]
    tmpl = draw_template(rng.child("template"), split, pool, len(pool))
    names = list(tmpl.names)

    # SSA nodes: dict(kind, expr over node ids, value)
    nodes: list[dict] = []

    def add(kind, expr, value, after=None):
        nodes.append({"kind": kind, "expr": expr, "value": value, "id": len(nodes)})
        return len(nodes) - 1

    v0 = rng.randint(0, 9)
    chain = [add("chain", {"op": "const", "c": v0}, v0)]
    for _ in range(D):
        prev = chain[-1]
        pv = nodes[prev]["value"]
        if _frac(rng, p["sum_prob"]) and pv < 9:
            sv = rng.randint(0, 9 - pv)
            side = add("side", {"op": "const", "c": sv}, sv)
            chain.append(add("chain", {"op": "sum", "a": prev, "b": side}, pv + sv))
            continue
        op, c = _chain_op(rng, pv, p["ops"])
        if op == "copy":
            chain.append(add("chain", {"op": "copy", "src": prev}, pv))
        else:
            chain.append(add("chain", {"op": op, "src": prev, "c": c}, pv + c if op == "add" else pv - c))
    for _ in range(p["n_distractors"]):
        if _frac(rng, p["distractor_reads_chain"]):
            src = rng.choice(chain)
        else:
            others = [n["id"] for n in nodes if n["kind"] != "chain"]
            src = rng.choice(others) if others and rng.bernoulli(1, 2) else None
        if src is None:
            c = rng.randint(0, 9)
            add("distractor", {"op": "const", "c": c}, c)
        else:
            sv = nodes[src]["value"]
            op, c = _chain_op(rng, sv, p["ops"])
            if op == "copy":
                add("distractor", {"op": "copy", "src": src}, sv)
            else:
                add("distractor", {"op": op, "src": src, "c": c}, sv + c if op == "add" else sv - c)

    def reads(e):
        return [] if e["op"] == "const" else ([e["a"], e["b"]] if e["op"] == "sum" else [e["src"]])

    # random topological order (chain order is implied by its dependencies)
    placed: list[int] = []
    remaining = set(range(len(nodes)))
    while remaining:
        ready = sorted(i for i in remaining if all(r in placed for r in reads(nodes[i]["expr"])))
        pick = rng.choice(ready)
        placed.append(pick)
        remaining.discard(pick)
    pos = {nid: k for k, nid in enumerate(placed)}
    last_use = {nid: pos[nid] for nid in placed}
    for nid in placed:
        for r in reads(nodes[nid]["expr"]):
            last_use[r] = max(last_use[r], pos[nid])
    last_use[chain[-1]] = len(placed) + 1  # live until the query

    # name allocation with liveness
    holder: dict[str, int] = {}   # name -> node currently held
    node_name: dict[int, str] = {}
    unused = list(names)
    for k, nid in enumerate(placed):
        e = nodes[nid]["expr"]
        dead = sorted(nm for nm, h in holder.items() if last_use[h] <= k)
        if e["op"] == "copy":
            dead = [nm for nm in dead if nm != node_name[e["src"]]]
        srcs_dying = [node_name[r] for r in reads(e) if last_use[r] == k]
        # self-update (x = x + 2) only for arithmetic: "x = x" would be a no-op statement
        if srcs_dying and e["op"] != "copy" and _frac(rng, p["self_update"]):
            nm = rng.choice(srcs_dying)
        elif dead and (_frac(rng, p["reuse"]) or not unused):
            nm = rng.choice(dead)
        elif unused:
            nm = unused.pop(rng.below(len(unused)))
        else:
            raise _Retry()
        holder[nm] = nid
        node_name[nid] = nm

    def to_expr(e):
        e = dict(e)
        for key in ("src", "a", "b"):
            if key in e:
                e[key] = node_name[e[key]]
        return e

    statements = [{"var": node_name[nid], "expr": to_expr(nodes[nid]["expr"])} for nid in placed]
    prog_a = {"statements": statements, "query": {"var": node_name[chain[-1]]}}
    if interpret(prog_a) != nodes[chain[-1]]["value"]:
        raise AssertionError("SSA construction disagrees with the interpreter")
    if interpret(prog_a) != cell["answer_a"]:
        raise _Retry()
    chain_stmts = [pos[c] for c in chain]

    prog_b, edit = _pair(rng, prog_a, chain_stmts, p)
    if prog_b is None:
        raise _Retry()
    meta = {"axis": p["axis"], "edit": edit, "chain_stmts": chain_stmts,
            "roles": {"chain": chain_stmts, "query_def": chain_stmts[-1]}}
    return prog_a, prog_b, meta, tmpl


def _valid(prog) -> bool:
    try:
        run(prog)
        return True
    except ValueError:
        return False


def _pair(rng: DetRNG, prog: dict, chain_stmts: list[int], p: dict):
    ans = interpret(prog)
    sts = prog["statements"]
    if p["axis"] == "constant":
        steps = [k for k, si in enumerate(chain_stmts) if "c" in sts[si]["expr"]]
        if p.get("edit_step") is not None:
            steps = [k for k in steps if k == p["edit_step"]]
        if not steps:
            return None, None
        k = rng.choice(steps)
        si = chain_stmts[k]
        e = sts[si]["expr"]
        lo = 0 if e["op"] == "const" else 1
        opts = [c for c in range(lo, 10) if c != e["c"]]
        rng.shuffle(opts)
        for c in opts:
            pb = _copy.deepcopy(prog)
            pb["statements"][si]["expr"]["c"] = c
            if _valid(pb) and interpret(pb) != ans:
                return pb, {"what": "constant", "stmt": si, "chain_step": k, "a": e["c"], "b": c}
        return None, None
    if p["axis"] == "source":
        values, _, _, _ = run(prog)
        steps = [k for k, si in enumerate(chain_stmts) if k > 0 and sts[si]["expr"]["op"] in ("copy", "add", "sub")]
        rng.shuffle(steps)
        for k in steps:
            si = chain_stmts[k]
            old = sts[si]["expr"]["src"]
            env: dict[str, int] = {}
            for j in range(si):
                env[sts[j]["var"]] = values[j]
            alts = sorted(v for v in env if v != old and env[v] != env[old])
            rng.shuffle(alts)
            for alt in alts:
                pb = _copy.deepcopy(prog)
                pb["statements"][si]["expr"]["src"] = alt
                if _valid(pb) and interpret(pb) != ans:
                    return pb, {"what": "source", "stmt": si, "chain_step": k, "a": old, "b": alt}
        return None, None
    raise ValueError(p["axis"])
