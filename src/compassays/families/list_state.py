"""List state, including aliasing versus copying.

Program IR (JSON)::

    {"statements": [
        {"op": "create", "name": "items", "ids": ["VGZC", "KHTV"]},
        {"op": "append", "name": "items", "id": "PNR"},
        {"op": "remove", "name": "items", "id": "KHTV"},
        {"op": "alias",  "name": "crew",  "src": "items"},     # crew = items
        {"op": "copy",   "name": "crew",  "src": "items"},     # crew = items.copy()
     ],
     "query": {"kind": "member", "name": "crew", "id": "KHTV"}   # or {"kind": "len", ...}
     "copy_style": "method"}

Semantics are Python/JavaScript reference semantics: ``alias`` binds a second
name to the same list object; ``copy`` creates a new object with the same
contents; ``create`` on an existing name rebinds it to a new object (aliases
keep the old object). ``remove`` deletes the (unique) occurrence and must be
valid. Lists hold unique IDs and never exceed nine elements, so ``len`` answers
are single digits.

Minimal-pair axes (``params["axis"]``):

``binding``      ``crew = items`` vs ``crew = items.copy()``; the critical
                 operation then mutates ``items``; the query reads ``crew``.
``receiver``     the critical operation is applied to the queried list vs an
                 unrelated list (same operation text, receiver name differs).
``query_target`` identical program; the query asks about the critical ID vs
                 a control ID of opposite truth (membership only).

Every pair flips the answer. Counterbalancing factors (``critical`` operation,
role order, control category) are enumerated by the panel builder.
"""
from __future__ import annotations

import copy as _copy

from ..render import Assembled, Line, Script, assemble
from ..rng import DetRNG
from ..templates import LIST_NAMES, Template, draw_template, random_code

name = "list_state"
formats = {"python": ("comment", "doctest", "chat"), "javascript": ("comment", "chat")}
MAX_LEN = 9

defaults = {
    "query": "member",          # member | len
    "axis": "binding",          # binding | receiver | query_target
    "binding": "alias",         # direct | alias | copy (fixed binding for receiver/query_target axes)
    "alias_depth": 1,           # length of the name chain from the source to the queried name
    "n_initial": 3,
    "n_pre_ops": 1,             # operations on the source before the binding
    "n_post_ops": 1,            # noise operations on the queried name after the critical op
    "n_other_ops": 1,           # noise operations on an unrelated list
    "decoy_in_other": True,     # the critical ID also appears in the unrelated list
    "rebind_source": False,     # rebind the source name to a fresh list after the critical op
    "copy_style": "method",     # method | constructor | slice
}


def factors(params: dict) -> dict[str, list]:
    f: dict[str, list] = {"critical": ["append", "remove"], "flip": [False, True]}
    if params["axis"] == "query_target":
        f["control_mentioned"] = [False, True]
    return f


# ----------------------------------------------------------- interpreter ----

class State:
    """Reference interpreter with object identity and statement provenance."""

    def __init__(self) -> None:
        self.env: dict[str, int] = {}
        self.objs: dict[int, list[str]] = {}
        self.prov_bind: dict[str, set[int]] = {}
        self.prov_content: dict[int, set[int]] = {}
        self.direct_deps: list[list[int]] = []
        self.last_bind: dict[str, int] = {}
        self.last_content: dict[int, int] = {}
        self._next = 0
        self.mentions: dict[str, list[int]] = {}

    def _new(self, contents: list[str]) -> int:
        o = self._next
        self._next += 1
        self.objs[o] = list(contents)
        return o

    def step(self, i: int, st: dict) -> None:
        op = st["op"]
        deps: list[int] = []
        for x in st.get("ids", []) + ([st["id"]] if "id" in st else []):
            self.mentions.setdefault(x, []).append(i)
        if op == "create":
            if len(st["ids"]) > MAX_LEN or len(set(st["ids"])) != len(st["ids"]):
                raise ValueError("create: lists hold at most nine unique IDs")
            o = self._new(st["ids"])
            self.env[st["name"]] = o
            self.prov_bind[st["name"]] = {i}
            self.prov_content[o] = {i}
            self.last_content[o] = i
        elif op in ("append", "remove", "pop"):
            nm = st["name"]
            if nm not in self.env:
                raise ValueError(f"{op} on unbound name {nm}")
            o = self.env[nm]
            lst = self.objs[o]
            if op == "append":
                if st["id"] in lst or len(lst) >= MAX_LEN:
                    raise ValueError("append would duplicate an ID or exceed nine")
                lst.append(st["id"])
            elif op == "remove":
                if st["id"] not in lst:
                    raise ValueError(f"remove of absent ID {st['id']}")
                lst.remove(st["id"])
            else:
                if not lst:
                    raise ValueError("pop from empty list")
                lst.pop()
            deps = [self.last_bind.get(nm, -1), self.last_content[o]]
            self.prov_content[o] |= {i} | self.prov_bind[nm]
            self.last_content[o] = i
        elif op == "alias":
            src = st["src"]
            self.env[st["name"]] = self.env[src]
            self.prov_bind[st["name"]] = {i} | self.prov_bind[src]
            deps = [self.last_bind[src]]
        elif op == "copy":
            src = st["src"]
            so = self.env[src]
            o = self._new(self.objs[so])
            self.env[st["name"]] = o
            self.prov_bind[st["name"]] = {i}
            self.prov_content[o] = {i} | self.prov_content[so] | self.prov_bind[src]
            self.last_content[o] = i
            deps = [self.last_bind[src], self.last_content[so]]
        else:
            raise ValueError(f"unknown op {op}")
        self.last_bind[st["name"]] = i if op in ("create", "alias", "copy") else self.last_bind.get(st["name"], -1)
        self.direct_deps.append(sorted({d for d in deps if d >= 0}))

    def contents(self, nm: str) -> list[str]:
        return list(self.objs[self.env[nm]])


def run(program: dict) -> tuple[State, list[dict]]:
    s = State()
    trace = []
    for i, st in enumerate(program["statements"]):
        s.step(i, st)
        trace.append({"bindings": dict(s.env), "objects": {str(k): list(v) for k, v in s.objs.items()}})
    return s, trace


def interpret(program: dict):
    s, _ = run(program)
    q = program["query"]
    lst = s.contents(q["name"])
    if q["kind"] == "member":
        return q["id"] in lst
    if q["kind"] == "len":
        return len(lst)
    raise ValueError(q["kind"])


def candidates(program: dict) -> list:
    if program["query"]["kind"] == "member":
        return [True, False]
    return list(range(MAX_LEN + 1))


def dependency(program: dict) -> dict:
    s, trace = run(program)
    q = program["query"]
    nm = q["name"]
    o = s.env[nm]
    relevant = sorted(s.prov_bind[nm] | s.prov_content[o])
    n = len(program["statements"])
    out = {
        "kind": "statement_provenance",
        "graph": [{"stmt": i, "deps": d} for i, d in enumerate(s.direct_deps)],
        "query_object": o,
        "query_relevant": relevant,
        "query_irrelevant": [i for i in range(n) if i not in relevant],
        "aliases_of_query_object": sorted(k for k, v in s.env.items() if v == o),
        "final_contents": s.contents(nm),
        "trace": trace,
    }
    if q["kind"] == "member":
        out["query_id_mentions"] = s.mentions.get(q["id"], [])
        out["query_id_ever_mentioned"] = q["id"] in s.mentions
    return out


# -------------------------------------------------------------- rendering ----

def _copy_expr(src: str, style: str, language: str) -> str:
    if language == "python":
        return {"method": f"{src}.copy()", "constructor": f"list({src})", "slice": f"{src}[:]"}[style]
    return {"method": f"{src}.slice()", "constructor": f"Array.from({src})", "slice": f"[...{src}]"}[style]


def _ids(ids: list[str]) -> str:
    return "[" + ", ".join(f"'{x}'" for x in ids) + "]"


def script(program: dict, template: Template, language: str) -> Script:
    lines = [Line(template.header(language), spans={"header": (0, len(template.header(language)))})]
    declared: set[str] = set()
    style = program.get("copy_style", "method")
    for i, st in enumerate(program["statements"]):
        op, nm = st["op"], st["name"]
        if language == "python":
            if op == "create":
                t = f"{nm} = {_ids(st['ids'])}"
            elif op == "append":
                t = f"{nm}.append('{st['id']}')"
            elif op == "remove":
                t = f"{nm}.remove('{st['id']}')"
            elif op == "pop":
                t = f"{nm}.pop()"
            elif op == "alias":
                t = f"{nm} = {st['src']}"
            else:
                t = f"{nm} = {_copy_expr(st['src'], style, language)}"
        else:
            decl = "" if nm in declared or op not in ("create", "alias", "copy") else "let "
            if op in ("create", "alias", "copy"):
                declared.add(nm)
            if op == "create":
                t = f"{decl}{nm} = {_ids(st['ids'])};"
            elif op == "append":
                t = f"{nm}.push('{st['id']}');"
            elif op == "remove":
                t = f"{nm}.splice({nm}.indexOf('{st['id']}'), 1);"
            elif op == "pop":
                t = f"{nm}.pop();"
            elif op == "alias":
                t = f"{decl}{nm} = {st['src']};"
            else:
                t = f"{decl}{nm} = {_copy_expr(st['src'], style, language)};"
        lines.append(Line(t, spans={f"s{i}": (0, len(t))}))
    q = program["query"]
    if q["kind"] == "member":
        lit = f"'{q['id']}'"
        if language == "python":
            expr = f"{lit} in {q['name']}"
            spans = {"query_id": (0, len(lit)), "query_name": (len(expr) - len(q["name"]), len(expr))}
        else:
            expr = f"{q['name']}.includes({lit})"
            a = len(q["name"]) + len(".includes(")
            spans = {"query_name": (0, len(q["name"])), "query_id": (a, a + len(lit))}
    else:
        if language == "python":
            expr = f"len({q['name']})"
            spans = {"query_name": (4, 4 + len(q["name"]))}
        else:
            expr = f"{q['name']}.length"
            spans = {"query_name": (0, len(q["name"]))}
    return Script(language, lines, expr, spans)


def assemble_item(program: dict, template: Template, language: str, fmt: str) -> Assembled:
    sc = script(program, template, language)
    return assemble(sc, fmt, template.instruction(language) if fmt == "chat" else None)


# -------------------------------------------------------------- generation ----

class _Multi:
    """Builds several variant programs in lockstep, choosing noise operations
    that are valid in every variant."""

    def __init__(self, n: int) -> None:
        self.progs = [[] for _ in range(n)]
        self.states = [State() for _ in range(n)]

    def add(self, sts: list[dict] | dict) -> int:
        if isinstance(sts, dict):
            sts = [sts] * len(self.progs)
        i = len(self.progs[0])
        for p, s, st in zip(self.progs, self.states, sts):
            st = _copy.deepcopy(st)
            p.append(st)
            s.step(i, st)
        return i

    def common(self, nm: str) -> list[str]:
        sets = [set(s.contents(nm)) for s in self.states]
        first = self.states[0].contents(nm)
        return [x for x in first if all(x in t for t in sets)]

    def max_len(self, nm: str) -> int:
        return max(len(s.contents(nm)) for s in self.states)

    def min_len(self, nm: str) -> int:
        return min(len(s.contents(nm)) for s in self.states)


def _noise_op(rng: DetRNG, m: _Multi, nm: str, protect: set[str], fresh) -> dict:
    removable = [x for x in m.common(nm) if x not in protect]
    can_remove = bool(removable) and m.min_len(nm) > 1
    can_append = m.max_len(nm) < MAX_LEN - 1
    if can_remove and (not can_append or rng.bernoulli(1, 2)):
        return {"op": "remove", "name": nm, "id": rng.choice(removable)}
    if not can_append:
        raise _Retry()
    return {"op": "append", "name": nm, "id": fresh()}


class _Retry(Exception):
    pass


def generate_pair(rng: DetRNG, split: str, params: dict, cell: dict):
    for attempt in range(200):
        try:
            return _generate(rng.child("attempt", attempt), split, params, cell)
        except _Retry:
            continue
    raise RuntimeError("list_state: could not satisfy constraints")


def _generate(rng: DetRNG, split: str, p: dict, cell: dict):
    axis, qkind = p["axis"], p["query"]
    if axis == "query_target" and qkind != "member":
        raise ValueError("query_target axis needs membership queries")
    if axis == "query_target" and p["n_pre_ops"] + p["n_post_ops"] == 0:
        # a mentioned-and-present control ID must have been appended by some statement
        raise ValueError("query_target axis needs n_pre_ops + n_post_ops >= 1")
    depth = p["alias_depth"]
    if axis != "binding" and p["binding"] == "direct":
        depth = 0
    tmpl = draw_template(rng.child("template"), split, LIST_NAMES[split], 2 + max(depth, 1))
    src, other = tmpl.names[0], tmpl.names[1]
    chain = list(tmpl.names[2:2 + depth])
    qname = chain[-1] if chain else src
    used: set[str] = set()

    def fresh() -> str:
        c = random_code(rng, split, 4, used)
        used.add(c)
        return c

    critical = cell["critical"]
    X = fresh()
    init = [fresh() for _ in range(p["n_initial"])]
    other_init = [fresh() for _ in range(max(2, p["n_initial"] - 1))]
    if axis == "receiver":
        # the critical operation must be valid on either receiver
        x_in_other = critical == "remove"
    else:
        x_in_other = p["decoy_in_other"]
    if critical == "remove":
        # X is present in the source when the critical operation happens
        init.insert(rng.below(len(init) + 1), X)
    if x_in_other:
        other_init.insert(rng.below(len(other_init) + 1), X)
    if len(init) > MAX_LEN - 2:
        raise _Retry()

    if axis == "binding":
        variants = [{"binding": "alias"}, {"binding": "copy"}]
    elif axis == "receiver":
        variants = [{"receiver": "query"}, {"receiver": "other"}]
    else:
        variants = [{}]
    m = _Multi(len(variants))
    m.add({"op": "create", "name": src, "ids": init})
    m.add({"op": "create", "name": other, "ids": other_init})
    for _ in range(p["n_pre_ops"]):
        m.add(_noise_op(rng, m, src, {X}, fresh))
    n_other = p["n_other_ops"]
    n_other_early = rng.below(n_other + 1)
    for _ in range(n_other_early):
        m.add(_noise_op(rng, m, other, {X}, fresh))

    # binding chain
    roles: dict[str, int] = {}
    binding_kind = p["binding"]
    for j, nm in enumerate(chain):
        prev = src if j == 0 else chain[j - 1]
        if j == 0:
            if axis == "binding":
                sts = [{"op": v["binding"], "name": nm, "src": prev} for v in variants]
                roles["binding"] = m.add(sts)
            else:
                roles["binding"] = m.add({"op": binding_kind, "name": nm, "src": prev})
        else:
            m.add({"op": "alias", "name": nm, "src": prev})

    # critical operation
    if axis == "binding":
        recv = [src] * len(variants)
    elif axis == "receiver":
        recv = [qname if v["receiver"] == "query" else other for v in variants]
    else:
        recv = [qname if binding_kind != "copy" else src]
    crit = [{"op": critical, "name": r, "id": X} for r in recv]
    roles["critical"] = m.add(crit)

    # later noise, interleaved
    later = ["post"] * p["n_post_ops"] + ["other"] * (n_other - n_other_early)
    rng.shuffle(later)
    for kind in later:
        nm = qname if kind == "post" else other
        m.add(_noise_op(rng, m, nm, {X}, fresh))

    if p["rebind_source"] and qname != src:
        roles["rebind"] = m.add({"op": "create", "name": src, "ids": [fresh() for _ in range(rng.randint(2, 4))]})

    copy_style = p["copy_style"]
    if axis == "query_target":
        prog = {"statements": m.progs[0], "query": {"kind": "member", "name": qname, "id": X}, "copy_style": copy_style}
        x_truth = interpret(prog)
        Y = _control_id(rng, m.states[0], qname, X, not x_truth, cell["control_mentioned"], m.progs[0], fresh)
        prog_a = prog
        prog_b = {**_copy.deepcopy(prog), "query": {"kind": "member", "name": qname, "id": Y}}
        edit = {"what": "query_id", "a": X, "b": Y}
    else:
        if qkind == "member":
            q = {"kind": "member", "name": qname, "id": X}
        else:
            q = {"kind": "len", "name": qname}
        prog_a = {"statements": m.progs[0], "query": q, "copy_style": copy_style}
        prog_b = {"statements": m.progs[1], "query": dict(q), "copy_style": copy_style}
        si = roles["binding" if axis == "binding" else "critical"]
        edit = {"what": "statement", "stmt": si, "a": m.progs[0][si], "b": m.progs[1][si]}
    va, vb = interpret(prog_a), interpret(prog_b)
    if va == vb:
        raise _Retry()
    if qkind == "len" and not (0 <= va <= MAX_LEN and 0 <= vb <= MAX_LEN):
        raise _Retry()
    meta = {"axis": axis, "edit": edit, "roles": roles, "critical": critical, "critical_id": X,
            "variants": variants if axis != "query_target" else [{"query": "critical"}, {"query": "control"}]}
    if cell.get("flip"):
        prog_a, prog_b = prog_b, prog_a
        meta["variants"] = list(reversed(meta["variants"]))
        meta["edit"] = {**edit, "a": edit["b"], "b": edit["a"]}
    return prog_a, prog_b, meta, tmpl


def _control_id(rng, state: State, qname, X, want_truth: bool, mentioned: bool, prog, fresh) -> str:
    cur = state.contents(qname)
    ever = set(state.mentions)
    if want_truth:
        pool = [x for x in cur if x != X]
        if mentioned:
            # appended after the initial creation of the queried object
            pool = [x for x in pool if any(st["op"] == "append" and st.get("id") == x for st in prog)]
        else:
            pool = [x for x in pool if not any(st["op"] == "append" and st.get("id") == x for st in prog)]
    else:
        if mentioned:
            pool = [x for x in ever if x not in cur and x != X]
        else:
            return fresh()
    pool = sorted(pool)
    if not pool:
        raise _Retry()
    return rng.choice(pool)
