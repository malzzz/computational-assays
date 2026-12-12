"""Key-value lookup at controlled distance.

Program IR (JSON)::

    {"dict": "d",
     "pad": 0,                                  # header pad units (block-phase control)
     "entries": [["kq7", "apple"], ...],        # dictionary literal, in order
     "updates": [["xz5", "pear"], ...],         # later d['k'] = 'v' statements
     "query": {"key": "kq7"}}

The answer is the value of the last write to the queried key. Keys are
letter-letter-digit codes; filler keys are at edit distance >= 2 from the
target and from every similar key, so similarity is controlled only through
the declared similar distractors (single-edit neighbours of a chosen kind).
The target's effective value, every overwritten (stale) value and every
similar key's value are distinct and appear nowhere else.

Length and distance are set in entries (``n_before``, ``n_after``,
``n_updates``); the token geometry for a particular tokenizer, including
whether the scored position falls below or above the native QSA selection
budget and the 4-token block phase of the target, is computed by
:mod:`compassays.qualify` and always recomputed there, never assumed. The
``budget`` preset (:mod:`compassays.presets`) chose its entry counts from
measured Qwen4 token rates so that no level sits near the identity limit. ``pad`` lengthens the header comment by whole pad units
to shift every later token by a controlled amount (block-alignment control).

Minimal-pair axes: ``value`` (the target's effective value changes),
``query`` (identical context; the query names the target vs a similar key),
``overwrite`` (the last overwrite writes the target vs a similar key).
"""
from __future__ import annotations

import copy as _copy

from ..render import Assembled, Line, Script, assemble
from ..rng import DetRNG
from ..templates import DICT_NAMES, Template, draw_template, edit_distance, key_neighbours, random_key, split_words

name = "kv_lookup"
formats = {"python": ("comment", "doctest", "chat"), "javascript": ("comment", "chat")}
PAD_UNIT = " ."
MAX_PAD = 8

defaults = {
    "n_before": 12,
    "n_after": 12,
    "n_updates": 0,
    "n_similar": 2,
    "similar_kind": "substitution",   # substitution | transposition | prefix | suffix
    "similar_placement": "adjacent",  # adjacent | near_query | random
    "n_overwrites": 0,
    "overwrite_at": "late",           # late | early: where the last overwrite sits in the update block
    "axis": "value",                  # value | query | overwrite
    "pad": 0,
}


def factors(params: dict) -> dict[str, list]:
    f: dict[str, list] = {"flip": [False, True]}
    if params["similar_placement"] == "adjacent" and params["n_similar"] > 0:
        f["similar_side"] = ["before", "after"]
    return f


# ----------------------------------------------------------- interpreter ----

def writes(program: dict, key: str) -> list[tuple[str, int, str]]:
    out = [("entry", i, v) for i, (k, v) in enumerate(program["entries"]) if k == key]
    out += [("update", j, v) for j, (k, v) in enumerate(program["updates"]) if k == key]
    return out


def interpret(program: dict) -> str:
    keys = [k for k, _ in program["entries"]]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key in the dictionary literal")
    w = writes(program, program["query"]["key"])
    if not w:
        raise ValueError("query of an absent key")
    return w[-1][2]


def candidates(program: dict) -> list:
    vals = {v for _, v in program["entries"]} | {v for _, v in program["updates"]}
    return sorted(vals)


def dependency(program: dict) -> dict:
    q = program["query"]["key"]
    w = writes(program, q)
    n_e, n_u = len(program["entries"]), len(program["updates"])
    eff = w[-1]
    # lines between the effective write and the query, counting the closing brace
    if eff[0] == "entry":
        lines_after = (n_e - 1 - eff[1]) + 1 + n_u
    else:
        lines_after = n_u - 1 - eff[1]
    similar = []
    for i, (k, v) in enumerate(program["entries"]):
        if k != q and edit_distance(k, q) == 1:
            similar.append({"where": "entry", "index": i, "key": k, "value": v})
    for j, (k, v) in enumerate(program["updates"]):
        if k != q and edit_distance(k, q) == 1:
            similar.append({"where": "update", "index": j, "key": k, "value": v})
    all_keys = [k for k, _ in program["entries"]] + [k for k, _ in program["updates"]]
    return {
        "kind": "last_write",
        "query_key": q,
        "effective": {"where": eff[0], "index": eff[1], "value": eff[2]},
        "stale": [{"where": a, "index": b, "value": c} for a, b, c in w[:-1]],
        "lines_between_effective_write_and_query": lines_after,
        "similar": similar,
        "min_filler_edit_distance": min((edit_distance(k, q) for k in
                                         set(all_keys) - {q} - {s["key"] for s in similar}), default=None),
        "n_entries": n_e,
        "n_updates": n_u,
    }


# -------------------------------------------------------------- rendering ----

def script(program: dict, template: Template, language: str) -> Script:
    hdr = template.header(language) + PAD_UNIT * program.get("pad", 0)
    lines = [Line(hdr, spans={"header": (0, len(hdr))})]
    dn = program["dict"]
    ind = "    " if language == "python" else "  "
    open_t = f"{dn} = {{" if language == "python" else f"const {dn} = {{"
    lines.append(Line(open_t, spans={"dict_open": (0, len(open_t))}))
    for i, (k, v) in enumerate(program["entries"]):
        t = f"{ind}'{k}': '{v}',"
        a = len(ind) + 1
        b = a + len(k)
        c = b + 4
        lines.append(Line(t, cont=True, spans={f"e{i}": (0, len(t)), f"e{i}.key": (a, b),
                                               f"e{i}.value": (c, c + len(v))}))
    close_t = "}" if language == "python" else "};"
    lines.append(Line(close_t, cont=True, spans={"dict_close": (0, len(close_t))}))
    end = "" if language == "python" else ";"
    for j, (k, v) in enumerate(program["updates"]):
        t = f"{dn}['{k}'] = '{v}'{end}"
        a = len(dn) + 2
        c = a + len(k) + 6
        lines.append(Line(t, spans={f"u{j}": (0, len(t)), f"u{j}.key": (a, a + len(k)),
                                    f"u{j}.value": (c, c + len(v))}))
    qk = program["query"]["key"]
    expr = f"{dn}['{qk}']"
    return Script(language, lines, expr, {"query_key": (len(dn) + 2, len(dn) + 2 + len(qk))})


def assemble_item(program: dict, template: Template, language: str, fmt: str) -> Assembled:
    return assemble(script(program, template, language), fmt,
                    template.instruction(language) if fmt == "chat" else None)


# -------------------------------------------------------------- generation ----

class _Retry(Exception):
    pass


def generate_pair(rng: DetRNG, split: str, params: dict, cell: dict):
    for attempt in range(200):
        try:
            return _generate(rng.child("attempt", attempt), split, params, cell)
        except _Retry:
            continue
    raise RuntimeError("kv_lookup: could not satisfy constraints")


def _generate(rng: DetRNG, split: str, p: dict, cell: dict):
    axis = p["axis"]
    if axis == "query" and p["n_similar"] < 1:
        raise ValueError("query axis needs at least one similar key")
    if axis == "overwrite" and (p["n_overwrites"] < 1 or p["n_similar"] < 1):
        raise ValueError("overwrite axis needs an overwrite and a similar key")
    if not 0 <= p["pad"] <= MAX_PAD:
        raise ValueError("pad out of range")
    tmpl = draw_template(rng.child("template"), split, DICT_NAMES[split], 1)
    dn = tmpl.names[0]
    words = split_words(split)

    T = random_key(rng, split)
    neigh = key_neighbours(T, p["similar_kind"], split)
    if len(neigh) < p["n_similar"]:
        raise _Retry()
    similar = rng.sample(neigh, p["n_similar"])
    n_crit_vals = 1 + p["n_overwrites"] + p["n_similar"] + 1  # +1: alternative for the value axis
    crit_vals = rng.sample(words, n_crit_vals)
    v_target_vals = crit_vals[:1 + p["n_overwrites"]]   # literal value, then overwrites in order
    sim_vals = crit_vals[1 + p["n_overwrites"]:1 + p["n_overwrites"] + p["n_similar"]]
    alt_val = crit_vals[-1]
    filler_words = [w for w in words if w not in crit_vals]

    used = {T, *similar}

    def filler_key() -> str:
        for _ in range(1000):
            k = random_key(rng, split, used)
            if all(edit_distance(k, s) >= 2 for s in [T, *similar]):
                used.add(k)
                return k
        raise _Retry()

    def filler():
        return [filler_key(), rng.choice(filler_words)]

    before = [filler() for _ in range(p["n_before"])]
    after = [filler() for _ in range(p["n_after"])]
    sim_entries = [[k, v] for k, v in zip(similar, sim_vals)]
    placement = p["similar_placement"]
    if placement == "adjacent":
        if cell.get("similar_side", "before") == "before":
            before = before + sim_entries
        else:
            after = sim_entries + after
    elif placement == "near_query":
        after = after + sim_entries
    elif placement == "random":
        for e in sim_entries:
            side = before if rng.bernoulli(1, 2) else after
            side.insert(rng.below(len(side) + 1), e)
    else:
        raise ValueError(placement)
    entries = before + [[T, v_target_vals[0]]] + after
    target_entry = len(before)

    upd = [filler() for _ in range(p["n_updates"])]
    ow_positions: list[int] = []
    if p["n_overwrites"]:
        n_slots = len(upd) + p["n_overwrites"]
        if p["overwrite_at"] == "late":
            last = n_slots - 1
        else:
            last = min(p["n_overwrites"] - 1, n_slots - 1)
        earlier = sorted(rng.sample(range(last), p["n_overwrites"] - 1)) if p["n_overwrites"] > 1 else []
        ow_positions = earlier + [last]
        updates: list[list[str]] = []
        fill_iter = iter(upd)
        k_ow = 0
        for slot in range(n_slots):
            if slot in ow_positions:
                k_ow += 1
                updates.append([T, v_target_vals[k_ow]])
            else:
                updates.append(next(fill_iter))
    else:
        updates = upd

    prog_a = {"dict": dn, "pad": p["pad"], "entries": entries, "updates": updates, "query": {"key": T}}
    roles = {"target_entry": target_entry, "overwrite_updates": ow_positions,
             "similar_keys": similar}
    if axis == "value":
        prog_b = _copy.deepcopy(prog_a)
        if ow_positions:
            prog_b["updates"][ow_positions[-1]][1] = alt_val
            edit = {"what": "update_value", "update": ow_positions[-1], "a": v_target_vals[-1], "b": alt_val}
        else:
            prog_b["entries"][target_entry][1] = alt_val
            edit = {"what": "entry_value", "entry": target_entry, "a": v_target_vals[0], "b": alt_val}
    elif axis == "query":
        s = rng.choice(similar)
        prog_b = {**_copy.deepcopy(prog_a), "query": {"key": s}}
        edit = {"what": "query_key", "a": T, "b": s}
    else:
        s = rng.choice(similar)
        prog_b = _copy.deepcopy(prog_a)
        prog_b["updates"][ow_positions[-1]][0] = s
        edit = {"what": "overwrite_key", "update": ow_positions[-1], "a": T, "b": s}
    if interpret(prog_a) == interpret(prog_b):
        raise _Retry()
    meta = {"axis": axis, "edit": edit, "roles": roles}
    if cell.get("flip"):
        prog_a, prog_b = prog_b, prog_a
        meta["edit"] = {**edit, "a": edit["b"], "b": edit["a"]}
    return prog_a, prog_b, meta, tmpl


def with_pad(program: dict, pad: int) -> dict:
    if not 0 <= pad <= MAX_PAD:
        raise ValueError("pad out of range")
    out = _copy.deepcopy(program)
    out["pad"] = pad
    return out
