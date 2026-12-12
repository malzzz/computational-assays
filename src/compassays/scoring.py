"""Answer scoring from native next-token log-probabilities.

The backend's only job is to return the full next-token log-probability
vector after ``prompt_ids + continuation`` for each requested continuation
(:func:`requests`). No sampling, no thinking: one prefill per request, one
logit read. Everything else is computed here, identically for every backend.

Definitions, for a realization with closed candidate set C:

* ``p_seq(c)``: product of the canonical answer tokens' conditional
  probabilities (teacher forcing). For single-token slots this is one read.
* ``p_ext(c)``: probability, after the complete canonical answer, of a token
  that would *extend* it (``digit``: a token beginning with 0-9; ``word``: a
  token beginning with [A-Za-z0-9_]; ``none``: no extension possible).
* ``p_complete(c) = p_seq(c) * (1 - p_ext(c))``: the probability that the
  model emits exactly answer ``c`` and then stops extending it. These events
  are disjoint across candidates, so they sum.
* **Unconditional accepted-answer mass** ``M = sum_c p_complete(c)``: how
  much of the model's distribution lands on a well-formed answer at all.
  This is the measurement-qualification quantity (>= 0.90 gate).
* **Conditional correct-answer probability** ``p_complete(correct) / M``: how
  the model divides that mass, given that it answers.
* ``log_margin``: log p_complete(correct) - max over wrong candidates.
* ``greedy``: the outcome of unconstrained greedy decoding, followed exactly
  through the candidate trie (it leaves the trie -> ``outside``).

For ``first_char`` scoring (bracket closure) a candidate's probability is the
total probability of tokens whose text starts with that character, at the
answer position only.

Canonical tokenization is assumed for multi-token answers (probability of
non-canonical tokenizations of the same string is not counted); single-token
and first-character slots have no such caveat.

**Adaptive reads with exact bounds.** Scoring every candidate exactly needs
one read per trie node, which for key-value items is one read per value in
the program (hundreds). :class:`ReadPlanner` instead always reads the answer
position, the correct answer's path and the greedy path, then expands the most
probable unread trie nodes until a read budget or probability floor is hit.
Unresolved candidates are bounded exactly: every unresolved candidate passes
through exactly one *frontier* node (an unread node whose ancestors were all
read), the frontier nodes are disjoint events, and ``p_complete(c)`` is at
most the probability of reaching its frontier node. Hence

    accepted_mass  <=  M  <=  accepted_mass_upper
                         = accepted_mass + sum over frontier of P(reach node)

``accepted_mass`` (the gate quantity) is the conservative lower bound;
``log_margin`` and ``p_correct_conditional`` are conservative too, with
``margin_exact`` / ``set_choice_exact`` saying when the bound is attained.
With every node read (exhaustive mode) all bounds are exact and equal.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

from .qualify import TokenClasses

LogprobFn = Callable[[tuple[int, ...]], Sequence[float]]


def log_softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    s = math.fsum(math.exp(x - m) for x in logits)
    lz = m + math.log(s)
    return [x - lz for x in logits]


def _trie_nodes(real: dict) -> list[tuple[int, ...]]:
    if real["scoring"] == "first_char":
        return [()]
    nodes = {()}
    for c in real["candidates"].values():
        ids = tuple(c["ids"])
        for k in range(1, len(ids) + 1):
            nodes.add(ids[:k])
    return sorted(nodes, key=lambda t: (len(t), t))


def requests(real: dict, nodes=None) -> dict:
    """One backend job: prefill ``prompt_ids``, then read the next-token
    distribution after each continuation (``[]`` is the answer position).
    ``nodes`` defaults to the whole trie (exhaustive); pass
    ``ReadPlanner.next_nodes()`` for adaptive rounds."""
    nodes = _trie_nodes(real) if nodes is None else nodes
    return {"realization_id": real["realization_id"], "prompt_sha256": real["prompt_sha256"],
            "n_prompt": real["n_prompt"], "prompt_ids": real["prompt_ids"],
            "continuations": [list(n) for n in nodes]}


# ------------------------------------------------------------- reductions --
#
# A *reading* is the sufficient statistic of one full next-token
# distribution for scoring one realization at one trie node: the argmax, the
# log-probabilities of the few token ids that matter there, and the total
# mass of the token classes that matter there. Backends may return full
# vectors (``score``) or reduce in-process with ``reduce`` and ship readings
# (``score_readings``); both paths give identical results.

def _children(real: dict, node: tuple[int, ...]) -> set[int]:
    out = set()
    for c in real["candidates"].values():
        ids = tuple(c["ids"])
        if len(ids) > len(node) and ids[: len(node)] == node:
            out.add(ids[len(node)])
    return out


def _terminal(real: dict, node: tuple[int, ...]) -> list[dict]:
    return [c for c in real["candidates"].values() if tuple(c["ids"]) == node]


def needs(real: dict, node: tuple[int, ...], classes: TokenClasses) -> tuple[set[int], dict[str, frozenset[int]]]:
    """Token ids and token classes a reading at ``node`` must report."""
    ids = set() if real["scoring"] == "first_char" else _children(real, node)
    masses: dict[str, frozenset[int]] = {}
    if node == ():
        for k, v in classes.diagnostic.items():
            if k != "empty":
                masses[f"diag:{k}"] = v
        if real["scoring"] == "first_char":
            for c in real["candidates"].values():
                ch = c["text"][0]
                masses[f"first:{ch}"] = classes.first_char[ch]
    if real["scoring"] != "first_char":
        for c in _terminal(real, node):
            ext = real["extension_class"]
            if ext != "none":
                masses[f"ext:{ext}"] = classes.extension(ext)
            if c.get("terminator_ids"):
                ids.add(c["terminator_ids"][0])
    return ids, masses


def reduce(real: dict, node, vector: Sequence[float], classes: TokenClasses, *, logits: bool = False) -> dict:
    """Reduce one full next-token vector (log-probabilities, or raw logits
    with ``logits=True``) to a reading."""
    node = tuple(node)
    lp = log_softmax(vector) if logits else vector
    ids, masses = needs(real, node, classes)
    g = _argmax(lp)
    return {"realization_id": real["realization_id"], "continuation": list(node),
            "argmax": g, "argmax_lp": lp[g],
            "lp": {str(i): lp[i] for i in sorted(ids)},
            "mass": {k: _class_mass(lp, v) for k, v in sorted(masses.items())}}


def _class_mass(lp: Sequence[float], ids) -> float:
    n = len(lp)
    return math.fsum(math.exp(lp[i]) for i in ids if i < n)


def _argmax(lp: Sequence[float]) -> int:
    best, bi = -math.inf, -1
    for i, x in enumerate(lp):
        if x > best:
            best, bi = x, i
    return bi


def score(real: dict, logprobs: LogprobFn, classes: TokenClasses) -> dict:
    """Score from a function returning full log-probability vectors (every
    trie node is read, so every quantity is exact)."""
    return score_readings(real, lambda node: reduce(real, node, logprobs(node), classes), classes)


# ------------------------------------------------------------ trie helpers --

def _check(real: dict, node: tuple[int, ...], r: dict) -> dict:
    if tuple(r["continuation"]) != node or r["realization_id"] != real["realization_id"]:
        raise ValueError(f"reading for {r['realization_id']}{r['continuation']} answers {real['realization_id']}{list(node)}")
    return r


def _reach_logprob(real: dict, R: dict) -> dict[tuple[int, ...], float]:
    """log P(the model emits this trie prefix), for every node whose
    ancestors have all been read (read nodes and the frontier)."""
    LP: dict[tuple[int, ...], float] = {(): 0.0}
    for n in _trie_nodes(real):
        if n == ():
            continue
        par = n[:-1]
        if par in R and par in LP:
            LP[n] = LP[par] + R[par]["lp"][str(n[-1])]
    return LP


def _greedy(real: dict, R: dict, ext_ids) -> tuple[str, tuple[int, ...] | None]:
    """Unconstrained greedy decoding followed through the trie. Returns the
    outcome (a candidate key, ``outside`` or ``unknown``) and, when unknown,
    the unread node greedy decoding reaches next."""
    seqs = {tuple(c["ids"]): k for k, c in real["candidates"].items()}
    trie = set(_trie_nodes(real))
    node: tuple[int, ...] = ()
    while True:
        if node not in R:
            return "unknown", node
        t = R[node]["argmax"]
        if node in seqs and t not in ext_ids:
            return seqs[node], None
        nxt = node + (t,)
        if nxt not in trie:
            return "outside", None
        node = nxt


class ReadPlanner:
    """Adaptive read selection for one realization.

    Backend loop (rounds can be batched; any order within a round)::

        planner = ReadPlanner(real, classes)
        while nodes := planner.next_nodes():
            for node in nodes:
                planner.add(reduce(real, node, logits_after(prompt_ids + list(node)), classes, logits=True))
        readings = planner.readings.values()

    Always read: the answer position, every node on the correct answer's path
    (so ``p_complete(correct)`` is exact) and the greedy path (so ``greedy``
    is exact). Optional reads expand frontier nodes in decreasing reach
    probability while the total is below ``max_reads``, the node's reach
    probability is at least ``min_frontier`` and the unexpanded frontier mass
    exceeds ``mass_tol``. ``exhaustive=True`` reads the whole trie.
    """

    def __init__(self, real: dict, classes: TokenClasses, *, max_reads: int = 24, min_frontier: float = 1e-4,
                 mass_tol: float = 1e-3, exhaustive: bool = False, readings=()):
        self.real = real
        self.classes = classes
        self.max_reads = max_reads
        self.min_frontier = min_frontier
        self.mass_tol = mass_tol
        self.exhaustive = exhaustive
        self.readings: dict[tuple[int, ...], dict] = {}
        self._trie = _trie_nodes(real)
        for r in readings:
            self.add(r)

    def add(self, reading: dict) -> None:
        node = tuple(reading["continuation"])
        if node not in self._trie:
            raise ValueError(f"{list(node)} is not a trie node of {self.real['realization_id']}")
        self.readings[node] = _check(self.real, node, reading)

    def next_nodes(self) -> list[tuple[int, ...]]:
        R = self.readings
        if self.exhaustive:
            return [n for n in self._trie if n not in R]
        if () not in R:
            return [()]
        if self.real["scoring"] == "first_char":
            return []
        plan: list[tuple[int, ...]] = []

        def want(n):
            if n not in R and n not in plan:
                plan.append(n)

        correct = tuple(self.real["candidates"][self.real["correct"]]["ids"])
        for j in range(len(correct) + 1):
            want(correct[:j])
        _, g_next = _greedy(self.real, R, self.classes.extension(self.real["extension_class"]))
        if g_next is not None:
            want(g_next)
        LP = _reach_logprob(self.real, R)
        frontier = sorted(((math.exp(v), n) for n, v in LP.items() if n not in R), key=lambda x: (-x[0], x[1]))
        remaining = math.fsum(p for p, n in frontier if n not in plan)
        for p, n in frontier:
            if n in plan:
                continue
            if len(R) + len(plan) >= self.max_reads or p < self.min_frontier or remaining <= self.mass_tol:
                break
            plan.append(n)
            remaining -= p
        return plan


def score_readings(real: dict, reading: Callable[[tuple[int, ...]], dict], classes: TokenClasses) -> dict:
    """Score from readings (see :func:`reduce`). ``reading(node)`` returns the
    reading at a trie node or raises ``KeyError`` if it was not read. The
    answer position and the correct answer's path must have been read;
    anything else may be missing, and is then bounded (module docstring)."""
    cands = real["candidates"]
    correct = real["correct"]
    R: dict[tuple[int, ...], dict] = {}
    for n in _trie_nodes(real):
        try:
            R[n] = _check(real, n, reading(n))
        except KeyError:
            if n == ():
                raise
    root = R[()]
    diag = {k.split(":", 1)[1]: v for k, v in root["mass"].items() if k.startswith("diag:")}
    out = {"realization_id": real["realization_id"], "item_id": real["item_id"], "correct": correct,
           "scoring": real["scoring"], "slot_class": real["slot_class"]}
    if real["scoring"] == "first_char":
        p = {k: root["mass"][f"first:{cands[k]['text'][0]}"] for k in cands}
        logp = {k: (math.log(v) if v > 0 else -math.inf) for k, v in p.items()}
        g = root["argmax"]
        greedy = next((k for k in cands if g in classes.first_char[cands[k]["text"][0]]), "outside")
        out.update(_summary(logp, correct, {}))
        out.update({"p_complete": p, "greedy": greedy, "greedy_token": g,
                    "greedy_correct": greedy == correct, "root_class_mass": diag, "n_backend_reads": 1})
        return out

    ext = real["extension_class"]
    ext_ids = classes.extension(ext)
    LP = _reach_logprob(real, R)
    lp_seq, p_ext, lp_complete, p_term = {}, {}, {}, {}
    for k, c in cands.items():
        ids = tuple(c["ids"])
        if ids not in R or ids not in LP:
            continue                      # unresolved: bounded through its frontier node
        lp_seq[k] = LP[ids]
        e = R[ids]["mass"].get(f"ext:{ext}", 0.0) if ext != "none" else 0.0
        p_ext[k] = e
        lp_complete[k] = LP[ids] + (math.log1p(-e) if e < 1.0 else -math.inf)
        term = c.get("terminator_ids")
        p_term[k] = math.exp(R[ids]["lp"][str(term[0])]) if term else None
    if correct not in lp_complete:
        raise ValueError(f"{real['realization_id']}: readings do not cover the correct answer's path")
    frontier = {n: v for n, v in LP.items() if n not in R}
    greedy, _ = _greedy(real, R, ext_ids)
    first_mass = math.fsum(math.exp(root["lp"][str(i)]) for i in {c["ids"][0] for c in cands.values() if c["ids"]})
    out.update(_summary(lp_complete, correct, frontier))
    out.update({
        "p_seq": {k: math.exp(v) for k, v in lp_seq.items()},
        "p_extension": p_ext,
        "p_complete": {k: math.exp(v) for k, v in lp_complete.items()},
        "p_terminator_strict": p_term,
        "first_token_mass": first_mass,
        "greedy": greedy, "greedy_correct": greedy == correct,
        "root_class_mass": diag,
        "n_candidates": len(cands), "n_resolved": len(lp_complete),
        "n_backend_reads": len(R),
    })
    return out


def _summary(logp: dict[str, float], correct: str, frontier: dict) -> dict:
    """Mass, conditional correctness, margin and set choice; conservative
    (and exact when ``frontier`` is empty) for unresolved candidates."""
    mass = math.fsum(math.exp(v) for v in logp.values())
    upper = mass + math.fsum(math.exp(v) for v in frontier.values())
    pc = math.exp(logp[correct])
    wrong = [v for k, v in logp.items() if k != correct]
    best_wrong = max(wrong) if wrong else -math.inf
    max_front = max(frontier.values()) if frontier else -math.inf
    worst = max(best_wrong, max_front)
    choice = max(logp, key=lambda k: (logp[k], k == correct))
    return {
        "accepted_mass": mass,
        "accepted_mass_upper": upper,
        "p_correct_conditional": pc / upper if upper > 0 else float("nan"),
        "p_correct_conditional_upper": pc / mass if mass > 0 else float("nan"),
        "log_margin": logp[correct] - worst if worst > -math.inf else math.inf,
        "margin_exact": max_front <= best_wrong,
        "set_choice": choice,
        "set_choice_exact": max_front <= logp[choice],
        "set_choice_correct": choice == correct and logp[correct] > worst,
    }


# ------------------------------------------------- measurement qualification --

def gate_cell(item, real: dict) -> str:
    """Counterbalance cell for the answer-mass gate: the correct value for
    small closed answer sets, otherwise the minimal-pair role."""
    if item.answer["kind"] in ("bool", "int") or item.family == "bracket_closure":
        return item.answer["value_key"]
    return f"role:{item.pair['role']}"


def answer_mass_gate(scored: list[dict], items: dict, reals: dict, threshold: float = 0.90) -> dict:
    """Measurement-qualification gate for one condition (family, language,
    format, channel, backend): in every counterbalance cell the mean accepted
    mass must reach ``threshold``. Decided on the conservative lower bound;
    ``decision`` is ``undetermined`` when only the upper bound reaches it.
    Items are never dropped for low mass; the per-item distribution is
    reported alongside."""
    cells: dict[str, list[tuple[float, float]]] = {}
    for s in scored:
        it = items[s["item_id"]]
        cells.setdefault(gate_cell(it, reals[s["realization_id"]]), []).append(
            (s["accepted_mass"], s.get("accepted_mass_upper", s["accepted_mass"])))
    report = {}
    for c, v in sorted(cells.items()):
        lo = sorted(x for x, _ in v)
        report[c] = {"n": len(v), "mean": math.fsum(lo) / len(v),
                     "mean_upper": math.fsum(u for _, u in v) / len(v),
                     "p10": lo[max(0, int(0.1 * len(lo)) - 1)],
                     "frac_items_at_threshold": sum(x >= threshold for x in lo) / len(v)}
    passed = bool(report) and all(r["mean"] >= threshold for r in report.values())
    failed = any(r["mean_upper"] < threshold for r in report.values())
    decision = "qualified" if passed else ("not_qualified" if failed or not report else "undetermined")
    return {"threshold": threshold, "passed": passed, "decision": decision, "cells": report, "n_items": len(scored)}
