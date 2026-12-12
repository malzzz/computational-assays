"""Scoring math on a synthetic backend with hand-checkable probabilities."""
import math

import pytest

from compassays import scoring
from compassays.qualify import TokenClasses

# vocabulary: 0 "1", 1 "2", 2 "12"(not used), 3 "\n", 4 "x", 5 ")", 6 "])", 7 "]", 8 "}", 9 " "
V = 10
CLASSES = TokenClasses(
    vocab_size=V, digit_start=frozenset({0, 1, 2}), word_start=frozenset({0, 1, 2, 4}),
    first_char={")": frozenset({5}), "]": frozenset({6, 7}), "}": frozenset({8})},
    diagnostic={"markdown": frozenset(), "whitespace": frozenset({9}), "newline": frozenset({3}),
                "control": frozenset(), "empty": frozenset()})


def lp(d):
    v = [math.log(1e-12)] * V
    for k, p in d.items():
        v[k] = math.log(p)
    z = math.log(sum(math.exp(x) for x in v))
    return [x - z for x in v]


def real(cands, correct, ext="digit", scoring_kind="canonical"):
    return {"realization_id": "r", "item_id": "i", "prompt_sha256": "h", "n_prompt": 5, "prompt_ids": [9, 9, 9, 9, 9],
            "scoring": scoring_kind, "slot_class": "x", "extension_class": ext, "correct": correct,
            "candidates": {k: {"text": t, "ids": ids, "terminator_ids": [3]} for k, (t, ids) in cands.items()}}


def test_single_token_mass_conditional_margin_and_extension():
    r = real({"int:1": ("1", [0]), "int:2": ("2", [1])}, "int:1")
    table = {(): lp({0: 0.6, 1: 0.2, 4: 0.2}), (0,): lp({3: 0.9, 0: 0.1}), (1,): lp({3: 1.0})}
    s = scoring.score(r, lambda n: table[n], CLASSES)
    assert s["p_complete"]["int:1"] == pytest.approx(0.6 * 0.9, rel=1e-6)
    assert s["p_complete"]["int:2"] == pytest.approx(0.2, rel=1e-6)
    assert s["accepted_mass"] == pytest.approx(0.74, rel=1e-6)
    assert s["p_correct_conditional"] == pytest.approx(0.54 / 0.74, rel=1e-6)
    assert s["log_margin"] == pytest.approx(math.log(0.54 / 0.2), rel=1e-6)
    assert s["greedy"] == "int:1" and s["greedy_correct"] and s["set_choice_correct"]
    assert s["first_token_mass"] == pytest.approx(0.8, rel=1e-6)
    assert s["p_terminator_strict"]["int:1"] == pytest.approx(0.9, rel=1e-6)


def test_greedy_outside_when_argmax_leaves_the_set():
    r = real({"int:1": ("1", [0]), "int:2": ("2", [1])}, "int:2")
    table = {(): lp({4: 0.5, 0: 0.3, 1: 0.2}), (0,): lp({3: 1.0}), (1,): lp({3: 1.0})}
    s = scoring.score(r, lambda n: table[n], CLASSES)
    assert s["greedy"] == "outside" and not s["greedy_correct"]
    assert s["set_choice"] == "int:1" and not s["set_choice_correct"]


def test_greedy_rejected_when_answer_would_be_extended():
    r = real({"int:1": ("1", [0]), "int:2": ("2", [1])}, "int:1")
    table = {(): lp({0: 0.9, 1: 0.1}), (0,): lp({1: 0.7, 3: 0.3}), (1,): lp({3: 1.0})}
    s = scoring.score(r, lambda n: table[n], CLASSES)
    assert s["greedy"] == "outside"            # greedy would write "12"
    assert s["p_complete"]["int:1"] == pytest.approx(0.9 * 0.3, rel=1e-6)


def test_multi_token_shared_prefix():
    # candidates "x" -> [4] and "x1" -> [4, 0]: word extension makes them disjoint
    r = real({"str:x": ("x", [4]), "str:x1": ("x1", [4, 0])}, "str:x1", ext="word")
    table = {(): lp({4: 1.0}), (4,): lp({0: 0.25, 3: 0.75}), (4, 0): lp({3: 1.0})}
    reqs = scoring.requests(r)
    assert reqs["continuations"] == [[], [4], [4, 0]] and reqs["prompt_ids"] == [9] * 5
    s = scoring.score(r, lambda n: table[n], CLASSES)
    assert s["p_complete"]["str:x"] == pytest.approx(0.75, rel=1e-6)
    assert s["p_complete"]["str:x1"] == pytest.approx(0.25, rel=1e-6)
    assert s["accepted_mass"] == pytest.approx(1.0, rel=1e-6)
    assert s["greedy"] == "str:x"


def test_first_char_counts_merged_closers():
    r = real({"str:)": (")", []), "str:]": ("]", []), "str:}": ("}", [])}, "str:]", ext="none",
             scoring_kind="first_char")
    assert scoring.requests(r)["continuations"] == [[]]
    s = scoring.score(r, lambda n: lp({5: 0.1, 6: 0.3, 7: 0.3, 8: 0.1, 9: 0.2}), CLASSES)
    assert s["p_complete"]["str:]"] == pytest.approx(0.6, rel=1e-6)
    assert s["accepted_mass"] == pytest.approx(0.8, rel=1e-6)
    assert s["greedy"] == "str:]"


def test_gate_requires_every_cell():
    class It:
        def __init__(self, k, fam="list_state"):
            self.answer = {"kind": "bool", "value_key": k}
            self.family = fam
            self.pair = {"role": "a"}
    items = {"a": It("bool:True"), "b": It("bool:False")}
    scored = [{"item_id": "a", "realization_id": "a", "accepted_mass": 0.99},
              {"item_id": "b", "realization_id": "b", "accepted_mass": 0.5}]
    g = scoring.answer_mass_gate(scored, items, {"a": {}, "b": {}})
    assert not g["passed"] and g["cells"]["bool:True"]["mean"] == 0.99
    scored[1]["accepted_mass"] = 0.95
    assert scoring.answer_mass_gate(scored, items, {"a": {}, "b": {}})["passed"]


def test_readings_path_is_identical_and_json_safe():
    import json
    r = real({"str:x": ("x", [4]), "str:x1": ("x1", [4, 0])}, "str:x1", ext="word")
    table = {(): lp({4: 0.7, 9: 0.3}), (4,): lp({0: 0.25, 3: 0.5, 1: 0.25}), (4, 0): lp({3: 0.6, 2: 0.4})}
    full = scoring.score(r, lambda n: table[n], CLASSES)
    readings = {tuple(c): json.loads(json.dumps(scoring.reduce(r, c, table[tuple(c)], CLASSES)))
                for c in scoring.requests(r)["continuations"]}
    via = scoring.score_readings(r, lambda n: readings[n], CLASSES)
    assert via == full
    # the reading is small: only the ids and classes that matter at that node
    assert set(readings[(4,)]["lp"]) == {"0", "3"} and set(readings[(4,)]["mass"]) == {"ext:word"}
    # logits input is normalised
    logits = [x + 7.0 for x in table[()]]
    assert scoring.reduce(r, [], logits, CLASSES, logits=True)["lp"] == pytest.approx(
        scoring.reduce(r, [], table[()], CLASSES)["lp"])


def test_mismatched_reading_is_refused():
    r = real({"int:1": ("1", [0]), "int:2": ("2", [1])}, "int:1")
    table = {(): lp({0: 0.6, 1: 0.4}), (0,): lp({3: 1.0}), (1,): lp({3: 1.0})}
    with pytest.raises(ValueError):
        scoring.score_readings(r, lambda n: scoring.reduce(r, (0,), table[(0,)], CLASSES), CLASSES)


# ------------------------------------------------ adaptive reads and bounds --

def _random_case(rng, n_cands, V=40, max_len=3):
    """A prefix-free candidate set over a small vocabulary, with shared prefixes."""
    seqs = set()
    while len(seqs) < n_cands:
        L = rng.randint(1, max_len)
        s = tuple(rng.randint(0, 9) if j < L - 1 else rng.randint(0, V - 1) for j in range(L))
        if any(s[: len(t)] == t or t[: len(s)] == s for t in seqs):
            continue
        seqs.add(s)
    cands = {f"str:c{k}": (f"c{k}", list(s)) for k, s in enumerate(sorted(seqs))}
    correct = sorted(cands)[rng.below(len(cands))]
    return real(cands, correct, ext="word")


def _random_table(rng, sharp):
    from compassays.rng import derive_seed
    seed = rng.next_u64()

    def logprobs(node):
        from compassays.rng import DetRNG
        r = DetRNG(derive_seed("lp", seed, *node))
        logits = [r.below(1000) / 1000 * sharp for _ in range(V)]
        return scoring.log_softmax(logits)
    return logprobs


def test_planner_bounds_contain_exhaustive_values():
    from compassays.rng import DetRNG, derive_seed
    rng = DetRNG(derive_seed("planner-bounds"))
    saved_reads = 0
    for trial in range(300):
        r = _random_case(rng, n_cands=rng.randint(2, 9), V=V)
        lpf = _random_table(rng, sharp=rng.choice([1.0, 6.0, 15.0]))
        exact = scoring.score(r, lpf, CLASSES)
        planner = scoring.ReadPlanner(r, CLASSES, max_reads=rng.randint(1, 6), min_frontier=0.0, mass_tol=0.0)
        while nodes := planner.next_nodes():
            for n in nodes:
                planner.add(scoring.reduce(r, n, lpf(n), CLASSES))
        got = scoring.score_readings(r, lambda n: planner.readings[n], CLASSES)
        tol = 1e-12
        assert got["accepted_mass"] <= exact["accepted_mass"] + tol <= got["accepted_mass_upper"] + 2 * tol
        assert got["p_complete"][r["correct"]] == pytest.approx(exact["p_complete"][r["correct"]], rel=1e-12)
        assert got["p_correct_conditional"] <= exact["p_correct_conditional"] + tol
        assert exact["p_correct_conditional"] <= got["p_correct_conditional_upper"] + tol
        assert got["log_margin"] <= exact["log_margin"] + 1e-9
        if got["margin_exact"]:
            assert got["log_margin"] == pytest.approx(exact["log_margin"], abs=1e-9)
        if got["set_choice_exact"]:
            assert got["set_choice"] == exact["set_choice"]
        if got["set_choice_correct"]:
            assert exact["set_choice_correct"]
        assert got["greedy"] == exact["greedy"]
        if got["n_resolved"] == got["n_candidates"]:
            assert got["accepted_mass_upper"] == pytest.approx(got["accepted_mass"], abs=1e-15)
        saved_reads += exact["n_backend_reads"] - got["n_backend_reads"]
    assert saved_reads > 0


def test_planner_on_a_wide_single_token_slot():
    """600 single-token candidates, a peaked model: a handful of reads, tight bounds."""
    Vw = 700
    cls = TokenClasses(vocab_size=Vw, digit_start=frozenset(), word_start=frozenset(range(650)),
                       first_char={}, diagnostic={"markdown": frozenset(), "whitespace": frozenset(),
                                                  "newline": frozenset({699}), "control": frozenset(),
                                                  "empty": frozenset()})
    cands = {f"str:w{k}": (f"w{k}", [k]) for k in range(600)}
    for c in cands.values():
        pass
    r = real(cands, "str:w7", ext="word")
    for c in r["candidates"].values():
        c["terminator_ids"] = [699]

    def lpf(node):
        v = [math.log(1e-7)] * Vw
        if node == ():
            v[7] = math.log(0.93)
            v[3] = math.log(0.04)
        else:
            v[699] = math.log(0.97)
        z = math.log(sum(math.exp(x) for x in v))
        return [x - z for x in v]

    exact = scoring.score(r, lpf, cls)
    planner = scoring.ReadPlanner(r, cls)
    rounds = 0
    while nodes := planner.next_nodes():
        rounds += 1
        for n in nodes:
            planner.add(scoring.reduce(r, n, lpf(n), cls))
    got = scoring.score_readings(r, lambda n: planner.readings[n], cls)
    assert exact["n_backend_reads"] == 601
    assert got["n_backend_reads"] <= 4 and rounds == 2
    assert got["accepted_mass"] <= exact["accepted_mass"] <= got["accepted_mass_upper"]
    assert got["accepted_mass_upper"] - got["accepted_mass"] < 2e-3
    assert got["margin_exact"] and got["set_choice_exact"] and got["greedy"] == "str:w7"
    assert got["log_margin"] == pytest.approx(exact["log_margin"])


def test_score_refuses_readings_without_the_correct_path():
    r = real({"int:1": ("1", [0]), "int:2": ("2", [1])}, "int:1")
    table = {(): lp({0: 0.6, 1: 0.4}), (0,): lp({3: 1.0}), (1,): lp({3: 1.0})}
    rd = {n: scoring.reduce(r, n, table[n], CLASSES) for n in [(), (1,)]}
    with pytest.raises(ValueError, match="correct answer"):
        scoring.score_readings(r, lambda n: rd[n], CLASSES)
    with pytest.raises(KeyError):
        scoring.score_readings(r, lambda n: {}[n], CLASSES)


def test_gate_decision_uses_the_lower_bound():
    class It:
        answer = {"kind": "bool", "value_key": "bool:True"}
        family = "list_state"
        pair = {"role": "a"}
    items = {"a": It()}
    s = [{"item_id": "a", "realization_id": "a", "accepted_mass": 0.89, "accepted_mass_upper": 0.91}]
    g = scoring.answer_mass_gate(s, items, {"a": {}})
    assert not g["passed"] and g["decision"] == "undetermined"
    s[0]["accepted_mass_upper"] = 0.895
    assert scoring.answer_mass_gate(s, items, {"a": {}})["decision"] == "not_qualified"
    s[0].update(accepted_mass=0.95, accepted_mass_upper=0.96)
    assert scoring.answer_mass_gate(s, items, {"a": {}})["decision"] == "qualified"
