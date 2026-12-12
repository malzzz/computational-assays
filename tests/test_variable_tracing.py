"""Variable tracing: SSA graph, downstream sets and counterfactuals agree."""
import pytest

from compassays import panel
from compassays.families import variable_tracing as vt
from compassays.presets import grid

from conftest import TEST_SALT

P = {"statements": [
    {"var": "x", "expr": {"op": "const", "c": 3}},
    {"var": "y", "expr": {"op": "add", "src": "x", "c": 4}},
    {"var": "z", "expr": {"op": "const", "c": 1}},
    {"var": "x", "expr": {"op": "sub", "src": "y", "c": 5}},
    {"var": "w", "expr": {"op": "sum", "a": "x", "b": "z"}},
    {"var": "u", "expr": {"op": "copy", "src": "y"}}],
    "query": {"var": "w"}}


def test_hand_example():
    assert vt.interpret(P) == 3
    d = vt.dependency(P)
    assert d["query_ancestors"] == [0, 1, 2, 3, 4]
    assert d["query_independent"] == [5]
    ds = vt.downstream(P, 1)
    assert ds["final_affected"] == ["u", "w", "x", "y"]
    assert ds["final_unaffected"] == ["z"]
    assert vt.downstream(P, 2)["final_affected"] == ["w", "z"]


def test_range_is_enforced():
    bad = {"statements": [{"var": "x", "expr": {"op": "const", "c": 8}},
                          {"var": "y", "expr": {"op": "add", "src": "x", "c": 4}}], "query": {"var": "y"}}
    with pytest.raises(ValueError):
        vt.interpret(bad)


@pytest.mark.parametrize("preset", ["qual", "curve", "distractors", "reassignment"])
def test_structural_equals_counterfactual(preset):
    items = panel.build("variable_tracing", "dev", grid("variable_tracing", preset), 6, TEST_SALT, "t")
    assert panel.check_pairs(items) == []
    for it in items:
        n = len(it.program["statements"])
        for k in range(n):
            s = vt.downstream(it.program, k)
            for delta in (1, -2):
                c = vt.counterfactual(it.program, k, delta)
                assert c["final_changed"] == s["final_affected"], (it.item_id, k)


def test_chain_depth_and_answer_balance():
    items = panel.build("variable_tracing", "dev", [{"chain_depth": 5, "n_distractors": 3}], 20, TEST_SALT, "t")
    a_answers = sorted(int(it.answer["value_key"].split(":")[1]) for it in items if it.pair["role"] == "a")
    assert a_answers == sorted(list(range(10)) * 2)
    for it in items:
        chain = it.pair["roles"]["chain"]
        assert len(chain) == 6
        anc = set(it.dependency["query_ancestors"])
        assert set(chain) <= anc


def test_constant_axis_edits_one_constant_at_the_requested_step():
    items = panel.build("variable_tracing", "dev", [{"chain_depth": 4, "edit_step": 0}], 10, TEST_SALT, "t")
    by = {}
    for it in items:
        by.setdefault(it.pair["pair_id"], []).append(it)
    for a, b in by.values():
        diff = [i for i, (x, y) in enumerate(zip(a.program["statements"], b.program["statements"])) if x != y]
        assert diff == [a.pair["edit"]["stmt"]]
        assert a.pair["edit"]["chain_step"] == 0


def test_source_axis_changes_one_reference():
    items = panel.build("variable_tracing", "dev", [{"axis": "source", "chain_depth": 3, "n_distractors": 4}],
                        10, TEST_SALT, "t")
    by = {}
    for it in items:
        by.setdefault(it.pair["pair_id"], []).append(it)
    for a, b in by.values():
        diff = [(x, y) for x, y in zip(a.program["statements"], b.program["statements"]) if x != y]
        assert len(diff) == 1
        assert diff[0][0]["expr"]["src"] != diff[0][1]["expr"]["src"]


def test_no_degenerate_self_copies():
    items = panel.build("variable_tracing", "dev", grid("variable_tracing", "reassignment"), 10, TEST_SALT, "t")
    for it in items:
        for st in it.program["statements"]:
            assert not (st["expr"]["op"] == "copy" and st["expr"]["src"] == st["var"]), it.item_id
