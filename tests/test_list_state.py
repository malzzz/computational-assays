"""List-state semantics: aliasing, copying, rebinding, provenance."""
import pytest

from compassays import panel
from compassays.families import list_state as ls
from compassays.presets import grid

from conftest import TEST_SALT


def prog(stmts, query):
    return {"statements": stmts, "query": query, "copy_style": "method"}


def test_alias_sees_mutation_copy_does_not():
    base = [{"op": "create", "name": "a", "ids": ["X", "Y"]}]
    alias = prog(base + [{"op": "alias", "name": "b", "src": "a"}, {"op": "remove", "name": "a", "id": "X"}],
                 {"kind": "member", "name": "b", "id": "X"})
    copy = prog(base + [{"op": "copy", "name": "b", "src": "a"}, {"op": "remove", "name": "a", "id": "X"}],
                {"kind": "member", "name": "b", "id": "X"})
    assert ls.interpret(alias) is False
    assert ls.interpret(copy) is True


def test_rebinding_source_leaves_alias_on_old_object():
    p = prog([{"op": "create", "name": "a", "ids": ["X"]}, {"op": "alias", "name": "b", "src": "a"},
              {"op": "create", "name": "a", "ids": ["Q", "R", "W"]}, {"op": "append", "name": "a", "id": "Z"}],
             {"kind": "len", "name": "b"})
    assert ls.interpret(p) == 1
    dep = ls.dependency(p)
    assert dep["query_relevant"] == [0, 1]
    assert dep["query_irrelevant"] == [2, 3]


def test_mutation_through_alias_is_relevant_to_source():
    p = prog([{"op": "create", "name": "a", "ids": ["X"]}, {"op": "create", "name": "o", "ids": ["Q"]},
              {"op": "alias", "name": "b", "src": "a"}, {"op": "append", "name": "b", "id": "Z"},
              {"op": "append", "name": "o", "id": "W"}],
             {"kind": "member", "name": "a", "id": "Z"})
    assert ls.interpret(p) is True
    dep = ls.dependency(p)
    assert dep["query_relevant"] == [0, 2, 3]
    assert dep["aliases_of_query_object"] == ["a", "b"]


def test_invalid_programs_are_rejected():
    with pytest.raises(ValueError):
        ls.interpret(prog([{"op": "create", "name": "a", "ids": ["X"]}, {"op": "remove", "name": "a", "id": "Y"}],
                          {"kind": "len", "name": "a"}))
    with pytest.raises(ValueError):
        ls.interpret(prog([{"op": "create", "name": "a", "ids": ["X"]}, {"op": "append", "name": "a", "id": "X"}],
                          {"kind": "len", "name": "a"}))


@pytest.mark.parametrize("preset", ["qual", "aliasing", "curve"])
def test_binding_axis_counterbalanced(preset):
    items = panel.build("list_state", "dev", grid("list_state", preset), 8, TEST_SALT, "t")
    assert panel.check_pairs(items) == []
    for it in items:
        if it.pair["axis"] != "binding":
            continue
        ops = {v["binding"] for v in it.pair["variants"]}
        assert ops == {"alias", "copy"}
    # membership answers are exactly balanced within every level and pair role
    for lv in {it.params["level"] for it in items}:
        for role in "ab":
            sub = [it for it in items if it.params["level"] == lv and it.pair["role"] == role
                   and it.answer["kind"] == "bool"]
            if sub:
                assert sum(it.answer["value_key"] == "bool:True" for it in sub) * 2 == len(sub)


def test_binding_pairs_differ_in_exactly_one_statement():
    items = panel.build("list_state", "dev", [{"axis": "binding"}, {"axis": "receiver", "binding": "alias"}],
                        12, TEST_SALT, "t")
    by = {}
    for it in items:
        by.setdefault(it.pair["pair_id"], []).append(it)
    for a, b in by.values():
        sa, sb = a.program["statements"], b.program["statements"]
        assert len(sa) == len(sb)
        assert sum(x != y for x, y in zip(sa, sb)) == 1
        assert a.program["query"] == b.program["query"]


def test_query_target_pairs_share_the_program():
    items = panel.build("list_state", "dev", [{"axis": "query_target", "binding": "direct"}], 12, TEST_SALT, "t")
    by = {}
    for it in items:
        by.setdefault(it.pair["pair_id"], []).append(it)
    for a, b in by.values():
        assert a.program["statements"] == b.program["statements"]
        assert a.program["query"]["id"] != b.program["query"]["id"]


def test_lengths_stay_single_digit():
    items = panel.build("list_state", "dev", grid("list_state", "curve"), 6, TEST_SALT, "t")
    for it in items:
        _, trace = ls.run(it.program)
        for step in trace:
            assert all(len(v) <= ls.MAX_LEN for v in step["objects"].values())
