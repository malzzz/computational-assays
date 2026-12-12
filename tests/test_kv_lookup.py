"""Key-value lookup: last write, similarity control, overwrite and query pairs."""
import pytest

from compassays import panel
from compassays.families import kv_lookup as kv
from compassays.presets import grid
from compassays.templates import edit_distance

from conftest import TEST_SALT


def test_last_write_wins():
    p = {"dict": "d", "pad": 0, "entries": [["ab2", "cat"], ["cd3", "dog"]],
         "updates": [["ab2", "fox"], ["cd3", "owl"], ["ab2", "pen"]], "query": {"key": "ab2"}}
    assert kv.interpret(p) == "pen"
    dep = kv.dependency(p)
    assert dep["effective"] == {"where": "update", "index": 2, "value": "pen"}
    assert [s["value"] for s in dep["stale"]] == ["cat", "fox"]


@pytest.mark.parametrize("preset", ["qual", "similar", "overwrite"])
def test_controls_hold(preset):
    items = panel.build("kv_lookup", "dev", grid("kv_lookup", preset), 6, TEST_SALT, "t")
    assert panel.check_pairs(items) == []
    for it in items:
        p, dep = it.program, it.dependency
        q = p["query"]["key"]
        sim_keys = {s["key"] for s in dep["similar"]}
        for k in sim_keys:
            assert edit_distance(k, q) == 1
        keys = [k for k, _ in p["entries"]] + [k for k, _ in p["updates"]]
        for k in set(keys) - {q} - sim_keys:
            assert edit_distance(k, q) >= 2
        # the effective value is unique in the program
        vals = [v for _, v in p["entries"]] + [v for _, v in p["updates"]]
        assert vals.count(dep["effective"]["value"]) == 1


def test_query_pairs_share_context():
    items = panel.build("kv_lookup", "dev", [{"axis": "query", "n_similar": 2}], 8, TEST_SALT, "t")
    by = {}
    for it in items:
        by.setdefault(it.pair["pair_id"], []).append(it)
    for a, b in by.values():
        assert a.program["entries"] == b.program["entries"] and a.program["updates"] == b.program["updates"]
        assert edit_distance(a.program["query"]["key"], b.program["query"]["key"]) == 1


def test_overwrite_pairs_move_one_write():
    items = panel.build("kv_lookup", "dev", [{"axis": "overwrite", "n_overwrites": 2, "n_updates": 6,
                                              "n_similar": 1}], 8, TEST_SALT, "t")
    by = {}
    for it in items:
        by.setdefault(it.pair["pair_id"], []).append(it)
    for a, b in by.values():
        diff = [j for j, (x, y) in enumerate(zip(a.program["updates"], b.program["updates"])) if x != y]
        assert len(diff) == 1 and a.program["entries"] == b.program["entries"]
        # exactly one member's effective write is the moved update; the other answers a stale value
        hits = [m.dependency["effective"] == {"where": "update", "index": diff[0],
                                              "value": m.program["updates"][diff[0]][1]} for m in (a, b)]
        assert sorted(hits) == [False, True]


def test_phase_pad_changes_only_the_header():
    it = panel.build("kv_lookup", "dev", [{}], 1, TEST_SALT, "t")[0]
    p3 = kv.with_pad(it.program, 3)
    a0 = kv.assemble_item(it.program, it.tmpl, "python", "comment").text
    a3 = kv.assemble_item(p3, it.tmpl, "python", "comment").text
    assert a3.split("\n", 1)[1] == a0.split("\n", 1)[1]
    assert a3.split("\n", 1)[0] == a0.split("\n", 1)[0] + kv.PAD_UNIT * 3
    assert kv.interpret(p3) == kv.interpret(it.program)
