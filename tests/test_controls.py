"""Positive controls: induction and bracket closure."""
from compassays import panel
from compassays.families import bracket_closure as bc
from compassays.families import induction as ind
from compassays.presets import grid

from conftest import TEST_SALT


def test_induction_answer_is_successor_of_first_occurrence():
    items = panel.build("induction", "dev", grid("induction", "curve"), 6, TEST_SALT, "t")
    assert panel.check_pairs(items) == []
    for it in items:
        words = ind.assemble_item(it.program, it.tmpl, "text", "plain").text.split(" ")
        first = words.index(words[-1])
        assert "str:" + words[first + 1] == it.answer["value_key"]


def test_bracket_answer_is_innermost_open_closer():
    p = {"open": [{"kind": "call", "name": "f"}, {"kind": "list"}],
         "levels": [[], [{"kind": "paren", "items": ["a", "b"]}]], "atom": "x"}
    assert bc.interpret(p) == "]"
    text = bc.assemble_item(p, None, "python", "plain").text
    assert text == "value = f([(a, b), x"


def test_bracket_dict_levels_render_keys():
    p = {"open": [{"kind": "dict", "keys": ["ab", "cd"]}, {"kind": "call", "name": "g"}],
         "levels": [["y"], []], "atom": "x"}
    assert bc.assemble_item(p, None, "python", "plain").text == "value = {'ab': y, 'cd': g(x"


def test_bracket_closed_groups_precede_slot():
    items = panel.build("bracket_closure", "dev", [{"depth": 4, "n_closed": 2}], 10, TEST_SALT, "t")
    assert panel.check_pairs(items) == []
    for it in items:
        assert it.dependency["closed_groups_after_innermost"] == 2
