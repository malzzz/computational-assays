"""The IR interpreters agree with real Python and Node execution of every rendering."""
import pytest

from compassays import oracle_exec, panel
from compassays.presets import PRESETS

from conftest import TEST_SALT, has_node

CASES = [(fam, name) for fam, ps in PRESETS.items() for name in ps]


@pytest.mark.parametrize("family,preset", CASES)
def test_executable_oracle_agrees(family, preset):
    items = panel.build(family, "dev", PRESETS[family][preset], 3, TEST_SALT, "exec")
    rep = oracle_exec.verify(items, use_node=has_node())
    assert rep["n_failures"] == 0, rep["failures"][:3]
    assert rep["n_checks"] > len(items)


@pytest.mark.skipif(not has_node(), reason="node not installed")
def test_javascript_is_actually_checked():
    items = panel.build("list_state", "dev", [{}], 2, TEST_SALT, "exec")
    rep = oracle_exec.verify(items, use_node=True)
    assert rep["javascript_skipped"] == 0
    jobs = [lang for it in items for lang, _, _ in oracle_exec._jobs_for(it)]
    assert "javascript" in jobs


def test_wrong_answer_is_detected():
    it = panel.build("variable_tracing", "dev", [{}], 1, TEST_SALT, "exec")[0]
    good = it.answer["value_key"]
    bad = "int:" + str((int(good.split(":")[1]) + 1) % 10)
    it.answer = {**it.answer, "value_key": bad}
    rep = oracle_exec.verify([it], use_node=has_node())
    assert rep["n_failures"] > 0


def test_oracle_api_takes_items_not_strings():
    with pytest.raises((AttributeError, TypeError)):
        oracle_exec.verify(["print(1)"])
