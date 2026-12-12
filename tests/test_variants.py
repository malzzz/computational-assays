"""Identifier renaming keeps the computation and answer, and stays in-split."""
import pytest

from compassays import oracle_exec, panel, variants
from compassays.templates import DICT_NAMES, LIST_NAMES, TRACE_NAMES

from conftest import TEST_SALT, has_node

POOLS = {"list_state": LIST_NAMES, "variable_tracing": TRACE_NAMES, "kv_lookup": DICT_NAMES}


@pytest.mark.parametrize("family", ["list_state", "variable_tracing", "kv_lookup"])
@pytest.mark.parametrize("split", ["dev", "validation"])
def test_rename(family, split):
    items = panel.build(family, split, [{}], 4, TEST_SALT, "ren")
    out = []
    for it in items:
        v = variants.rename(it)
        assert v.answer == it.answer and v.item_id != it.item_id
        assert v.annotations["variant_of"] == it.item_id
        assert set(v.annotations["mapping"].values()) <= set(POOLS[family][split])
        assert v.program != it.program
        out.append(v)
    rep = oracle_exec.verify(out, use_node=has_node())
    assert rep["n_failures"] == 0
