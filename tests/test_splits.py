"""Dev and validation never share a surface template; seeds are fresh and ledgered."""
import json

import pytest

from compassays import panel, templates
from compassays.families import FAMILIES, get
from compassays.templates import (CHAT_INSTRUCTIONS, DICT_NAMES, HEADERS, LIST_NAMES, TRACE_NAMES,
                                  contraction_safe, split_words)

from conftest import TEST_SALT


def test_explicit_pools_are_disjoint():
    for pools in (LIST_NAMES, TRACE_NAMES, DICT_NAMES, CHAT_INSTRUCTIONS):
        assert not set(pools["dev"]) & set(pools["validation"])
    for lang in HEADERS:
        assert not set(HEADERS[lang]["dev"]) & set(HEADERS[lang]["validation"])


def test_word_partition_is_disjoint_and_contraction_safe():
    d, v = set(split_words("dev")), set(split_words("validation"))
    assert d and v and not d & v
    assert all(contraction_safe(w) for w in d | v)
    # prefix-free: complete answers never nest
    words = sorted(d | v)
    assert not any(a != b and b.startswith(a) for a in words for b in words)


def _surface(items):
    """Every surface token an item exposes: identifiers, IDs, keys, values, header, wording."""
    out = set()
    for it in items:
        fam = get(it.family)
        for lang, fmts in fam.formats.items():
            if "chat" in fmts:
                text = fam.assemble_item(it.program, it.tmpl, lang, "chat").text
                out.add(("instruction", text.split("\n\n")[0]))
        t = it.tmpl
        if it.family != "induction":
            out.add(("header", t.header("python")))
        prog = json.dumps(it.program)
        for tok in __import__("re").findall(r"[A-Za-z_][A-Za-z0-9_]*", prog):
            out.add(("ident", tok))
    return out


@pytest.mark.parametrize("family", ["list_state", "variable_tracing", "kv_lookup", "induction"])
def test_generated_panels_share_no_surface_tokens(family):
    dev = panel.build(family, "dev", [{}], 24, TEST_SALT, "dev-probe")
    val = panel.build(family, "validation", [{}], 24, TEST_SALT, "val-probe")
    # IR field names and op names are structural, not surface: drop them
    structural = {"statements", "op", "name", "ids", "id", "src", "query", "kind", "member", "len", "create",
                  "append", "remove", "pop", "alias", "copy", "copy_style", "method", "var", "expr", "const",
                  "c", "add", "sub", "sum", "a", "b", "dict", "pad", "entries", "updates", "key", "seq", "gap",
                  "upto", "constructor", "slice"}
    s_dev = {x for x in _surface(dev) if not (x[0] == "ident" and x[1] in structural)}
    s_val = {x for x in _surface(val) if not (x[0] == "ident" and x[1] in structural)}
    assert not s_dev & s_val, sorted(s_dev & s_val)[:10]


def test_key_codes_and_ids_follow_hash_partition():
    items = panel.build("kv_lookup", "validation", [{}], 8, TEST_SALT, "p")
    for it in items:
        for k, v in it.program["entries"]:
            assert templates.hash_split("key", k) == "validation"
            assert templates.hash_split("word", v) == "validation"
    items = panel.build("list_state", "dev", [{}], 8, TEST_SALT, "p")
    for it in items:
        for st in it.program["statements"]:
            for x in st.get("ids", []) + ([st["id"]] if "id" in st else []):
                assert templates.hash_split("code", x) == "dev"


def test_fresh_salts_and_ledger(tmp_path):
    s1, s2 = panel.fresh_salt(), panel.fresh_salt()
    assert s1 != s2 and len(s1) == 32
    items = panel.build("list_state", "dev", [{}], 2, s1, "ledger-a")
    panel.write_panel(items, tmp_path, "list_state", "dev", [{}], 2, s1, "ledger-a")
    # identical regeneration is accepted, salt reuse by another panel is refused
    panel.write_panel(items, tmp_path, "list_state", "dev", [{}], 2, s1, "ledger-a")
    items_b = panel.build("list_state", "validation", [{}], 2, s1, "ledger-b")
    with pytest.raises(ValueError, match="salt already used"):
        panel.write_panel(items_b, tmp_path, "list_state", "validation", [{}], 2, s1, "ledger-b")
    assert panel.fresh_salt() != s1


def test_same_salt_reproduces_bit_for_bit():
    for fam in FAMILIES:
        a = panel.build(fam, "dev", [{}], 6, TEST_SALT, "repro")
        b = panel.build(fam, "dev", [{}], 6, TEST_SALT, "repro")
        assert [x.to_json() for x in a] == [x.to_json() for x in b]
        c = panel.build(fam, "dev", [{}], 6, "f" * 32, "repro")
        assert [x.item_id for x in a] != [x.item_id for x in c]
