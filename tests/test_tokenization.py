"""Exact Qwen4 tokenizer qualification of answer slots (no inference)."""
import pytest

from compassays import panel, qualify
from compassays.families import PRIMARY
from compassays.templates import split_words

from conftest import TEST_SALT

pytestmark = pytest.mark.tokenizer


def test_curated_words_are_single_tokens(hf_tok):
    for w in split_words("dev") + split_words("validation"):
        assert len(hf_tok.encode(" " + w, False)) == 1, w
        assert len(hf_tok.encode(w, False)) == 1, w


def test_digits_and_booleans(hf_tok):
    for d in "0123456789":
        assert len(hf_tok.encode(d, False)) == 1
    assert len(hf_tok.encode(" True", False)) == len(hf_tok.encode(" False", False)) == 1
    assert len(hf_tok.encode("true", False)) == len(hf_tok.encode("false", False)) == 1


@pytest.mark.parametrize("family", list(PRIMARY) + ["induction", "bracket_closure"])
def test_raw_slots_qualify(hf_tok, family):
    items = panel.build(family, "dev", [{}], 6, TEST_SALT, "tok")
    for it in items:
        for lang, fmt in qualify.compatible_formats(family):
            if fmt == "chat":
                continue
            r = qualify.realize(it, lang, fmt, "raw", hf_tok)
            assert r["slot_qualified"], (it.item_id, lang, fmt, r["issues"])
            assert not r["issues"], (it.item_id, lang, fmt, r["issues"])


@pytest.mark.parametrize("family", ["list_state", "variable_tracing", "kv_lookup"])
def test_supported_nothink_slots_qualify(hf_tok, family):
    items = panel.build(family, "dev", [{}], 4, TEST_SALT, "tok")
    for it in items:
        for lang, fmt in qualify.compatible_formats(family):
            if fmt != "chat":
                continue
            r = qualify.realize(it, lang, fmt, "chat_nothink", hf_tok)
            assert r["slot_qualified"] and not r["issues"], (it.item_id, r["issues"])
            assert all(c["terminator_ids"] == [248046] for c in r["candidates"].values())


def test_historical_cue_word_boundary_is_flagged(hf_tok):
    it = panel.build("list_state", "dev", [{"query": "member"}], 1, TEST_SALT, "tok")[0]
    r = qualify.realize(it, "python", "chat", "chat_cue_historical", hf_tok)
    assert "noncanonical_answer_boundary" in r["issues"]
    it = panel.build("variable_tracing", "dev", [{}], 1, TEST_SALT, "tok")[0]
    r = qualify.realize(it, "python", "chat", "chat_cue_historical", hf_tok)
    assert "noncanonical_answer_boundary" not in r["issues"]


def test_spans_map_to_tokens(hf_tok):
    it = panel.build("kv_lookup", "dev", [{"n_similar": 2}], 1, TEST_SALT, "tok")[0]
    r = qualify.realize(it, "python", "comment", "raw", hf_tok)
    ids = r["prompt_ids"]
    for role in ("effective_value", "query_key"):
        span = r["qsa"]["spans"][role]
        text = b"".join(hf_tok.piece(i) for i in ids[span["first"]:span["last"] + 1]).decode()
        assert text.strip(" '\"").startswith(it.dependency["effective"]["value"] if role == "effective_value"
                                             else it.program["query"]["key"][:1])


@pytest.mark.native
def test_hf_and_native_agree(hf_tok, native_tok):
    for fam in ("list_state", "variable_tracing", "kv_lookup", "bracket_closure"):
        for it in panel.build(fam, "dev", [{}], 2, TEST_SALT, "tok"):
            for lang, fmt in qualify.compatible_formats(fam):
                for ch in (["raw"] if fmt != "chat" else ["chat_nothink", "chat_cue_historical"]):
                    a = qualify.realize(it, lang, fmt, ch, hf_tok)
                    b = qualify.realize(it, lang, fmt, ch, native_tok)
                    assert a["prompt_ids"] == b["prompt_ids"]
                    assert {k: v["ids"] for k, v in a["candidates"].items()} == \
                           {k: v["ids"] for k, v in b["candidates"].items()}


def test_kv_budget_levels_sit_clear_of_the_identity_limit(hf_tok):
    """Levels 0-3 below and 4-7 above query rank 2050, with margin, in every format and channel."""
    from compassays import qsa
    from compassays.channels import CHANNELS, compatible, wrap
    from compassays.families import kv_lookup
    from compassays.presets import grid
    from compassays.qualify import _tokenize_prompt

    items = panel.build("kv_lookup", "dev", grid("kv_lookup", "budget"), 1, TEST_SALT, "budget")
    for it in items:
        lv = it.params["level"]
        for lang, fmt in qualify.compatible_formats("kv_lookup"):
            for ch in CHANNELS:
                if not compatible(ch, fmt):
                    continue
                prompt = wrap(ch, kv_lookup.assemble_item(it.program, it.tmpl, lang, fmt))
                q = len(_tokenize_prompt(prompt, hf_tok)) - 1 + 1  # +1 for a separator in the prompt
                if lv < 4:
                    assert q <= qsa.MAX_IDENTITY_RANK - 300, (lv, lang, fmt, ch, q)
                else:
                    assert q >= qsa.MAX_IDENTITY_RANK + 300, (lv, lang, fmt, ch, q)
