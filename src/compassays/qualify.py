"""Exact tokenizer qualification of answer slots.

For one item, language, format, channel and tokenizer, :func:`realize`
produces the exact prompt token IDs and, for every candidate in the closed
answer set, the canonical answer tokens, and checks that:

* the prompt tokens are an exact prefix of the tokenization of prompt+answer
  (the slot sits at a canonical token boundary), for every candidate;
* a complete answer followed by the channel's terminator keeps that boundary;
* the prompt detokenizes byte-for-byte to the prompt text (round trip);
* no control-token string occurs inside data text (anti-injection).

For raw comment slots the separating space can belong to the prompt (digits:
``# -> `` then ``7``) or to the answer (words: ``# ->`` then `` True``); the
placement that keeps every candidate canonical is chosen and recorded.

It also classifies the slot (``single_token``, ``distinct_first_token``,
``shared_prefix`` or ``first_char``), names the token class that would extend
an answer (for complete-answer scoring), and computes the QSA geometry of the
scored position and of the item's role spans.

Nothing here runs a model.
"""
from __future__ import annotations

import bisect
import hashlib
from dataclasses import dataclass

from . import qsa
from .channels import Prompt, control_strings, wrap
from .families import SCORING, get
from .item import Item
from .render import display, value_from_key

# ------------------------------------------------------------ token classes --

DIGITS = set(b"0123456789")
WORDCH = set(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


@dataclass(frozen=True)
class TokenClasses:
    """Token-ID classes derived from a tokenizer's exact piece bytes."""

    vocab_size: int
    digit_start: frozenset[int]
    word_start: frozenset[int]
    first_char: dict
    diagnostic: dict

    def extension(self, name: str) -> frozenset[int]:
        return {"digit": self.digit_start, "word": self.word_start, "none": frozenset()}[name]


_CLASS_CACHE: dict[str, TokenClasses] = {}


def token_classes(tok) -> TokenClasses:
    key = tok.fingerprint
    if key in _CLASS_CACHE:
        return _CLASS_CACHE[key]
    n = tok.vocab_size
    digit, word = set(), set()
    first = {c: set() for c in (")", "]", "}")}
    diag = {k: set() for k in ("markdown", "whitespace", "newline", "control", "empty")}
    for i in range(n):
        b = tok.piece(i)
        if not b:
            diag["empty"].add(i)
            continue
        c0 = b[0]
        if c0 in DIGITS:
            digit.add(i)
        if c0 in WORDCH:
            word.add(i)
        ch = chr(c0)
        if ch in first:
            first[ch].add(i)
        if ch in "*`#_":
            diag["markdown"].add(i)
        if ch in " \t":
            diag["whitespace"].add(i)
        if ch in "\r\n":
            diag["newline"].add(i)
        if b.startswith(b"<|") or b in (b"<think>", b"</think>"):
            diag["control"].add(i)
    tc = TokenClasses(n, frozenset(digit), frozenset(word),
                      {k: frozenset(v) for k, v in first.items()},
                      {k: frozenset(v) for k, v in diag.items()})
    _CLASS_CACHE[key] = tc
    return tc


# ------------------------------------------------------------- role spans ----

def role_spans(item: Item) -> dict[str, str]:
    """Map semantic roles to span names produced by the family's renderer."""
    f, dep, meta = item.family, item.dependency, item.pair
    out: dict[str, str] = {}
    if f == "kv_lookup":
        eff = dep["effective"]
        pre = "e" if eff["where"] == "entry" else "u"
        out["effective_key"] = f"{pre}{eff['index']}.key"
        out["effective_value"] = f"{pre}{eff['index']}.value"
        for k, s in enumerate(dep["stale"]):
            p = "e" if s["where"] == "entry" else "u"
            out[f"stale{k}_value"] = f"{p}{s['index']}.value"
        for k, s in enumerate(dep["similar"]):
            p = "e" if s["where"] == "entry" else "u"
            out[f"similar{k}_key"] = f"{p}{s['index']}.key"
            out[f"similar{k}_value"] = f"{p}{s['index']}.value"
        out["query_key"] = "query_key"
    elif f == "list_state":
        for role, si in meta.get("roles", {}).items():
            out[role] = f"s{si}"
        out["query_name"] = "query_name"
        if item.program["query"]["kind"] == "member":
            out["query_id"] = "query_id"
    elif f == "variable_tracing":
        for k, si in enumerate(meta["roles"]["chain"]):
            out[f"chain{k}"] = f"s{si}"
        out["query_var"] = "query_var"
    elif f == "induction":
        a, b = dep["cue_word_positions"]
        out["cue_first"] = f"w{a}"
        out["answer_source"] = f"w{dep['answer_first_occurrence']}"
        out["cue_current"] = f"w{b}"
    elif f == "bracket_closure":
        out["answer_opener"] = f"o{dep['answer_opener']}"
    return out


# --------------------------------------------------------------- realize -----

def _ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def _tokenize_prompt(prompt: Prompt, tok, extra: str = "") -> list[int]:
    if prompt.answer_join == "continue_data":
        return tok.encode(prompt.text + extra, False)
    if prompt.answer_join == "single_string":
        return tok.encode(prompt.text + extra, True)
    ids: list[int] = []
    for s in prompt.segments:
        ids += tok.encode(s.text, s.special)
    return ids


def _extension_class(kind: str, text: str) -> str:
    if not text:
        return "none"
    last = text[-1]
    if kind == "int" and last.isdigit():
        return "digit"
    if last.isalnum() or last == "_":
        return "word"
    return "none"


def realize(item: Item, language: str, fmt: str, channel: str, tok) -> dict:
    fam = get(item.family)
    asm = fam.assemble_item(item.program, item.tmpl, language, fmt)
    prompt = wrap(channel, asm)
    issues: list[str] = []
    ctrl = control_strings(channel)
    if any(c in asm.text for c in ctrl):
        issues.append("control_string_in_data")
    if not prompt.text.isascii():
        issues.append("non_ascii")

    scoring = SCORING[item.family]
    cand_keys = item.answer["candidates"]
    answers = {k: display(value_from_key(k), language, fmt if fmt != "chat" else "comment") for k in cand_keys}

    placements = ["none"]
    if prompt.answer_join == "continue_data" and prompt.separator:
        placements = ["prompt", "answer"]

    best = None
    for placement in placements:
        sep_prompt = prompt.separator if placement == "prompt" else ""
        sep_answer = prompt.separator if placement == "answer" else ""
        prompt_ids = _tokenize_prompt(prompt, tok, sep_prompt)
        n = len(prompt_ids)
        cands = {}
        for k, a in answers.items():
            atext = sep_answer + a
            if scoring == "first_char":
                full = _tokenize_prompt(prompt, tok, sep_prompt + atext)
                cands[k] = {"text": atext, "ids": [], "prefix_consistent": full[:n] == prompt_ids,
                            "terminator_consistent": True}
                continue
            if prompt.answer_join == "new_segment":
                ids = tok.encode(atext, False)
                term = tok.encode(prompt.terminator, prompt.terminator_special)
                cands[k] = {"text": atext, "ids": ids, "prefix_consistent": True,
                            "terminator_consistent": True, "terminator_ids": term}
                continue
            full = _tokenize_prompt(prompt, tok, sep_prompt + atext)
            consistent = full[:n] == prompt_ids
            ids = full[n:] if consistent else tok.encode(atext, False)
            full_t = _tokenize_prompt(prompt, tok, sep_prompt + atext + prompt.terminator)
            term_ok = consistent and full_t[: len(full)] == full
            cands[k] = {"text": atext, "ids": ids, "prefix_consistent": consistent,
                        "terminator_consistent": term_ok,
                        "terminator_ids": full_t[len(full):] if term_ok else None}
        n_ok = sum(c["prefix_consistent"] for c in cands.values())
        n_single = sum(len(c["ids"]) == 1 for c in cands.values())
        score = (n_ok, n_single, placement == "answer")
        if best is None or score > best[0]:
            best = (score, placement, prompt_ids, cands, sep_prompt)
    _, placement, prompt_ids, cands, sep_prompt = best

    if not all(c["prefix_consistent"] for c in cands.values()):
        issues.append("noncanonical_answer_boundary")
    if scoring != "first_char" and not all(c["terminator_consistent"] for c in cands.values()):
        issues.append("terminator_merges_with_answer")

    # slot class
    if scoring == "first_char":
        slot_class = "first_char"
    else:
        seqs = [tuple(c["ids"]) for c in cands.values()]
        if any(len(s) == 0 for s in seqs):
            issues.append("empty_candidate")
        firsts = [s[0] for s in seqs if s]
        if len(set(seqs)) != len(seqs):
            issues.append("candidates_collide")
        if all(len(s) == 1 for s in seqs) and len(set(firsts)) == len(firsts):
            slot_class = "single_token"
        elif len(set(firsts)) == len(firsts):
            slot_class = "distinct_first_token"
        else:
            slot_class = "shared_prefix"

    # round trip and span mapping
    prompt_text = prompt.text + sep_prompt
    pieces = [tok.piece(t) for t in prompt_ids]
    joined = b"".join(pieces)
    roundtrip = joined == prompt_text.encode()
    if not roundtrip:
        issues.append("prompt_roundtrip_mismatch")
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    ends = [s + len(p) for s, p in zip(starts, pieces)]

    def tok_range(a: int, b: int) -> tuple[int, int]:
        first = bisect.bisect_right(ends, a)
        last = bisect.bisect_left(starts, b) - 1
        return first, last

    q_rank = len(prompt_ids) - 1
    spans_geo = {}
    if roundtrip:
        for role, sname in role_spans(item).items():
            if sname not in asm.spans:
                continue
            a, b = asm.spans[sname]
            a += prompt.data_offset
            b += prompt.data_offset
            f_, l_ = tok_range(a, b)
            geo = qsa.span_geometry(f_, l_, q_rank)
            geo["span"] = sname
            geo["pieces"] = [tok.piece(t).decode("utf-8", "replace") for t in prompt_ids[f_:l_ + 1]]
            spans_geo[role] = geo

    correct = item.answer["value_key"]
    kind = item.answer["kind"]
    ext = "none" if scoring == "first_char" else _extension_class(kind, answers[correct])
    for c in cands.values():
        c["pieces"] = [tok.piece(t).decode("utf-8", "replace") for t in c["ids"]]
    qualified = not issues
    return {
        "realization_id": f"{item.item_id}|{language}|{fmt}|{channel}|{tok.name}",
        "item_id": item.item_id, "family": item.family, "split": item.split,
        "language": language, "format": fmt, "channel": channel,
        "tokenizer": tok.name, "tokenizer_fingerprint": tok.fingerprint,
        "prompt_ids": prompt_ids, "prompt_sha256": _ids_sha(prompt_ids), "n_prompt": len(prompt_ids),
        "separator_placement": placement,
        "scoring": scoring, "slot_class": slot_class, "extension_class": ext,
        "correct": correct, "candidates": cands,
        "terminator": prompt.terminator,
        "qsa": {**qsa.query_geometry(q_rank), "spans": spans_geo},
        "roundtrip_ok": roundtrip, "issues": issues, "slot_qualified": qualified,
    }


def compatible_formats(family: str) -> list[tuple[str, str]]:
    fam = get(family)
    return [(lang, f) for lang, fs in fam.formats.items() for f in fs]


# ---------------------------------------------------- block-phase control ----

def kv_phase_pads(item: Item, language: str, fmt: str, channel: str, tok, role: str = "effective_value") -> dict:
    """For a key-value item, the smallest header pad giving each 4-block phase
    of the role span's first token. Returns {phase: pad} plus the realized
    geometry per pad. Tokenizer- and channel-specific by construction."""
    from .families import kv_lookup

    if item.family != "kv_lookup":
        raise ValueError("phase pads apply to kv_lookup items")
    out: dict = {"by_pad": {}, "phase_to_pad": {}}
    for pad in range(kv_lookup.MAX_PAD + 1):
        variant = Item(**{**item.to_json(), "program": kv_lookup.with_pad(item.program, pad)})
        r = realize(variant, language, fmt, channel, tok)
        g = r["qsa"]["spans"].get(role)
        if g is None:
            continue
        out["by_pad"][pad] = {"first_phase": g["first_phase"], "pools": g["pools"],
                              "query_rank": r["qsa"]["query_rank"], "distance_tokens": g["distance_tokens"]}
        out["phase_to_pad"].setdefault(g["first_phase"], pad)
    return out

