"""Panels: counterbalanced minimal-pair item sets with fresh, recorded seeds.

A panel is generated from (family, split, difficulty grid, pairs per level,
salt). The salt is drawn fresh from ``os.urandom`` when a panel is created
and recorded in ``seeds/ledger.jsonl``; the ledger refuses to reuse a salt,
so no two panels (in particular no dev and validation panels) share a seed.
Given the salt, generation is bit-for-bit reproducible
(:func:`compassays.rng.DetRNG` does not depend on Python's ``random``).

Within each difficulty level, pairs cycle through the full factorial of the
family's counterbalancing factors in a seeded order, so every factor cell is
filled equally (up to the remainder).
"""
from __future__ import annotations

import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path

from .families import FAMILIES, SCORING, get
from .item import Item, answer_spec, canonical_json, content_hash
from .rng import DetRNG, derive_seed

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "seeds" / "ledger.jsonl"
ABBREV = {"list_state": "ls", "variable_tracing": "vt", "kv_lookup": "kv", "induction": "in", "bracket_closure": "bc"}


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py"))}


def _cells(rng: DetRNG, fac: dict[str, list]) -> list[dict]:
    keys = sorted(fac)
    cells = [dict(zip(keys, combo)) for combo in itertools.product(*(fac[k] for k in keys))]
    rng.shuffle(cells)
    return cells


def build(family: str, split: str, grid: list[dict], pairs_per_level: int, salt: str, panel: str) -> list[Item]:
    fam = get(family)
    root = derive_seed("panel", family, split, panel, salt)
    items: list[Item] = []
    idx = 0
    for li, overrides in enumerate(grid):
        unknown = set(overrides) - set(fam.defaults)
        if unknown:
            raise ValueError(f"unknown {family} parameters {sorted(unknown)}")
        params = {**fam.defaults, **overrides}
        lrng = DetRNG(derive_seed(root, "level", li))
        cells = _cells(lrng.child("cells"), fam.factors(params))
        for i in range(pairs_per_level):
            cell = cells[i % len(cells)]
            seed = derive_seed(root, "level", li, "pair", i)
            prog_a, prog_b, meta, tmpl = fam.generate_pair(DetRNG(seed), split, params, cell)
            pair_hash = content_hash([family, split, prog_a, prog_b, tmpl.to_json()])[:12]
            pair_id = f"{ABBREV[family]}-{split[:3]}-{pair_hash}"
            for role, prog in (("a", prog_a), ("b", prog_b)):
                item_id = f"{pair_id}-{role}"
                items.append(Item(
                    item_id=item_id, family=family, split=split, panel=panel, index=idx, seed=seed,
                    params={**params, "level": li}, template=tmpl.to_json(), program=prog,
                    answer=answer_spec(fam, prog, SCORING[family]),
                    pair={"pair_id": pair_id, "role": role, "partner_id": f"{pair_id}-{'b' if role == 'a' else 'a'}",
                          "cell": cell, **meta},
                    dependency=fam.dependency(prog),
                ))
                idx += 1
    return items


# ------------------------------------------------------------------ ledger --

def ledger_entries() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]


def fresh_salt() -> str:
    used = {e["salt"] for e in ledger_entries()}
    while True:
        s = os.urandom(16).hex()
        if s not in used:
            return s


def record(manifest: dict) -> None:
    for e in ledger_entries():
        if e["salt"] == manifest["salt"] and e["panel"] != manifest["panel"]:
            raise ValueError(f"salt already used by panel {e['panel']}")
        if e["panel"] == manifest["panel"] and e["salt"] != manifest["salt"]:
            raise ValueError(f"panel name {manifest['panel']} already recorded with another salt")
        if e["panel"] == manifest["panel"] and e["salt"] == manifest["salt"]:
            if e["items_sha256"] != manifest["items_sha256"]:
                raise ValueError("regenerated panel differs from its ledger record")
            return  # an identical regeneration
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({k: manifest[k] for k in ("panel", "family", "split", "salt", "items_sha256",
                                                     "n_items", "created_utc")}, sort_keys=True) + "\n")


def write_panel(items: list[Item], out_dir: Path, family: str, split: str, grid: list[dict],
                pairs_per_level: int, salt: str, panel: str, use_ledger: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [canonical_json(it.to_json()) for it in items]
    body = "\n".join(lines) + "\n"
    items_path = out_dir / f"{panel}.items.jsonl"
    items_path.write_text(body)
    manifest = {
        "schema": "compassays.panel/1",
        "panel": panel, "family": family, "split": split, "salt": salt,
        "root_seed": derive_seed("panel", family, split, panel, salt),
        "grid": grid, "pairs_per_level": pairs_per_level, "n_items": len(items),
        "items_file": items_path.name,
        "items_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "source_sha256": source_hashes(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "balance": balance(items),
    }
    (out_dir / f"{panel}.manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if use_ledger:
        record(manifest)
    return manifest


def load(path: str | Path) -> list[Item]:
    return [Item.from_json(json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------- balance ---

def balance(items: list[Item]) -> dict:
    """Answer distribution overall, by pair role, and factor-cell counts per level."""
    out: dict = {"answers": {}, "answers_by_role": {"a": {}, "b": {}}, "cells_by_level": {}}
    for it in items:
        k = it.answer["value_key"]
        out["answers"][k] = out["answers"].get(k, 0) + 1
        r = it.pair["role"]
        out["answers_by_role"][r][k] = out["answers_by_role"][r].get(k, 0) + 1
        if r == "a":
            lv = str(it.params["level"])
            ck = canonical_json(it.pair["cell"])
            out["cells_by_level"].setdefault(lv, {})
            out["cells_by_level"][lv][ck] = out["cells_by_level"][lv].get(ck, 0) + 1
    out["answers"] = dict(sorted(out["answers"].items()))
    return out


def check_pairs(items: list[Item]) -> list[str]:
    """Every pair has two members with different answers and identical params."""
    problems = []
    by_pair: dict[str, list[Item]] = {}
    for it in items:
        by_pair.setdefault(it.pair["pair_id"], []).append(it)
    for pid, members in by_pair.items():
        if sorted(m.pair["role"] for m in members) != ["a", "b"]:
            problems.append(f"{pid}: roles {[m.pair['role'] for m in members]}")
            continue
        a, b = sorted(members, key=lambda m: m.pair["role"])
        if a.answer["value_key"] == b.answer["value_key"]:
            problems.append(f"{pid}: answers do not differ")
        if a.params != b.params or a.template != b.template:
            problems.append(f"{pid}: members differ outside the program")
    return problems


def families() -> list[str]:
    return sorted(FAMILIES)
