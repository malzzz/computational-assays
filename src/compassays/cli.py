"""Command line: generate, verify, qualify, requests, score, compare, align, describe, qsa."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from . import oracle_exec, panel, presets, qsa, qualify, scoring
from .channels import CHANNELS, compatible
from .families import get


def _grid(args) -> list[dict]:
    if args.grid and args.preset:
        sys.exit("give --grid or --preset, not both")
    if args.preset:
        return presets.grid(args.family, args.preset)
    if args.grid:
        g = json.loads(args.grid)
        return g if isinstance(g, list) else [g]
    return [{}]


def cmd_generate(args) -> None:
    grid = _grid(args)
    if args.salt:
        salt = args.salt
    else:
        salt = panel.fresh_salt()
    items = panel.build(args.family, args.split, grid, args.pairs, salt, args.name)
    problems = panel.check_pairs(items)
    if problems:
        sys.exit("pair check failed: " + "; ".join(problems[:5]))
    m = panel.write_panel(items, Path(args.out), args.family, args.split, grid, args.pairs, salt, args.name,
                          use_ledger=not args.no_ledger)
    print(json.dumps({k: m[k] for k in ("panel", "family", "split", "salt", "n_items", "items_sha256")}, indent=2))


def cmd_verify(args) -> None:
    items = panel.load(args.panel)
    rep = oracle_exec.verify(items, use_node=not args.no_node)
    rep["pair_problems"] = panel.check_pairs(items)
    rep["balance"] = panel.balance(items)
    print(json.dumps(rep, indent=2))
    if rep["n_failures"] or rep["pair_problems"]:
        sys.exit(1)


def _conditions(family: str, channels: list[str], formats: list[str] | None, languages: list[str] | None):
    for lang, fmt in qualify.compatible_formats(family):
        if formats and fmt not in formats:
            continue
        if languages and lang not in languages:
            continue
        for ch in channels:
            if compatible(ch, fmt):
                yield lang, fmt, ch


def cmd_qualify(args) -> None:
    from .tokenization import open_tokenizer

    items = panel.load(args.panel)
    toks = [open_tokenizer(s) for s in args.tokenizer]
    channels = args.channels.split(",") if args.channels else list(CHANNELS)
    formats = args.formats.split(",") if args.formats else None
    languages = args.languages.split(",") if args.languages else None
    out = open(args.out, "w") if args.out else None
    summary: dict = {}
    agree = Counter()
    for it in items:
        for lang, fmt, ch in _conditions(it.family, channels, formats, languages):
            reals = [qualify.realize(it, lang, fmt, ch, t) for t in toks]
            if len(reals) > 1:
                ref = reals[0]
                same = all(r["prompt_ids"] == ref["prompt_ids"] and
                           all(r["candidates"][k]["ids"] == ref["candidates"][k]["ids"] for k in ref["candidates"])
                           for r in reals[1:])
                agree[same] += 1
            for r in reals:
                key = f"{lang}|{fmt}|{ch}|{r['tokenizer']}"
                s = summary.setdefault(key, {"n": 0, "slot_qualified": 0, "slot_class": Counter(), "issues": Counter(),
                                             "regime": Counter(), "n_prompt_min": None, "n_prompt_max": None})
                s["n"] += 1
                s["slot_qualified"] += r["slot_qualified"]
                s["slot_class"][r["slot_class"]] += 1
                s["regime"][r["qsa"]["regime"]] += 1
                for i in r["issues"]:
                    s["issues"][i] += 1
                s["n_prompt_min"] = min(r["n_prompt"], s["n_prompt_min"] or r["n_prompt"])
                s["n_prompt_max"] = max(r["n_prompt"], s["n_prompt_max"] or 0)
                if out:
                    out.write(json.dumps(r, sort_keys=True) + "\n")
    if out:
        out.close()
    rep = {"panel": args.panel, "tokenizers": [{"name": t.name, "fingerprint": t.fingerprint} for t in toks],
           "tokenizer_agreement": {"agree": agree[True], "disagree": agree[False]},
           "conditions": {k: {**v, "slot_class": dict(v["slot_class"]), "issues": dict(v["issues"]),
                              "regime": dict(v["regime"])} for k, v in summary.items()}}
    text = json.dumps(rep, indent=2)
    if args.summary:
        Path(args.summary).write_text(text + "\n")
    print(text)


def cmd_requests(args) -> None:
    """Backend jobs. Adaptive (default): call repeatedly, passing every
    readings file so far, until it reports 0 jobs. ``--exhaustive``: every
    trie node in one round."""
    from .qualify import token_classes
    from .tokenization import open_tokenizer

    tok = open_tokenizer(args.tokenizer)
    classes = token_classes(tok)
    prior: dict[str, list[dict]] = {}
    for path in args.readings or []:
        for line in open(path):
            x = json.loads(line)
            prior.setdefault(x["realization_id"], []).append(x)
    n_jobs = n_reads = n_done = skipped = 0
    with open(args.out, "w") as f:
        for line in open(args.realizations):
            r = json.loads(line)
            if r["tokenizer_fingerprint"] != tok.fingerprint:
                skipped += 1
                continue
            planner = scoring.ReadPlanner(r, classes, max_reads=args.max_reads, min_frontier=args.min_frontier,
                                          mass_tol=args.mass_tol, exhaustive=args.exhaustive,
                                          readings=prior.get(r["realization_id"], ()))
            nodes = planner.next_nodes()
            if not nodes:
                n_done += 1
                continue
            f.write(json.dumps(scoring.requests(r, nodes)) + "\n")
            n_jobs += 1
            n_reads += len(nodes)
    print(json.dumps({"jobs": n_jobs, "reads": n_reads, "realizations_complete": n_done,
                      "skipped_other_tokenizer": skipped, "out": args.out}))


def _condition(r: dict) -> str:
    return f"{r['family']}|{r['language']}|{r['format']}|{r['channel']}|{r['tokenizer']}"


def cmd_score(args) -> None:
    from . import measures
    from .qualify import token_classes
    from .tokenization import open_tokenizer

    items = {it.item_id: it for p in args.panel for it in panel.load(p)}
    reals = {}
    for line in open(args.realizations):
        r = json.loads(line)
        reals[r["realization_id"]] = r
    readings: dict = {}
    backend_meta = Counter()
    for line in open(args.readings):
        x = json.loads(line)
        readings[(x["realization_id"], tuple(x["continuation"]))] = x
        backend_meta[json.dumps(x.get("backend"), sort_keys=True)] += 1
    if len(backend_meta) > 1:
        sys.exit(f"readings mix backends: {list(backend_meta)}; score one backend at a time")
    tok = open_tokenizer(args.tokenizer)
    classes = token_classes(tok)
    scored, missing, incomplete = [], 0, 0
    other_tok = [rid for rid, r in reals.items() if r["tokenizer_fingerprint"] != tok.fingerprint]
    for rid in other_tok:
        del reals[rid]
    for rid, r in reals.items():
        try:
            s = scoring.score_readings(r, lambda n, rid=rid: readings[(rid, n)], classes)
        except KeyError:            # answer position never read
            missing += 1
            continue
        except ValueError:          # correct answer's path incomplete
            incomplete += 1
            continue
        s["condition"] = _condition(r)
        s["slot_qualified"] = r["slot_qualified"]
        s["issues"] = r["issues"]
        s["qsa_regime"] = r["qsa"]["regime"]
        s["prompt_sha256"] = r["prompt_sha256"]
        scored.append(s)
    with open(args.out, "w") as f:
        for s in scored:
            f.write(json.dumps(s, sort_keys=True) + "\n")
    report = {"backend": json.loads(next(iter(backend_meta))) if backend_meta else None,
              "n_scored": len(scored), "n_missing_readings": missing, "n_incomplete_readings": incomplete,
              "n_skipped_other_tokenizer": len(other_tok), "conditions": {}}
    by_cond: dict[str, list] = {}
    for s in scored:
        by_cond.setdefault(s["condition"], []).append(s)
    for cond, ss in sorted(by_cond.items()):
        report["conditions"][cond] = {
            "n": len(ss),
            "slot_unqualified": sum(not s["slot_qualified"] for s in ss),
            "reads": sum(s["n_backend_reads"] for s in ss),
            "max_mass_bound_width": max(s.get("accepted_mass_upper", s["accepted_mass"]) - s["accepted_mass"]
                                        for s in ss),
            "margin_inexact": sum(not s.get("margin_exact", True) for s in ss),
            "measurement_qualification": scoring.answer_mass_gate(ss, items, reals),
            "difficulty_curve": measures.difficulty_curve(ss, items),
            "pair_consistency": measures.pair_consistency(ss, items),
            "by_qsa_regime": {k: measures.by_level([s for s in ss if s["qsa_regime"] == k], items)
                              for k in sorted({s["qsa_regime"] for s in ss})},
        }
    text = json.dumps(report, indent=2, default=str)
    if args.report:
        Path(args.report).write_text(text + "\n")
    print(text if args.verbose else json.dumps(
        {c: {"n": v["n"], "gate": v["measurement_qualification"]["decision"],
             "ceiling": v["difficulty_curve"]["ceiling_accuracy"]} for c, v in report["conditions"].items()},
        indent=2))


def cmd_compare(args) -> None:
    from . import measures

    def load(path):
        return [json.loads(l) for l in open(path)]

    if args.key == "item":
        key = lambda s: s["item_id"]  # noqa: E731
    else:  # same item, language, format and channel; tokenizer/backend may differ
        key = lambda s: s["realization_id"].rsplit("|", 1)[0]  # noqa: E731
    a, b = load(args.a), load(args.b)
    rep = measures.agreement(a, b, key=key)
    if args.key == "slot":
        pa = {key(s): s.get("prompt_sha256") for s in a}
        rep["prompt_mismatches"] = sum(1 for s in b if key(s) in pa and pa[key(s)] != s.get("prompt_sha256"))
    print(json.dumps(rep, indent=2))


def cmd_align(args) -> None:
    from .item import Item, canonical_json
    from .families import kv_lookup
    from .tokenization import open_tokenizer

    tok = open_tokenizer(args.tokenizer)
    items = panel.load(args.panel)
    out = []
    for it in items:
        if it.family != "kv_lookup":
            continue
        res = qualify.kv_phase_pads(it, args.language, args.format, args.channel, tok, args.role)
        for phase in range(4):
            pad = res["phase_to_pad"].get(phase)
            if pad is None:
                continue
            d = it.to_json()
            d["item_id"] = f"{it.item_id}-ph{phase}"
            d["program"] = kv_lookup.with_pad(it.program, pad)
            d["annotations"] = {**it.annotations, "variant_of": it.item_id, "transform": "phase_pad",
                                "phase": phase, "pad": pad, "role": args.role,
                                "condition": [args.language, args.format, args.channel, tok.name]}
            out.append(Item(**d))
    Path(args.out).write_text("".join(canonical_json(i.to_json()) + "\n" for i in out))
    print(f"{len(out)} phase-controlled items -> {args.out}")


def cmd_describe(args) -> None:
    items = panel.load(args.panel)
    fam = get(items[0].family)
    it = items[args.index]
    print(json.dumps({k: v for k, v in it.to_json().items() if k not in ("dependency",)}, indent=2)[:4000])
    for lang, fmts in fam.formats.items():
        for f in fmts:
            a = fam.assemble_item(it.program, it.tmpl, lang, f)
            print(f"\n--- {lang} / {f} (separator {a.separator!r}) ---\n{a.text}")


def cmd_qsa(args) -> None:
    print(json.dumps({"pinned_commit": qsa.PINNED_COMMIT, "kpool": qsa.KPOOL, "top_k_tokens": qsa.TOP_K_TOKENS,
                      "budget_pools": qsa.BUDGET_POOLS, "max_identity_query_rank": qsa.MAX_IDENTITY_RANK,
                      "qsa_layers": list(qsa.QSA_LAYERS)}, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="compassays")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate a panel with a fresh, ledgered salt")
    g.add_argument("family")
    g.add_argument("--split", required=True, choices=["dev", "validation"])
    g.add_argument("--pairs", type=int, required=True, help="minimal pairs per difficulty level")
    g.add_argument("--preset")
    g.add_argument("--grid", help="JSON parameter overrides (object or list of objects)")
    g.add_argument("--name", required=True)
    g.add_argument("--salt", help="replay a recorded salt (default: fresh)")
    g.add_argument("--out", default="panels")
    g.add_argument("--no-ledger", action="store_true", help="do not record (scratch panels only)")
    g.set_defaults(fn=cmd_generate)

    v = sub.add_parser("verify", help="interpreter + executable oracles, pair and balance checks")
    v.add_argument("panel")
    v.add_argument("--no-node", action="store_true")
    v.set_defaults(fn=cmd_verify)

    q = sub.add_parser("qualify", help="exact tokenizer realization of every slot (no inference)")
    q.add_argument("panel")
    q.add_argument("--tokenizer", action="append", required=True, help="native[:gguf] or hf[:tokenizer.json]")
    q.add_argument("--channels")
    q.add_argument("--formats")
    q.add_argument("--languages")
    q.add_argument("--out", help="realizations JSONL")
    q.add_argument("--summary", help="summary JSON")
    q.set_defaults(fn=cmd_qualify)

    r = sub.add_parser("requests", help="backend jobs (prompt ids + continuations); adaptive rounds by default")
    r.add_argument("realizations")
    r.add_argument("--out", required=True)
    r.add_argument("--readings", action="append", help="readings from earlier rounds (repeatable)")
    r.add_argument("--exhaustive", action="store_true", help="read every trie node (exact, no bounds)")
    r.add_argument("--max-reads", type=int, default=24, help="read budget per realization (mandatory reads exempt)")
    r.add_argument("--min-frontier", type=float, default=1e-4, help="do not expand nodes less probable than this")
    r.add_argument("--mass-tol", type=float, default=1e-3, help="stop once unexpanded frontier mass is below this")
    r.add_argument("--tokenizer", default="native", help="tokenizer that produced the realizations")
    r.set_defaults(fn=cmd_requests)

    sc = sub.add_parser("score", help="score backend readings; report gate and measurements per condition")
    sc.add_argument("--realizations", required=True)
    sc.add_argument("--readings", required=True, help="JSONL of scoring.reduce() outputs from one backend")
    sc.add_argument("--panel", action="append", required=True, help="items JSONL (repeatable)")
    sc.add_argument("--tokenizer", default="native", help="tokenizer that produced the realizations")
    sc.add_argument("--out", required=True)
    sc.add_argument("--report")
    sc.add_argument("--verbose", action="store_true")
    sc.set_defaults(fn=cmd_score)

    cp = sub.add_parser("compare", help="agreement between two scored files (a measurement, not a gate)")
    cp.add_argument("a")
    cp.add_argument("b")
    cp.add_argument("--key", choices=["item", "slot"], default="item",
                    help="item: match items across languages/formats/channels; "
                         "slot: match identical prompts across backends (e.g. Q4_K_M vs BF16)")
    cp.set_defaults(fn=cmd_compare)

    a = sub.add_parser("align", help="key-value block-phase variants for one condition and tokenizer")
    a.add_argument("panel")
    a.add_argument("--tokenizer", default="native")
    a.add_argument("--language", default="python")
    a.add_argument("--format", default="comment")
    a.add_argument("--channel", default="raw")
    a.add_argument("--role", default="effective_value")
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_align)

    d = sub.add_parser("describe", help="print one item in every format")
    d.add_argument("panel")
    d.add_argument("--index", type=int, default=0)
    d.set_defaults(fn=cmd_describe)

    s = sub.add_parser("qsa", help="print the verified QSA constants")
    s.set_defaults(fn=cmd_qsa)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
