"""Collate verify + qualify summaries into one markdown table."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
print("# Reference dev panels: oracle verification and Qwen4 tokenizer qualification\n")
print("Tokenizer qualification is exact (no inference). `slot ok` counts realizations whose every candidate")
print("answer has a canonical, prefix-consistent, terminator-consistent tokenization; issues are listed by name.\n")
print("| panel | items | oracle checks | failures | tokenizers agree |")
print("|---|---:|---:|---:|---:|")
for v in sorted(d.glob("*.verify.json")):
    n = v.name[: -len(".verify.json")]
    vr = json.loads(v.read_text())
    q = d / f"{n}.qualify.json"
    qr = json.loads(q.read_text()) if q.exists() else {}
    ag = qr.get("tokenizer_agreement", {})
    n_items = sum(vr["balance"]["answers"].values())
    print(f"| {n} | {n_items} | {vr['n_checks']} | {vr['n_failures']} | {ag.get('agree', '?')}/{ag.get('agree', 0) + ag.get('disagree', 0)} |")
print()
print("| panel | condition (language/format/channel) | n | slot ok | slot classes | QSA regime | prompt tokens | issues |")
print("|---|---|---:|---:|---|---|---|---|")
for q in sorted(d.glob("*.qualify.json")):
    n = q.name[: -len(".qualify.json")]
    qr = json.loads(q.read_text())
    for cond, s in sorted(qr["conditions"].items()):
        lang, fmt, ch, tok = cond.split("|")
        if not tok.startswith("native"):
            continue
        cls = ", ".join(f"{k} {v}" for k, v in sorted(s["slot_class"].items()))
        reg = ", ".join(f"{k} {v}" for k, v in sorted(s["regime"].items()))
        iss = ", ".join(f"{k} {v}" for k, v in sorted(s["issues"].items())) or "none"
        print(f"| {n} | {lang}/{fmt}/{ch} | {s['n']} | {s['slot_qualified']} | {cls} | {reg} | "
              f"{s['n_prompt_min']}-{s['n_prompt_max']} | {iss} |")
