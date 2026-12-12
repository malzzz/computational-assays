"""Backend cost of the reference panels (native realizations): jobs, prefill
tokens and reads per channel, for exhaustive scoring and for the adaptive
planner's default budget (worst case: the budget is spent; best case: a model
that puts its mass on the correct answer needs only the mandatory reads)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

from compassays.scoring import _trie_nodes

MAX_READS = 24
d = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/realizations/dev")
tot = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
print("| panel | channel | jobs | prefill tokens | longest prompt | reads, exhaustive | reads, adaptive worst case | reads, adaptive best case |")
print("|---|---|---:|---:|---:|---:|---:|---:|")


def row(name, ch, a):
    print(f"| {name} | {ch} | {a[0]:,} | {a[1]:,} | {a[2]:,} | {a[3]:,} | {a[4]:,} | {a[5]:,} |")


for f in sorted(d.glob("*.realizations.jsonl")):
    acc = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for line in open(f):
        r = json.loads(line)
        if not r["tokenizer"].startswith("native"):
            continue
        n_trie = len(_trie_nodes(r))
        if r["scoring"] == "first_char":
            mandatory = 1
        else:
            correct_len = len(r["candidates"][r["correct"]]["ids"])
            longest = max(len(c["ids"]) for c in r["candidates"].values())
            mandatory = min(n_trie, (correct_len + 1) + longest)  # correct path + greedy path
        a = acc[r["channel"]]
        for i, v in enumerate((1, r["n_prompt"], 0, n_trie, min(n_trie, max(MAX_READS, mandatory)),
                               1 if r["scoring"] == "first_char" else correct_len + 1)):
            a[i] += v
        a[2] = max(a[2], r["n_prompt"])
    for ch, a in sorted(acc.items()):
        row(f.name.split(".")[0], ch, a)
        t = tot[ch]
        for i in (0, 1, 3, 4, 5):
            t[i] += a[i]
        t[2] = max(t[2], a[2])
for ch, a in sorted(tot.items()):
    row("**all**", ch, a)
