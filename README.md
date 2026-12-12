# computational-assays

These are short, deterministic computational assays for language models: one
decision at one position, scored from native log-probabilities. The package
generates them, checks them against exact oracles, and qualifies them for a
given tokenizer. It is independent of Vivisection and MRI, and the assay
definitions are independent of any inference backend. Qwen4 is the first
target. Two pieces are model-specific:

- a tokenizer, for which `tokenization.Tokenizer` is the whole interface;
- the chat channels in `channels.py`.

Inkling and Alchemical Rabbit need their own versions of both. The items,
oracles, scoring and measurements are shared. The value words were curated to
be single tokens for Qwen4. On other tokenizers some will be multi-token, and
complete-answer scoring handles that unchanged.

The package runs on CPU only. **It never runs model inference and never
executes model-generated code.** The only code it executes is code it rendered
itself from its own IR, to check the oracles.

**Primary assays:**

| family | computation | relational / mechanistic hook |
|---|---|---|
| `list_state` | list membership and length after creates, appends, removes, aliases and copies | **aliasing vs copying**: one statement, `b = a` vs `b = a.copy()`, flips the answer |
| `variable_tracing` | digit-valued straight-line programs | the full SSA graph; for any assignment, every affected downstream variable and the unaffected controls |
| `kv_lookup` | last-write dictionary lookup at a controlled distance | below vs above the QSA budget, 4-token block phase, similar distractor keys, overwritten values |

**Positive controls:** `induction` and `bracket_closure`.

**Details:** [docs/ASSAYS.md](docs/ASSAYS.md),
[docs/MEASUREMENT.md](docs/MEASUREMENT.md),
[docs/QSA_VERIFICATION.md](docs/QSA_VERIFICATION.md), and the handoff:
[HANDOFF.md](HANDOFF.md).

## Requirements map

| requirement | where |
|---|---|
| exact or independently implemented oracles | `families/*.interpret` (IR interpreters), plus `oracle_exec` running every rendering in CPython and Node |
| explicit dependency graphs | `families/*.dependency`, stored on every item |
| counterbalanced minimal pairs | every item has a pair partner with a flipped answer; factor cells are enumerated per level (`panel.balance`) |
| programmatic difficulty | family parameters; named grids in `presets.py` |
| fresh seeds, disjoint validation templates | `panel.fresh_salt` + `seeds/ledger.jsonl` (salt reuse refused); disjoint dev/validation pools (`templates.py`) |
| exact tokenizer qualification of answer slots | `qualify.realize` (HF and pinned native llama.cpp vocabularies) |
| unconditional mass vs conditional correctness | `scoring`: `accepted_mass` vs `p_correct_conditional` |
| native complete-answer scoring | `scoring`: `p_complete = p_seq · (1 − p_extension)` over the candidate trie; adaptive reads (`ReadPlanner`) with exact mass bounds |
| raw vs supported non-thinking chat vs historical cue | `channels.py`: `raw`, `chat_nothink`, `chat_cue_historical` |
| 90% mass = measurement qualification; the rest are measurements | `scoring.answer_mass_gate`, `measures.py` |
| QSA budget verified in the pinned runtime | `qsa.py`, [docs/QSA_VERIFICATION.md](docs/QSA_VERIFICATION.md) |

## Use

```bash
uv sync                                   # Python 3.13, tokenizers, pytest
native/build.sh                           # optional: pinned llama.cpp vocab-only tokenizer (CPU)
uv run pytest                             # 114 tests, ~35 s

uv run compassays generate list_state --split dev --preset aliasing --pairs 48 --name my-panel --out panels/scratch
uv run compassays verify panels/scratch/my-panel.items.jsonl
uv run compassays qualify panels/scratch/my-panel.items.jsonl --tokenizer native --out R.jsonl --summary Q.json
uv run compassays requests R.jsonl --out jobs.jsonl                    # backend input, adaptive round 1
#   ... backend appends readings (compassays.scoring.reduce) to readings.jsonl, then repeat
uv run compassays requests R.jsonl --readings readings.jsonl --out jobs.jsonl   # until "jobs": 0
#   (or drive scoring.ReadPlanner in-process; --exhaustive reads every trie node at once)
uv run compassays score --realizations R.jsonl --readings readings.jsonl \
    --panel panels/scratch/my-panel.items.jsonl --out S.jsonl --report report.json
uv run compassays compare S_python.jsonl S_javascript.jsonl --key item
uv run compassays align panels/scratch/kv.items.jsonl --out kv-phases.items.jsonl   # block-phase variants
uv run compassays describe panels/scratch/my-panel.items.jsonl --index 0
```

`scripts/make_reference_panels.sh` rebuilds the reference dev panels in
`panels/dev/`, with verification and qualification summaries in
`qualification/dev/`, notably `SUMMARY.md`. Validation panels are
deliberately not pre-generated. Generate them with a fresh salt immediately
before the run that uses them.

## Layout

```
src/compassays/
  families/      list_state, variable_tracing, kv_lookup, induction, bracket_closure
  rng.py         SplitMix64 + SHA-256 seed derivation (no Python `random`)
  templates.py   disjoint dev/validation surface pools; Qwen4-curated words
  render.py      shared rendering (comment, doctest, chat)
  channels.py    raw / chat_nothink / chat_cue_historical prompt construction
  tokenization.py HF tokenizer.json and native llama.cpp vocab-only tokenizers
  qualify.py     exact slot qualification, QSA geometry, block-phase pads
  qsa.py         verified QSA selection geometry
  oracle_exec.py sandboxed CPython / Node execution of package-rendered programs
  scoring.py     readings, complete-answer scoring, answer-mass gate
  measures.py    non-gating scientific measurements
  panel.py       panel building, ledger, manifests
  presets.py     named difficulty grids
  variants.py    identifier renaming (surface robustness)
  cli.py         `compassays`
native/          batch_tokenize.cpp (pinned llama.cpp, vocab_only), build.sh
tests/           pytest suite (markers: tokenizer, native)
```
