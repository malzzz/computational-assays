# Computational Assays

Short, deterministic computational assays for language models: one decision at one answer position, scored from native log-probabilities rather than sampled text. The package generates controlled task panels, checks them with exact oracles, qualifies answer slots for a tokenizer, plans backend reads, and scores the resulting measurements.

**Current status: CPU instrument qualification only. No model inference has been run**, so this release contains no accuracy, calibration, or model-comparison results. Qwen4 is the first tokenizer and runtime target.

## Assay families

| Family | Computation | Controlled contrast or mechanistic hook |
| --- | --- | --- |
| `list_state` | Membership and length after creates, appends, removes, aliases, and copies | **Aliasing versus copying:** changing `b = a` to `b = a.copy()` flips the answer |
| `variable_tracing` | Digit-valued straight-line programs with reassignment and distractors | Full SSA dependency graph, including affected downstream variables and unaffected controls |
| `kv_lookup` | Last-write dictionary lookup at controlled distance | Identity versus sparse QSA regimes, four-token block phase, similar keys, and overwritten values |
| `induction` | Recover the successor from an earlier random word sequence | Positive control requiring context; random sequences block memorized n-gram shortcuts |
| `bracket_closure` | Close the innermost open bracket | Positive control for stack computation, with completed groups and string-literal decoys |

Each item has a program IR, an independent interpreter, an executable oracle, an explicit dependency graph, a closed candidate set, and a minimal pair whose controlled edit flips the answer. Named presets vary structure and difficulty without manually editing individual answers. Python and JavaScript renderings share the same underlying semantics.

## What has been verified

The 15 reference development panels contain **4,432 items and 25,968 successful executable oracle checks with zero failures**. Every rendering was executed in CPython or Node and checked against its independent interpreter.

| Family | Panels | Items | Executable oracle checks |
| --- | ---: | ---: | ---: |
| `list_state` | 3 | 1,440 | 8,640 |
| `variable_tracing` | 4 | 1,200 | 7,200 |
| `kv_lookup` | 4 | 1,216 | 7,296 |
| `induction` | 2 | 240 | 480 |
| `bracket_closure` | 2 | 336 | 2,352 |

The Hugging Face and pinned native llama.cpp tokenizers agreed on **27,904/27,904 prompt and candidate tokenizations** and all **248,320** piece byte strings. Raw completion and supported non-thinking chat had canonical answer boundaries throughout the reference panels. The historical chat cue makes word and Boolean answer boundaries non-canonical; digit answers are unaffected.

Source verification of the pinned runtime also established the QSA selection geometry: attention is the identity through query rank 2,050 and becomes sparse at rank 2,051. Which pools are selected in the sparse regime remains an inference-time measurement.

[Full qualification table](qualification/dev/SUMMARY.md) · [Backend read costs](qualification/dev/COST.md) · [QSA verification](docs/QSA_VERIFICATION.md)

## Install and test

The assay core is pure Python and requires Python 3.12 or later. The development environment uses [`uv`](https://docs.astral.sh/uv/), pytest, and the Hugging Face `tokenizers` package. Node is needed for JavaScript executable-oracle checks; a C++ build toolchain is needed only for the optional native tokenizer.

```bash
uv sync
uv run pytest                         # 114 tests, approximately 35 s
native/build.sh                       # optional pinned llama.cpp vocab-only tokenizer
```

Tests marked `tokenizer` or `native` require the corresponding local tokenizer assets. The package itself performs no model inference and never executes model-generated code. The only programs it executes are renderings of its own checked IR.

## Generate and qualify a panel

```bash
uv run compassays generate list_state --split dev --preset aliasing \
  --pairs 48 --name my-panel --out panels/scratch
uv run compassays verify panels/scratch/my-panel.items.jsonl
uv run compassays qualify panels/scratch/my-panel.items.jsonl \
  --tokenizer native --out R.jsonl --summary Q.json
```

Generation derives deterministic seeds with SplitMix64 and SHA-256. A ledger refuses salt reuse, and development and validation surface pools are disjoint. `verify` checks the oracles; `qualify` records exact prompt IDs, candidate IDs, answer boundaries, role spans, and QSA geometry without silently dropping problematic items.

`native/build.sh` supplies the pinned vocabulary-only tokenizer. The Hugging Face adapter is available through `tokenization.Tokenizer`; assay definitions, oracles, scoring, and measurements are backend-independent. Another model needs a tokenizer adapter and, when applicable, its own chat-channel definitions.

## Measure a model

A backend prefills the supplied prompt IDs and returns next-token logits at the answer position and, for multi-token answers, at selected continuation nodes. There is no sampling and no generated reasoning. The CLI supports offline request rounds:

```bash
uv run compassays requests R.jsonl --out jobs.jsonl
# The backend appends compassays.scoring.reduce(...) readings to readings.jsonl.
uv run compassays requests R.jsonl --readings readings.jsonl --out jobs.jsonl
# Repeat until the command reports "jobs": 0.
uv run compassays score --realizations R.jsonl --readings readings.jsonl \
  --panel panels/scratch/my-panel.items.jsonl --out S.jsonl --report report.json
uv run compassays compare S_python.jsonl S_javascript.jsonl --key item
```

For in-process backends, `scoring.ReadPlanner` supplies the same adaptive reads. `--exhaustive` reads every candidate-trie node instead.

Scoring separates two questions:

- **Accepted mass** is unconditional probability mass on complete, accepted answers. A condition is measurement-qualified only when mean accepted mass reaches **0.90 in every counterbalance cell**.
- **Conditional correctness** is the share of accepted-answer mass assigned to the correct candidate. Accuracy in a condition that fails the mass gate is not interpreted as a computation measurement.

Adaptive reads return bounds for unresolved candidates; the lower accepted-mass bound drives the gate. Correct-answer probability and greedy outcome remain exact. Difficulty curves, cross-language robustness, identifier renaming, channel effects, precision agreement, minimal-pair consistency, and QSA effects are reported as scientific measurements rather than hidden exclusion criteria.

See [channels, scoring, and gates](docs/MEASUREMENT.md) and the [native backend handoff](HANDOFF.md).

## Development and validation data

`panels/dev/` contains the reference development items and manifests. Rebuild them with:

```bash
scripts/make_reference_panels.sh
```

Validation panels are deliberately not pre-generated. Freeze the analysis on development data, then generate validation panels with fresh salts immediately before their run:

```bash
uv run compassays generate list_state --split validation --preset aliasing \
  --pairs 48 --name validation-panel --out panels/validation
```

Useful inspection and control commands include:

```bash
uv run compassays describe panels/dev/list_state-qual-dev.items.jsonl --index 0
uv run compassays align panels/dev/kv_lookup-budget-dev.items.jsonl \
  --out kv-phases.items.jsonl
```

## Repository map

```text
src/compassays/
  families/       five assay families, interpreters, and dependency graphs
  rng.py          deterministic seed derivation
  templates.py    disjoint development and validation surface pools
  render.py       shared comment, doctest, and chat rendering
  channels.py     raw, supported non-thinking chat, and historical cue channels
  tokenization.py Hugging Face and native llama.cpp tokenizer adapters
  qualify.py      answer-slot qualification and QSA geometry
  qsa.py          verified QSA selection geometry
  oracle_exec.py  sandboxed execution of package-rendered programs
  scoring.py      readings, complete-answer scoring, and adaptive read bounds
  measures.py     non-gating scientific measurements
  panel.py        panel construction, manifests, and seed ledger
  presets.py      named difficulty grids
  variants.py     identifier-renaming controls
  cli.py          compassays command-line interface
native/           pinned vocab-only tokenizer source and build script
panels/dev/       reference development panels and manifests
qualification/dev/ oracle, tokenizer, and read-cost summaries
tests/            pytest suite
```

[Assay specifications](docs/ASSAYS.md) · [Measurement contract](docs/MEASUREMENT.md) · [QSA verification](docs/QSA_VERIFICATION.md) · [Native inference handoff](HANDOFF.md)
