# Assay families

Every family follows the same contract (`compassays.item.Family`):

- a JSON **program IR** that is the single source of truth;
- an independent **interpreter** (`interpret`) giving the exact answer;
- an **executable oracle**: every rendering of the IR is run in real
  CPython or Node, which must print the interpreter's answer (`oracle_exec`);
- an explicit **dependency graph** (`dependency`);
- a **minimal pair** per item. The two members differ in one controlled edit
  and have different answers;
- **programmatic difficulty** through parameters, with named grids in
  `compassays.presets`;
- a **closed candidate set** for scoring (`candidates`).

All five families draw names, IDs, keys, words, headers and chat wording from
disjoint dev and validation pools (`templates.py`).

| family | priority | answer set | scoring | formats |
|---|---|---|---|---|
| `list_state` | primary | `True`/`False`, or a length 0–9 | canonical | py comment, py doctest, js comment, chat (py/js) |
| `variable_tracing` | primary | digits 0–9 | canonical | same |
| `kv_lookup` | primary | every value in the program | canonical (complete answer) | same |
| `induction` | positive control | the sequence words | canonical | raw text |
| `bracket_closure` | positive control | `)` `]` `}` | first character | py, js (raw) |

## list_state: list state, aliasing versus copying

```python
# quick check
crew = ['XJEH', 'EROM', 'USNE']
lineup = ['EYWM', 'EHWI', 'ETGY']
crew.remove('USNE')
lineup.remove('ETGY')
shelf = crew            # pair member b: shelf = crew.copy()
crew.append('EHWI')
shelf.append('NEAS')
print('EHWI' in shelf)  # -> True        (b: False)
```

- **Semantics.** Python and JavaScript reference semantics. `alias` binds a
  name to the same object. `copy` makes a new object in one of three styles:
  `.copy()`/`.slice()`, `list(x)`/`Array.from(x)`, or `x[:]`/`[...x]`.
  Re-creating a name rebinds it, and its aliases keep the old object.
- **Queries.** `member` (`'ID' in x`, `.includes`) or `len`
  (`len(x)`, `.length`). Lists stay at 9 or fewer elements, so lengths are one
  digit.
- **Interpreter.** It tracks object identity and records each statement's
  provenance.
- **Dependency output:**
  - `statement_provenance`;
  - `query_relevant` and `query_irrelevant` statements. The relevant ones are
    the statements that created or mutated the queried object, through any
    alias;
  - `aliases_of_query_object`;
  - final contents per name;
  - a per-statement trace.

**Pair axes:**

- `binding` is the relational-state contrast. Alias and copy differ in one
  statement, and the critical append or remove then goes through the source
  name.
- `receiver`: the critical operation is applied to the queried list or to an
  unrelated list.
- `query_target`: the program is the same, and the query asks about the
  critical ID or a control ID of opposite truth. The control is either
  mentioned in the program or never mentioned.

**Counterbalanced factors:**

- the critical operation (append or remove);
- pair-role order;
- the control category.

The other list holds a decoy copy of the critical ID (`decoy_in_other`), so
"was this ID ever mentioned" can't solve the item.

**Difficulty knobs:**

- `alias_depth`: chains `b = a; c = b`;
- `rebind_source`: rebinds the source after aliasing;
- `n_pre_ops`, `n_post_ops` and `n_other_ops`: noise operations;
- `n_initial`;
- `copy_style`.

**Presets:**

- `qual`: no noise, one level per axis;
- `aliasing`: depth 1–3, rebinding, len queries;
- `curve`: 0 to 4 noise operations per site.

## variable_tracing: variable tracing with downstream sets

```python
# state update
h = 2
m = h - 2
k = m + 5        # distractor reading the chain
b = h - 2        # pair member b: b = h - 1
a = b
print(a)  # -> 0  (b: 1)
```

- **IR.** Single-assignment operations `const`, `copy`, `+c`, `-c` and `a+b`.
  Every intermediate value lies in 0–9, so every answer is one digit.
- **Generation.** Programs are generated as SSA graphs. They are then placed
  in a random topological order with liveness-based name reuse, so variables
  get reassigned (`reuse`, `self_update`).
- **Dependency graph** (`dependency`):
  - SSA nodes with their reads;
  - `query_ancestors` and `query_independent`;
  - `downstream[k]` for every statement `k`.

**Downstream analysis.** This answers the directive's "all downstream
variables affected by an assignment, with unaffected controls".
`downstream(program, k)` returns:

- the structurally dependent statements;
- `final_affected`: every variable whose final value depends on statement `k`;
- `final_unaffected`: the control variables.

All operations are injective in each argument, so structural reachability and
counterfactual re-execution (`counterfactual(program, k, delta)`) agree
exactly. The tests assert this for every statement of every item in every
preset.

**Pair axes:**

- `constant`: one chain constant changes. `edit_step` pins which step, for
  designs that need temporal specificity.
- `source`: one chain statement reads a different variable.

The correct answer of member a is balanced exactly over 0–9.

**Difficulty knobs:**

- `chain_depth`;
- `n_distractors`;
- `distractor_reads_chain`: distractors can be downstream of chain statements
  without feeding the query;
- `reuse` and `self_update`;
- `ops` and `sum_prob`.

**Presets:**

- `qual`;
- `curve`: depth 1, 2, 3, 5, 8;
- `distractors`: 0–12;
- `reassignment`.

## kv_lookup: key–value lookup at controlled distance

```python
# quick check
table = {
    'is4': 'coal',
    'qc4': 'flower',
    'fc4': 'wagon',        # similar key (edit distance 1 from qc4)
    ...
}
table['fd8'] = 'frog'
table['fc4'] = 'pond'      # pair member b: table['qc4'] = 'pond'
print(table['qc4'])  # -> flower   (b: pond)
```

**Construction:**

- Keys are letter-letter-digit codes and are contraction-safe.
- Values are curated words that are single tokens in Qwen4, prefix-free, and
  split between dev and validation.
- The answer is the last write to the queried key.
- Filler keys are at edit distance 2 or more from the target and from every
  similar key, so key similarity comes only from the declared similar
  distractors. Their kind (substitution, transposition, prefix or suffix),
  count and placement are all set by parameters.
- The effective value, every stale (overwritten) value and every similar
  key's value are distinct and appear nowhere else.

**Dependency output:**

- `effective`, the effective write;
- `stale`, the overwritten writes;
- `similar`;
- `lines_between_effective_write_and_query`.

**Pair axes:**

- `value`: the effective value changes;
- `query`: the context is the same and the query names the target or a
  similar key;
- `overwrite`: the last overwrite targets the target key or a similar key.

**Difficulty and controls:**

- `n_before` and `n_after` set distance and length;
- `n_updates` and `n_overwrites`, with `overwrite_at` early or late;
- `n_similar`, `similar_kind` and `similar_placement`;
- `pad`, the block-alignment control.

**QSA budget.** The `budget` preset crosses total length with target
position:

- levels 0–3: up to about 1,600 tokens, always in the identity regime;
- levels 4–7: at least about 2,700 tokens, always sparse;
- in each pair of levels, the target sits near the start or near the end.

Entry counts came from measured Qwen4 rates: about 9.1 tokens per entry in
comment format, 10.1 in doctest, plus about 45 tokens of chat scaffolding.
Every level keeps clear of the identity limit at query rank 2050 in every
format and channel. Qualification recomputes and records the regime for every
realization; nothing assumes it.

**Block alignment.** `compassays align` makes, for a chosen condition and
tokenizer, the header pad that puts the target span at each of the four pool
phases (`qualify.kv_phase_pads`). The phase variants share the program and
the answer. Only the pad unit `" ."` in the header comment changes, and with
it every later token's pool phase.

## induction (positive control)

`bee lid finger … chalk cell … bee lid finger pool camera wing` → `chalk`.

- A random sequence of distinct curated words is followed by gap words and
  then the sequence again, up to a cue.
- Pair: the successor in the first occurrence is replaced by an unused word.
- Raw completion only.
- Knobs: `n_seq`, `n_gap` and `upto`.
- Random sequences rule out n-gram (Engram) or parametric shortcuts: the only
  route to the answer is the earlier occurrence in context.

## bracket_closure (positive control)

`value = {'np': b, 'qw': f[e(b, (f)), k[c(g), m` → `]`. The pair member
changes the innermost opener, here `k(` instead of `k[`.

- The answer is the closer of the innermost *open* bracket. Completed groups
  (`n_closed`) and string-literal decoys can sit between that opener and the
  slot, so the item requires a real stack computation.
- The slot always follows an atom. Qwen4's pre-tokenizer makes a run of
  punctuation one pre-token (`])` is one token), so a slot inside a run of
  closers has no canonical token boundary.
- Candidates are scored by first character: every token whose text starts
  with that closer counts, merged runs included.
- Knobs: `depth`, `n_closed`, `n_siblings`, `n_decoys` and `kinds`.

## Not implemented (designs only)

- **Greater-than** (Opus commentary assay 5). `YYYY-ZZ`-style successor
  constraints would need a two-digit answer slot. Add it only if a
  known-circuit control beyond induction is needed.
- **Engram versus context** (optional assay 6). Program context that
  contradicts a high-frequency n-gram continuation. This needs Cartography's
  Engram table inventory to pick the n-grams, so it is deferred to joint
  design.
- **Cross-language surface variants** are implemented: every primary family
  renders in Python and JavaScript, and `variants.rename` relabels
  identifiers within the item's split.
