# Channels, slot qualification, scoring, and what counts as a gate

## Response channels

Every realization names exactly one channel. The three are never pooled.

| channel | what the model sees | answer joins as | terminator |
|---|---|---|---|
| `raw` | The code or text itself, with no template and no BOS. Example ending: `print('EHWI' in shelf)  # ->` | continuation of the same data string | `\n` (`" "` for induction) |
| `chat_nothink` | The **supported** non-thinking chat mode, segment for segment from the official encoder (`encoding_qwen4.py`, `reasoning_effort="off"` ≡ `enable_thinking=False`). Shape: `<\|im_start\|>system\nReasoning effort is set to off.<\|im_end\|>\n<\|im_start\|>user\n{msg}<\|im_end\|>\n<\|im_start\|>assistant\n<think></think>` | a new data segment, as in a real assistant turn | `<\|im_end\|>` |
| `chat_cue_historical` | The Phase VIII cue, byte for byte from `project-vivisection/phase8/subjects/build.py`. Shape: `<\|im_start\|>user\n{msg}<\|im_end\|>\n<\|im_start\|>assistant\n<think></think>\nAnswer: ` | same string | `<\|im_end\|>` |

Notes on the chat channels:

- **Supported non-thinking mode.** Its system message, the absence of a
  trailing newline after `</think>`, and its segment boundaries, which decide
  where special tokens are parsed, are all asserted against the official
  encoder in `tests/test_channels.py`.
- **Historical cue.** It has no system message. Special tokens are parsed
  over the whole string, which is tokenized as one, and it ends with a
  trailing space after `Answer:`. It is kept so earlier results can be
  related to the new ones. It is **not** the supported protocol.

Formats and channels pair up as follows:

- `comment` and `doctest`, Python and JavaScript, are raw-channel formats.
- `chat` messages carry an instruction plus a fenced program. The
  instruction wording is split by dev and validation.
- `compatible()` refuses any other combination.

## Slot qualification (exact, tokenizer-only)

`qualify.realize(item, language, format, channel, tokenizer)` produces the
exact prompt token IDs and every candidate answer's IDs. It then checks the
properties below. Each failure is recorded as a named issue, and items are
never silently dropped.

1. **Canonical boundary.** Tokenizing the prompt and the prompt plus answer
   gives the prompt IDs as an exact prefix. Raw comment slots try both
   placements of the separating space, in the prompt (`# -> ` then `5`) or in
   the answer (`# ->` then ` True`), and keep the canonical one. Otherwise
   the issue is `noncanonical_answer_boundary`.
2. **Terminator boundary.** The answer followed by the channel's terminator
   tokenizes as answer IDs plus terminator IDs. Otherwise:
   `terminator_merges_with_answer`.
3. **Round trip.** The decoded pieces reproduce the prompt bytes, and every
   role span (target key, value, similar keys, stale values, query, chain
   statements, etc.) maps to exact token ranks.
4. **Slot class.** One of:
   - `single_token`: every candidate is one token;
   - `distinct_first_token`;
   - `shared_prefix`, scored by complete answer;
   - `first_char`.
5. **QSA geometry.** For the answer position and every role span; see
   `QSA_VERIFICATION.md`.

HF `tokenizer.json` and the pinned native llama.cpp vocabulary agree on every
reference realization and on all 248,320 piece bytes. The 243 GGUF padding
IDs are empty.

## Scoring: one decision at one position

A backend does one thing. For each realization it prefills `prompt_ids` and
returns the next-token distribution after each continuation in a small trie:

- `[]`, the answer position itself, is always read;
- answer prefixes, only for multi-token answers.

There is no sampling and no thinking. Everything else is computed by
`compassays.scoring`, the same way for every backend.

**Per candidate `c`:**

- `p_seq(c)`: the teacher-forced probability of its canonical tokens.
- `p_ext(c)`: after the complete answer, the probability of a token that
  would *extend* it. For digit answers that is a digit; for word answers, a
  word character.
- `p_complete(c) = p_seq(c) · (1 − p_ext(c))`: the probability of emitting
  exactly `c`. These events are disjoint, so they add up. This is native
  complete-answer scoring, for slots where single-token answers are
  unavailable.

**Per realization:**

- **`accepted_mass` = Σ_c p_complete(c)** is the *unconditional*
  accepted-answer mass, the measurement-qualification quantity.
- **`p_correct_conditional` = p_complete(correct) / accepted_mass** is how the
  model splits the mass it puts on answers.
- `log_margin`: the correct candidate against the best wrong one.
- `set_choice`: the argmax within the candidate set.
- `greedy`: unconstrained greedy decoding, followed exactly through the trie.
  Its value is `outside` if greedy leaves the candidate set or would extend a
  complete answer.
- `p_terminator_strict`: diagnostic only.
- `first_token_mass`.
- `root_class_mass`: markdown, whitespace, newline and control-token mass at
  the answer position, which helps diagnose where missing mass went.

Bracket closure uses `first_char` scoring: a candidate's probability is the
total mass of tokens whose text begins with that closer.

### Adaptive reads with exact bounds

Exact scoring needs one read at every trie node. For key–value items that is
one read per value in the program: up to about 600 on the long budget items.
`scoring.ReadPlanner` reads instead, in rounds:

1. **Round 1:** the answer position only.
2. **Mandatory reads:** every node on the *correct* answer's path, which makes
   `p_complete(correct)` exact, and the greedy path, which makes `greedy`
   exact.
3. **Optional reads:** frontier nodes in decreasing reach probability. A
   frontier node is an unread node whose ancestors were all read. Reading
   stops at any of:
   - the read budget (`max_reads`, default 24);
   - the probability floor (`min_frontier`, default 1e-4);
   - unexpanded frontier mass at or below `mass_tol` (default 1e-3).

**Why the bounds hold.** Every unresolved candidate passes through exactly one
frontier node. Frontier nodes are disjoint events, and a candidate's
`p_complete` can't exceed the probability of reaching its frontier node.

**What is reported:**

- **Accepted mass** as an interval: `accepted_mass` (lower bound, used by the
  gate) and `accepted_mass_upper`.
- **Conditional correctness:** `p_correct_conditional` (lower) and
  `p_correct_conditional_upper`.
- **Conservative margin and choice:** `log_margin` and `set_choice_correct`.
- **Exactness flags:** `margin_exact` and `set_choice_exact` say when the bound
  is attained.
- **Exact quantities:** `greedy`, `first_token_mass` and `p_complete(correct)`
  are always exact.

The gate's `decision` is one of:

- `qualified`: the lower bound reaches 0.90 in every cell;
- `not_qualified`: the upper bound misses it in some cell;
- `undetermined`: neither.

`--exhaustive` reads the whole trie, and then every bound is exact.
`tests/test_scoring.py` checks the bounds against exhaustive scoring on 300
random multi-token tries.

### Backend contract (`compassays requests` → readings → `compassays score`)

```
job     = {"realization_id", "prompt_sha256", "n_prompt", "prompt_ids": [...], "continuations": [[], [t1], ...]}
reading = scoring.reduce(realization, continuation, logits, classes, logits=True)  # + "backend": {...}
```

- `prompt_ids` are final. Add no BOS and apply no template.
- Each continuation is read on one sequence that starts at rank 0. Every
  continuation extends the same prompt, so fork or restore the prompt state
  rather than re-prefilling.
- Reduce inside the backend process. A reading holds:
  - the argmax;
  - log-probabilities for only the token IDs that matter at that trie node;
  - the masses of the needed token classes.

  Use `classes = qualify.token_classes(open_tokenizer("native"))`.
- Readings are small JSON, so full vocabulary vectors never need to be stored.
- Scoring readings gives exactly the same results as scoring full vectors.
- **Two ways to drive the planner:**
  - **In process:** a `ReadPlanner` loop; see `HANDOFF.md`.
  - **Offline rounds:** run `compassays requests R.jsonl --readings
    readings.jsonl --out jobs.jsonl` after each round, until it reports 0
    jobs.

## Measurement qualification versus scientific measurements

**The gate (measurement qualification).** In one condition (family × language
× format × channel × backend), the mean `accepted_mass` must be at least 0.90
in every counterbalance cell. With adaptive reads, the lower bound is used:

- for Boolean, digit and bracket answers, the cell is the correct value;
- otherwise it is the pair role.

The gate decides one thing: whether the condition's answer channel is
qualified to *measure* anything. Items are never dropped for low mass. The
per-item distribution (p10, fraction at threshold) is reported alongside.

Everything below is a **scientific measurement**. Each is reported, and none
rejects an assay (`compassays.measures`):

| measurement | how |
|---|---|
| ceiling accuracy (≥ 97% reported, not required) | `difficulty_curve(...)["ceiling_accuracy"]` |
| difficulty-curve smoothness | monotonicity, largest adjacent step, Spearman ρ(level, margin) |
| cross-language robustness | `compassays compare py.scored js.scored --key item` (accuracy difference in points, choice agreement, margin ρ) |
| renamed-identifier robustness | `variants.rename`, then compare `--key item` |
| higher-precision agreement (Q4_K_M vs BF16) | the same realizations on both backends, then `compare --key slot` (margin-sign agreement, choice agreement; prompt hashes checked) |
| channel effect (raw vs supported chat vs historical cue) | `compare --key item` across channels |
| minimal-pair consistency | `pair_consistency`: both correct, exactly one correct, same choice despite the flip |
| QSA regime effect | `by_qsa_regime` in every score report |

A condition that fails the gate still gets its measurements reported, marked
not qualified. A condition that passes the gate can still have a rough curve,
a language gap or a precision disagreement. Those are findings about the
model, not defects in the assay.
