# QSA selection budget: verification in the pinned native runtime

**Result.** The nominal "512 four-token blocks" budget is implemented exactly
as documented, with two details that matter for assay design. First, the most
recent `(rank + 1) mod 4` cells (the "tail") are always attended in addition
to the 512 selected pools. Second, selection is the identity, so nothing is
excluded, for every query at sequence rank ≤ 2050. Sparse selection begins at
rank 2051.

Verified 2026-12-11 by reading source. No inference was run. The source is the
llama.cpp checkout that Vivisection pins
(`project-vivisection/runtime/provenance.json`), at
`/data/qwen4-shootout-fable/.build/llama.cpp`, commit
`f7c9e791ea1695e3c3ae5912e387d707d37284d3`, with a clean working tree. Ranks
are 0-based sequence positions.

## Documentation and checkpoint metadata

| source | value |
|---|---|
| Official model card (`/data/qwen4-reference/unsloth-aux/README.md`) | "Budget: 512 blocks or 2048 tokens" |
| HF `config.json` | `indexer_budget: 2048`, `indexer_compress_ratio: 4` |
| Q4_K_M GGUF (`project-cartography/inventory/gguf_metadata.json`) | `qwen4exp.attention.indexer.top_k = 2048`; `compress_ratios` = 4 at layers 3, 7, …, 39, else 0 |

## Runtime implementation

| file:line | code | meaning |
|---|---|---|
| `src/models/qwen4exp.cpp:74` | `hparams.indexer_kpool = r;` | pool size from the GGUF compress ratio, 4 |
| `src/models/qwen4exp.cpp:76` | `if (… indexer_top_k % indexer_kpool != 0)` | 2048 / 4 must divide exactly |
| `src/models/qwen4exp.cpp:82` | `hparams.indexer_kpool_by_order = true;` | pools are formed in sequence-rank order |
| `src/models/qwen4exp.cpp:83` | `hparams.indexer_kpool_select_tail = true;` | the incomplete trailing pool is always kept |
| `src/models/qwen4exp.cpp:808` | `n_sel = kpool*min(n_pool, top_k/kpool) + kpool - 1` | at most 4·512 + 3 = 2051 attended cells per query |
| `src/models/qwen4exp.cpp:889` | `n_top_pool = min(n_pool, indexer_top_k / kpool)` | the top-k is over pools: 512 |
| `src/llama-memory-hybrid-idx.cpp:448` | "consecutive cells in sequence order, whatever their positions" | pool p = ranks 4p … 4p+3, starting at rank 0 |
| `src/llama-memory-hybrid-idx.cpp:952` | `nv = min(p1 - p0, (rank+1)/kpool)` | complete pools visible to a query at `rank` |
| `src/llama-memory-hybrid-idx.cpp:978` | `(rank+1) % kpool` | tail length, always attended |
| `ggml/src/ggml-cpu/ops.cpp:11941` | `if (!(s > -INFINITY))` | a picked pool with score −∞ (not visible) is masked |
| `ggml/src/ggml-cuda/top-k-mask.cu:67` | same predicate | the CUDA kernel applies the same rule |
| `src/llama-context.cpp:315` | `cparams.fused_top_k_mask = true;` | the fused mask path is the default |

File SHA-256 at the pinned commit (the first two are asserted in `tests/test_qsa.py`):

```
c0fef68feb710cf97b73ce33e7637309ddff47f0d74853389b277a9d075b7ee6  src/models/qwen4exp.cpp
63b37b894ec173e64b53b49a1d8e70dd777aa35ca5de381da392c249c8fcccab  src/llama-memory-hybrid-idx.cpp
e877997ffc5bd97824f42a2c6a940a374b5ec6e8051538a84efe3a6aaaa9fcf2  ggml/src/ggml-cpu/ops.cpp
4388d7b17e9a3d1d9e815c9721b77e052ec6b34fea27698f4b12d069bed4e56b  ggml/src/ggml-cuda/top-k-mask.cu
8da39af00de9994609c56fb7d8d6c49809b249970adfdf9482487f280eb087de  src/llama-context.cpp
```

## Consequences

A query at rank `r` sees:

- `(r+1)//4` complete pools;
- a tail of `(r+1)%4` cells, which is always kept.

So while `(r+1)//4 ≤ 512`, that is for `r ≤ 2050`, every visible pool is
selected and QSA is exactly dense causal attention. From `r = 2051`, at least
`(r+1)//4 − 512` complete pools are excluded at each of the 10 QSA layers.

Cartography's architectural inventory (Priority 4) reached the same threshold
independently ("identity while ≤512 complete pools, i.e. sequence rank
≤ 2050"). This verification confirms it from the source lines above.

`compassays.qsa` implements this geometry. `qualify.realize` attaches the
following to every realization:

- `query_rank`;
- `regime`: identity or sparse;
- `excluded_pools_min`;
- for every role span, such as the effective key and value, similar keys,
  stale values and the query key: its pools, its phase within a pool, whether
  it straddles a pool boundary, its distance from the query, and whether
  selection is contested.

## Not verified, and not assumed

- **Which pools are selected in the sparse regime.** That depends on indexer
  scores, so it is an inference-time measurement. The geometry gives the
  candidates and the minimum number excluded, nothing more. Astra can read it
  from the `indexer_sel-L` hook.
- **Whether a long prompt changes earlier positions.** In this runtime, an
  earlier position's selection depends only on its own rank, by causality. But
  the answer position in a sparse-regime item is itself sparse.
- **Batch, ubatch and KV-cache layout.** Pooling is "by order" of sequence
  rank, so positions don't matter, but the mapping assumes a single sequence
  starting at rank 0 with no BOS, which matches `add_bos_token = false`.
  Shifting the KV cache, or prepending context, changes every phase.
