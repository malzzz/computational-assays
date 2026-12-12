"""Qwen Sparse Attention (QSA) selection geometry, as implemented in the pinned
native runtime (llama.cpp f7c9e791ea1695e3c3ae5912e387d707d37284d3).

Verified from source; see docs/QSA_VERIFICATION.md for the citations:

* Budget: ``n_top_pool = min(n_pool, indexer_top_k / kpool)`` with
  ``indexer_top_k = 2048`` (GGUF ``qwen4exp.attention.indexer.top_k``) and
  ``kpool = 4`` (the shared ``compress_ratio``): **512 pools of 4 cells**.
* Pools are formed in sequence order (``indexer_kpool_by_order = true``):
  consecutive cells from the sequence's first cell, so pool ``k`` holds ranks
  ``4k .. 4k+3`` whatever their positions. With a single sequence prefilled
  from position 0, rank equals position.
* A query at rank ``r`` sees the ``(r + 1) // 4`` complete pools that end at or
  before it, plus a tail of ``(r + 1) % 4`` cells (ranks ``r``, ``r-1``, ...),
  which is always kept (``indexer_kpool_select_tail = true``).
* The indexer keeps the top 512 visible pools by score. Picked pools with
  ``-inf`` (invisible) scores are dropped. Selection is therefore the identity
  (every causally visible cell attends) while ``(r + 1) // 4 <= 512``, i.e.
  **for query ranks 0..2050**; from rank 2051 at least one visible pool is
  excluded at each of the ten QSA layers (3, 7, ..., 39).
* The tail and the selected pools give at most ``4*512 + 3 = 2051`` attended
  cells per query and layer.

These facts concern selection only. Which pools are selected above the budget
depends on the native indexer scores, which only inference can observe
(Vivisection's ``indexer_sel-L`` mask hook).
"""
from __future__ import annotations

PINNED_COMMIT = "f7c9e791ea1695e3c3ae5912e387d707d37284d3"
KPOOL = 4
TOP_K_TOKENS = 2048
BUDGET_POOLS = TOP_K_TOKENS // KPOOL          # 512
MAX_IDENTITY_RANK = KPOOL * (BUDGET_POOLS + 1) - 2   # 2050
QSA_LAYERS = tuple(range(3, 40, 4))           # 0-based block indices with compress ratio 4


def pool_of(rank: int) -> int:
    return rank // KPOOL


def phase_of(rank: int) -> int:
    return rank % KPOOL


def visible_pools(query_rank: int) -> int:
    return (query_rank + 1) // KPOOL


def tail_len(query_rank: int) -> int:
    return (query_rank + 1) % KPOOL


def selection_is_identity(query_rank: int) -> bool:
    return visible_pools(query_rank) <= BUDGET_POOLS


def excluded_pools(query_rank: int) -> int:
    """Visible complete pools that cannot all be selected (0 in the identity regime)."""
    return max(0, visible_pools(query_rank) - BUDGET_POOLS)


def regime(query_rank: int) -> str:
    return "identity" if selection_is_identity(query_rank) else "sparse"


def in_tail(rank: int, query_rank: int) -> bool:
    """True if ``rank`` is in the always-kept incomplete tail of the query."""
    return pool_of(rank) >= visible_pools(query_rank) and rank <= query_rank


def span_geometry(first: int, last: int, query_rank: int) -> dict:
    """Geometry of the token span [first, last] (ranks) relative to a query."""
    if not 0 <= first <= last <= query_rank:
        raise ValueError(f"span [{first}, {last}] not causally visible from rank {query_rank}")
    pools = list(range(pool_of(first), pool_of(last) + 1))
    return {
        "first": first, "last": last,
        "pools": pools,
        "first_phase": phase_of(first),
        "straddles_pool_boundary": len(pools) > 1,
        "distance_tokens": query_rank - last,
        "distance_pools": visible_pools(query_rank) - 1 - pool_of(last) if not in_tail(last, query_rank) else -1,
        "in_tail": all(in_tail(r, query_rank) for r in range(first, last + 1)),
        "selection_contested": not selection_is_identity(query_rank)
            and not all(in_tail(r, query_rank) for r in range(first, last + 1)),
    }


def query_geometry(query_rank: int) -> dict:
    return {
        "query_rank": query_rank,
        "regime": regime(query_rank),
        "visible_pools": visible_pools(query_rank),
        "tail_len": tail_len(query_rank),
        "excluded_pools_min": excluded_pools(query_rank),
        "margin_to_budget_tokens": MAX_IDENTITY_RANK - query_rank,
    }
