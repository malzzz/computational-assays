"""QSA selection geometry, pinned to the native runtime source."""
import hashlib
import re
from pathlib import Path

import pytest

from compassays import qsa

LLAMA = Path("/data/qwen4-shootout-fable/.build/llama.cpp")


def test_budget_constants():
    assert qsa.BUDGET_POOLS == 512 and qsa.KPOOL == 4 and qsa.TOP_K_TOKENS == 2048
    assert qsa.MAX_IDENTITY_RANK == 2050
    assert qsa.QSA_LAYERS == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)


def test_identity_threshold():
    assert qsa.selection_is_identity(2050)
    assert not qsa.selection_is_identity(2051)
    assert qsa.visible_pools(2050) == 512 and qsa.tail_len(2050) == 3
    assert qsa.visible_pools(2051) == 513 and qsa.tail_len(2051) == 0
    assert qsa.excluded_pools(2051) == 1
    # at most 2051 cells attended per query
    for r in range(2040, 2100):
        attended = 4 * min(qsa.visible_pools(r), 512) + qsa.tail_len(r)
        assert attended == min(r + 1, attended) and attended <= 2051


def test_tail_and_span_geometry():
    assert qsa.in_tail(10, 10) and qsa.in_tail(8, 10) and not qsa.in_tail(7, 10)
    g = qsa.span_geometry(5, 9, 100)
    assert g["pools"] == [1, 2] and g["first_phase"] == 1 and g["straddles_pool_boundary"]
    assert g["distance_tokens"] == 91
    assert not g["selection_contested"]
    assert qsa.span_geometry(5, 6, 3000)["selection_contested"]
    assert qsa.tail_len(3000) == 1 and qsa.tail_len(3002) == 3
    assert not qsa.span_geometry(3000, 3000, 3000)["selection_contested"]  # tail is always kept
    assert not qsa.span_geometry(3000, 3002, 3002)["selection_contested"]
    assert qsa.span_geometry(2999, 3000, 3000)["selection_contested"]


@pytest.mark.skipif(not LLAMA.exists(), reason="pinned llama.cpp checkout not available")
def test_cited_source_lines_still_hold():
    q = (LLAMA / "src/models/qwen4exp.cpp").read_text()
    m = (LLAMA / "src/llama-memory-hybrid-idx.cpp").read_text()
    assert "hparams.indexer_kpool_by_order    = true;" in q
    assert "hparams.indexer_kpool_select_tail = true;" in q
    assert "const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);" in q
    assert "std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool))" in m
    assert "(uint32_t) ((rank[i] + 1) % kpool)" in m
    assert re.search(r"for \(; j \+ kpool <= sq\.cells\.size\(\); j \+= kpool\)", m)
    assert hashlib.sha256((LLAMA / "src/models/qwen4exp.cpp").read_bytes()).hexdigest() == \
        "c0fef68feb710cf97b73ce33e7637309ddff47f0d74853389b277a9d075b7ee6"
    assert hashlib.sha256((LLAMA / "src/llama-memory-hybrid-idx.cpp").read_bytes()).hexdigest() == \
        "63b37b894ec173e64b53b49a1d8e70dd777aa35ca5de381da392c249c8fcccab"


def test_gguf_metadata_matches():
    meta = Path("/data/repos/qwen4-research/project-cartography/inventory/gguf_metadata.json")
    if not meta.exists():
        pytest.skip("cartography inventory not available")
    import json
    md = json.loads(meta.read_text())["stock_q4_metadata"]
    assert md["qwen4exp.attention.indexer.top_k"] == qsa.TOP_K_TOKENS
    ratios = md["qwen4exp.attention.compress_ratios"]
    assert {r for r in ratios if r} == {qsa.KPOOL}
    assert tuple(i for i, r in enumerate(ratios[:40]) if r) == qsa.QSA_LAYERS
