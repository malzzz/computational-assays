"""Named difficulty grids. Each grid is a list of parameter overrides, one per
difficulty level, ordered easiest first.

``qual`` grids are the easiest settings, for measuring the response channel
(accepted-answer mass) with minimal computational difficulty. ``curve`` grids
vary one or two difficulty knobs. The key-value ``budget`` grid crosses total
length with target distance; entry counts were chosen from measured Qwen4
token rates (about 9.1 tokens per entry in raw comment format, 10.1 in
doctest, plus about 45 tokens of chat scaffolding) so that every level is far
from the QSA identity limit (query rank 2050) in every format and channel:
levels 0-3 at most ~1,600 tokens, levels 4-7 at least ~2,700. The realized
regime is always recomputed by qualification; never assume it.
"""
from __future__ import annotations

_LS_EASY = {"n_pre_ops": 0, "n_post_ops": 0, "n_other_ops": 0, "alias_depth": 1, "decoy_in_other": False}

PRESETS: dict[str, dict[str, list[dict]]] = {
    "list_state": {
        "qual": [
            {**_LS_EASY, "axis": "binding", "query": "member"},
            {**_LS_EASY, "axis": "binding", "query": "len"},
            {**_LS_EASY, "axis": "receiver", "binding": "direct", "query": "member"},
            {**_LS_EASY, "axis": "query_target", "binding": "direct", "query": "member", "n_pre_ops": 1},
        ],
        "aliasing": [
            {"axis": "binding", "query": "member", "alias_depth": 1},
            {"axis": "binding", "query": "member", "alias_depth": 2},
            {"axis": "binding", "query": "member", "alias_depth": 3},
            {"axis": "binding", "query": "member", "alias_depth": 2, "rebind_source": True},
            {"axis": "binding", "query": "len", "alias_depth": 1},
            {"axis": "binding", "query": "len", "alias_depth": 2, "rebind_source": True},
        ],
        "curve": [
            {"axis": "binding", "query": "member", "n_pre_ops": 0, "n_post_ops": 0, "n_other_ops": 0},
            {"axis": "binding", "query": "member", "n_pre_ops": 1, "n_post_ops": 1, "n_other_ops": 1},
            {"axis": "binding", "query": "member", "n_pre_ops": 2, "n_post_ops": 2, "n_other_ops": 2},
            {"axis": "binding", "query": "member", "n_pre_ops": 3, "n_post_ops": 3, "n_other_ops": 4},
            {"axis": "binding", "query": "member", "n_pre_ops": 4, "n_post_ops": 4, "n_other_ops": 6},
        ],
    },
    "variable_tracing": {
        "qual": [{"chain_depth": 1, "n_distractors": 0},
                 {"chain_depth": 1, "n_distractors": 1, "distractor_reads_chain": [0, 1], "axis": "source"}],
        "curve": [{"chain_depth": d, "n_distractors": 2} for d in (1, 2, 3, 5, 8)],
        "distractors": [{"chain_depth": 3, "n_distractors": n} for n in (0, 2, 4, 8, 12)],
        "reassignment": [{"chain_depth": 4, "n_distractors": 4, "reuse": r, "self_update": r}
                         for r in ([0, 1], [1, 2], [1, 1])],
    },
    "kv_lookup": {
        "qual": [{"n_before": 4, "n_after": 4, "n_similar": 0, "axis": "value"},
                 {"n_before": 4, "n_after": 4, "n_similar": 1, "axis": "query"}],
        "budget": [{"n_before": b, "n_after": a, "n_similar": 2, "axis": "value"}
                   for b, a in ((32, 8), (8, 32), (142, 8), (8, 142), (292, 8), (8, 292), (592, 8), (8, 592))],
        "similar": [{"n_before": 24, "n_after": 24, "n_similar": n, "similar_kind": k, "axis": "query"}
                    for n, k in ((1, "substitution"), (1, "transposition"), (1, "prefix"), (1, "suffix"),
                                 (4, "substitution"))],
        "overwrite": [{"n_before": 24, "n_after": 24, "n_similar": 1, "n_overwrites": n, "n_updates": u,
                       "overwrite_at": at, "axis": "overwrite"}
                      for n, u, at in ((1, 0, "late"), (1, 12, "late"), (1, 12, "early"), (2, 12, "late"))],
    },
    "induction": {
        "qual": [{"n_seq": 8, "n_gap": 0, "upto": 3}],
        "curve": [{"n_seq": n, "n_gap": g, "upto": u} for n, g, u in ((8, 0, 3), (16, 4, 8), (24, 8, 16), (32, 16, 24))],
    },
    "bracket_closure": {
        "qual": [{"depth": 1, "n_closed": 0}, {"depth": 2, "n_closed": 0}],
        "curve": [{"depth": d, "n_closed": c, "n_decoys": z} for d, c, z in ((1, 0, 0), (2, 1, 0), (3, 1, 0),
                                                                              (4, 2, 1), (6, 3, 2))],
    },
}


def grid(family: str, name: str) -> list[dict]:
    try:
        return PRESETS[family][name]
    except KeyError:
        raise KeyError(f"no preset {name!r} for {family}; known: {sorted(PRESETS.get(family, {}))}") from None
