"""Assay families. Each module exposes the same pure functions (see item.Family)."""
from . import bracket_closure, induction, kv_lookup, list_state, variable_tracing

FAMILIES = {m.name: m for m in (list_state, variable_tracing, kv_lookup, induction, bracket_closure)}
PRIMARY = ("list_state", "variable_tracing", "kv_lookup")
CONTROLS = ("induction", "bracket_closure")
# How candidate answers are scored (see compassays.scoring).
SCORING = {"list_state": "canonical", "variable_tracing": "canonical", "kv_lookup": "canonical",
           "induction": "canonical", "bracket_closure": "first_char"}


def get(name: str):
    try:
        return FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown family {name!r}; known: {sorted(FAMILIES)}") from None
