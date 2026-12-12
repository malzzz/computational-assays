"""The item record and the family interface."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .render import Assembled, Script, value_key
from .rng import DetRNG
from .templates import Template

SCHEMA = "compassays.item/1"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def content_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


@dataclass
class Item:
    """One assay item. Everything needed to render, score and audit it.

    ``program`` is the family IR; it determines the answer through the family's
    interpreter, independently of any rendering. ``answer.candidates`` is the
    closed accepted-answer set, as value keys (see :func:`render.value_key`).
    ``pair`` links the counterbalanced minimal-pair partner.
    """

    item_id: str
    family: str
    split: str
    panel: str
    index: int
    seed: str
    params: dict
    template: dict
    program: dict
    answer: dict
    pair: dict
    dependency: dict
    annotations: dict = field(default_factory=dict)
    schema: str = SCHEMA

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Item":
        if d.get("schema") != SCHEMA:
            raise ValueError(f"unsupported item schema {d.get('schema')!r}")
        return cls(**d)

    @property
    def correct_key(self) -> str:
        return self.answer["value_key"]

    @property
    def tmpl(self) -> Template:
        return Template.from_json(self.template)


class Family(Protocol):
    """What a family module provides. All functions are pure."""

    name: str
    # language -> formats (raw formats and/or "chat")
    formats: dict[str, tuple[str, ...]]
    defaults: dict

    def generate_pair(self, rng: DetRNG, split: str, params: dict, cell: dict) -> tuple[dict, dict, dict, Template]:
        """Return (program_a, program_b, pair_meta, template). ``cell`` carries
        counterbalancing assignments from the panel builder."""
        ...

    def interpret(self, program: dict) -> Any:
        """Independent reference oracle: the queried value."""
        ...

    def candidates(self, program: dict) -> list[Any]:
        """Closed accepted-answer set (values)."""
        ...

    def dependency(self, program: dict) -> dict:
        """Computational dependency graph and annotations."""
        ...

    def script(self, program: dict, template: Template, language: str) -> Script | None:
        """Language script for code families (None for non-code families)."""
        ...

    def assemble(self, program: dict, template: Template, language: str, fmt: str) -> Assembled:
        ...


def answer_spec(family: Family, program: dict, scoring: str = "canonical") -> dict:
    v = family.interpret(program)
    cands = family.candidates(program)
    keys = [value_key(c) for c in cands]
    if value_key(v) not in keys:
        raise AssertionError("correct answer missing from the candidate set")
    if len(set(keys)) != len(keys):
        raise AssertionError("duplicate candidates")
    from .render import answer_kind
    return {"value_key": value_key(v), "kind": answer_kind(v), "candidates": keys, "scoring": scoring}
