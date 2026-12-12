"""From a family's script to prompt text with an answer slot.

Families build a :class:`Script` per language: program lines (each with named
character spans) and the query expression. This module turns a script into one
of the answer-slot *formats*:

``comment``  raw completion; the program, then ``print(q)  # ->`` (Python) or
             ``console.log(q); // ->`` (JavaScript); the answer is the printed text.
``doctest``  raw completion, Python only; an interactive ``>>>`` transcript
             ending in ``>>> q`` and a newline; the answer is ``repr`` of the value.
``chat``     a user message holding an instruction and a fenced program whose
             last line prints the query; the answer is the printed text. Chat
             protocols (see :mod:`compassays.channels`) wrap this message.

All generated text is ASCII. Answers never depend on the format except through
their display (``True``/``true``, ``apple``/``'apple'``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

LANGUAGES = ("python", "javascript")
RAW_FORMATS = {"python": ("comment", "doctest"), "javascript": ("comment",)}
ALL_FORMATS = ("comment", "doctest", "chat")


# ---------------------------------------------------------------- values ----

def value_key(v: object) -> str:
    """Stable JSON-safe key for an answer value (``True`` and ``1`` differ)."""
    if isinstance(v, bool):
        return f"bool:{v}"
    if isinstance(v, int):
        return f"int:{v}"
    if isinstance(v, str):
        return f"str:{v}"
    raise TypeError(f"unsupported answer value {v!r}")


def value_from_key(k: str) -> object:
    kind, _, s = k.partition(":")
    if kind == "bool":
        return s == "True"
    if kind == "int":
        return int(s)
    if kind == "str":
        return s
    raise ValueError(k)


def display(v: object, language: str, fmt: str) -> str:
    """Exact text the runtime would show for ``v`` in this format."""
    if language == "python":
        if fmt == "doctest":
            return repr(v)
        return str(v)  # print(): True/False, digits, bare strings
    if language == "text":
        return str(v)
    if language == "javascript":
        if isinstance(v, bool):
            return "true" if v else "false"
        return str(v)  # console.log of a number or a string
    raise ValueError(language)


def answer_kind(v: object) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    return "str"


# ---------------------------------------------------------------- script ----

@dataclass
class Line:
    text: str
    cont: bool = False  # continues the previous statement (doctest "... ")
    spans: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class Script:
    language: str
    lines: list[Line]
    query_expr: str
    query_spans: dict[str, tuple[int, int]] = field(default_factory=dict)

    def statement_text(self) -> str:
        """The program as a runnable script, without the query."""
        return "".join(ln.text + "\n" for ln in self.lines)

    def query_statement(self) -> str:
        if self.language == "python":
            return f"print({self.query_expr})"
        return f"console.log({self.query_expr});"


@dataclass
class Assembled:
    """Prompt text for one format; spans are absolute character offsets."""

    fmt: str
    text: str           # raw: everything before the answer slot; chat: the user message
    separator: str      # raw comment slots put one space between stem and answer
    spans: dict[str, tuple[int, int]]

    def to_json(self) -> dict:
        return {"fmt": self.fmt, "text": self.text, "separator": self.separator,
                "spans": {k: list(v) for k, v in self.spans.items()}}


def _place(lines: list[tuple[str, Line]], spans_out: dict, start: int) -> tuple[str, int]:
    """Concatenate (prefix, line) pairs; record span offsets."""
    parts = []
    pos = start
    for prefix, ln in lines:
        for name, (a, b) in ln.spans.items():
            if name in spans_out:
                raise ValueError(f"duplicate span name {name!r}")
            spans_out[name] = (pos + len(prefix) + a, pos + len(prefix) + b)
        s = prefix + ln.text + "\n"
        parts.append(s)
        pos += len(s)
    return "".join(parts), pos


def assemble(script: Script, fmt: str, instruction: str | None = None) -> Assembled:
    lang = script.language
    spans: dict[str, tuple[int, int]] = {}
    if fmt == "comment":
        body, pos = _place([("", ln) for ln in script.lines], spans, 0)
        if lang == "python":
            q_prefix, stem_tail = "print(", ")  # ->"
        else:
            q_prefix, stem_tail = "console.log(", "); // ->"
        for name, (a, b) in script.query_spans.items():
            spans[name] = (pos + len(q_prefix) + a, pos + len(q_prefix) + b)
        text = body + q_prefix + script.query_expr + stem_tail
        return Assembled(fmt, text, " ", spans)
    if fmt == "doctest":
        if lang != "python":
            raise ValueError("doctest format is Python-only")
        body, pos = _place([("... " if ln.cont else ">>> ", ln) for ln in script.lines], spans, 0)
        for name, (a, b) in script.query_spans.items():
            spans[name] = (pos + 4 + a, pos + 4 + b)
        text = body + ">>> " + script.query_expr + "\n"
        return Assembled(fmt, text, "", spans)
    if fmt == "chat":
        if instruction is None:
            raise ValueError("chat format needs an instruction")
        fence = "```" + lang + "\n"
        head = instruction + "\n\n" + fence
        body, pos = _place([("", ln) for ln in script.lines], spans, len(head))
        qs = script.query_statement()
        q_prefix = "print(" if lang == "python" else "console.log("
        for name, (a, b) in script.query_spans.items():
            spans[name] = (pos + len(q_prefix) + a, pos + len(q_prefix) + b)
        text = head + body + qs + "\n```"
        return Assembled(fmt, text, "", spans)
    raise ValueError(f"unknown format {fmt!r}")


def check_ascii(text: str) -> None:
    if not text.isascii():
        raise ValueError("generated text must be ASCII")
