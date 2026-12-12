"""Prompt channels: how an assembled assay prompt reaches the model.

Three channels are kept explicitly distinct, because they are different
inputs for the model and give different answer-slot tokenizations.

``raw``
    Raw completion. The prompt is the assembled code text itself, no template,
    no BOS (the Qwen4 GGUF sets ``add_bos_token = false``). The answer
    continues the same data string. Universal: works for any model.

``chat_nothink`` (Qwen4)
    The *supported* non-thinking chat mode, exactly as the official encoder
    (``/data/qwen4-reference/stock/encoding_qwen4.py``) renders
    ``reasoning_effort="off"`` (equivalently ``enable_thinking=False``) with
    ``add_generation_prompt=True``::

        <|im_start|>system\\nReasoning effort is set to off.<|im_end|>\\n
        <|im_start|>user\\n{message}<|im_end|>\\n
        <|im_start|>assistant\\n<think></think>

    with no newline after ``</think>``. The encoder tokenizes each segment
    separately (control segments with special-token parsing, data segments
    without) and the assistant's content is its own data segment, so the
    answer's canonical tokens are ``tokenize(answer)``, terminated by
    ``<|im_end|>``. ``tests/test_channels.py`` checks this reimplementation
    against the official encoder when it is available.

``chat_cue_historical`` (Qwen4)
    The Vivisection Phase VIII elicitation
    (``project-vivisection/phase8/subjects/build.py``): no system turn, an
    empty think block followed by a newline, and the cue ``Answer: `` with a
    trailing standalone space, tokenized as one string with special tokens
    parsed::

        <|im_start|>user\\n{message}<|im_end|>\\n<|im_start|>assistant\\n<think></think>\\nAnswer:

    Retained only to reproduce and compare against the historical channel. The
    trailing space is a separate token, so for word answers the slot does not
    sit at a canonical token boundary; :mod:`compassays.qualify` reports this.

Chat protocols for other models (Inkling, Alchemical Rabbit) are added by
implementing :class:`ChatProtocol`; the raw channel needs nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .render import Assembled

RAW_CHANNEL = "raw"


@dataclass
class Segment:
    text: str
    special: bool  # parse control-token strings (protocol scaffolding only)


@dataclass
class Prompt:
    channel: str
    segments: list[Segment]
    # How the answer joins the prompt for tokenization:
    #   "continue_data": appended to the final data segment's text (raw)
    #   "new_segment":   tokenized as its own data segment (official chat encoder)
    #   "single_string": the whole prompt plus answer is one string with special parsing
    answer_join: str
    data_offset: int            # character offset of the assembled text in the prompt string
    terminator: str             # canonical text that follows a complete answer
    terminator_special: bool
    separator: str              # placed between prompt and answer (raw comment slots)
    notes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments)


class ChatProtocol:
    """Interface for a model's chat protocol."""

    name: str
    control_tokens: tuple[str, ...]

    def wrap(self, user_message: str) -> Prompt:  # pragma: no cover - interface
        raise NotImplementedError


QWEN4_CONTROL = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>",
                 "<tool_call>", "</tool_call>", "<|vision_start|>", "<|vision_end|>",
                 "<|image_pad|>", "<|video_pad|>")


class Qwen4NoThink(ChatProtocol):
    name = "chat_nothink"
    control_tokens = QWEN4_CONTROL
    system_text = "Reasoning effort is set to off."

    def wrap(self, user_message: str) -> Prompt:
        segs = [
            Segment("<|im_start|>system\n", True),
            Segment(self.system_text, False),
            Segment("<|im_end|>\n", True),
            Segment("<|im_start|>user\n", True),
            Segment(user_message, False),
            Segment("<|im_end|>\n", True),
            Segment("<|im_start|>assistant\n", True),
            Segment("<think>", True),
            Segment("</think>", True),
        ]
        off = sum(len(s.text) for s in segs[:4])
        return Prompt(self.name, segs, "new_segment", off, "<|im_end|>", True, "",
                      ["official encoder, reasoning_effort=off, add_generation_prompt=True"])


class Qwen4HistoricalCue(ChatProtocol):
    name = "chat_cue_historical"
    control_tokens = QWEN4_CONTROL
    CHAT = "<|im_start|>user\n"
    ASSIST = "<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
    CUE = "Answer: "

    def wrap(self, user_message: str) -> Prompt:
        text = self.CHAT + user_message + self.ASSIST + self.CUE
        return Prompt(self.name, [Segment(text, True)], "single_string", len(self.CHAT), "<|im_end|>", True, "",
                      ["Vivisection Phase VIII empty-think cue; trailing standalone space before the answer"])


CHAT_PROTOCOLS: dict[str, ChatProtocol] = {p.name: p for p in (Qwen4NoThink(), Qwen4HistoricalCue())}
CHANNELS = (RAW_CHANNEL, *CHAT_PROTOCOLS)


def compatible(channel: str, fmt: str) -> bool:
    if channel == RAW_CHANNEL:
        return fmt != "chat"
    return fmt == "chat"


def wrap(channel: str, asm: Assembled) -> Prompt:
    if not compatible(channel, asm.fmt):
        raise ValueError(f"channel {channel} does not take format {asm.fmt}")
    if channel == RAW_CHANNEL:
        term = " " if asm.fmt == "plain" else "\n"
        return Prompt(RAW_CHANNEL, [Segment(asm.text, False)], "continue_data", 0, term, False, asm.separator)
    return CHAT_PROTOCOLS[channel].wrap(asm.text)


def control_strings(channel: str) -> tuple[str, ...]:
    """Control-token strings that must never occur inside data text."""
    if channel == RAW_CHANNEL:
        return QWEN4_CONTROL
    return CHAT_PROTOCOLS[channel].control_tokens
