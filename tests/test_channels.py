"""The three prompt channels are exact and distinct."""
import importlib.util
import sys
from pathlib import Path

import pytest

from compassays import channels
from compassays.render import Assembled

OFFICIAL = Path("/data/qwen4-reference/stock/encoding_qwen4.py")
MSG = "What does it print?\n\n```python\nx = 3\nprint(x)\n```"


def asm(fmt="chat", text=MSG, sep=""):
    return Assembled(fmt, text, sep, {})


def test_raw_is_the_text_itself():
    p = channels.wrap("raw", asm("comment", "x = 1\nprint(x)  # ->", " "))
    assert p.text == "x = 1\nprint(x)  # ->"
    assert p.answer_join == "continue_data" and p.separator == " " and p.terminator == "\n"


def test_supported_nothink_exact_string():
    p = channels.wrap("chat_nothink", asm())
    assert p.text == ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                      "<|im_start|>user\n" + MSG + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
    assert p.answer_join == "new_segment" and p.terminator == "<|im_end|>"
    assert p.text[p.data_offset:].startswith(MSG)
    assert [s.special for s in p.segments] == [True, False, True, True, False, True, True, True, True]


def test_historical_cue_exact_string():
    p = channels.wrap("chat_cue_historical", asm())
    assert p.text == ("<|im_start|>user\n" + MSG +
                      "<|im_end|>\n<|im_start|>assistant\n<think></think>\nAnswer: ")
    assert p.answer_join == "single_string" and p.text.endswith(": ")
    assert p.text[p.data_offset:].startswith(MSG)


def test_channels_are_distinct_and_format_bound():
    texts = {channels.wrap(c, asm()).text for c in ("chat_nothink", "chat_cue_historical")}
    assert len(texts) == 2
    with pytest.raises(ValueError):
        channels.wrap("raw", asm("chat"))
    with pytest.raises(ValueError):
        channels.wrap("chat_nothink", asm("comment"))


def test_historical_cue_matches_phase8_builder_constants():
    src = Path("/data/repos/qwen4-research/project-vivisection/phase8/subjects/build.py")
    if not src.exists():
        pytest.skip("Vivisection Phase VIII builder not available")
    text = src.read_text()
    assert 'CHAT = "<|im_start|>user\\n"' in text
    assert 'ASSIST = "<|im_end|>\\n<|im_start|>assistant\\n<think></think>\\n"' in text
    assert '"Answer: "' in text
    assert channels.Qwen4HistoricalCue.CHAT == "<|im_start|>user\n"
    assert channels.Qwen4HistoricalCue.ASSIST == "<|im_end|>\n<|im_start|>assistant\n<think></think>\n"


@pytest.mark.skipif(not OFFICIAL.exists(), reason="official Qwen4 encoder not available")
def test_nothink_matches_official_encoder_segments():
    spec = importlib.util.spec_from_file_location("encoding_qwen4", OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    enc = mod.Qwen4ChatEncoder(tokenizer=None)
    segs = enc.encode([{"role": "user", "content": MSG}], add_generation_prompt=True, reasoning_effort="off")
    ours = channels.wrap("chat_nothink", asm())
    assert [(s.text, s.allow_special) for s in segs if s.text] == [(s.text, s.special) for s in ours.segments]
    # enable_thinking=False is the same mode
    segs2 = enc.encode([{"role": "user", "content": MSG}], add_generation_prompt=True, enable_thinking=False)
    assert [(s.text, s.allow_special) for s in segs2] == [(s.text, s.allow_special) for s in segs]
    # and the answer is its own data segment in a completed assistant turn
    full = enc.encode([{"role": "user", "content": MSG}, {"role": "assistant", "content": "3"}],
                      reasoning_effort="off")
    texts = [(s.text, s.allow_special) for s in full if s.text]
    i = texts.index(("</think>", True))
    assert texts[i + 1] == ("3", False) and texts[i + 2] == ("<|im_end|>", True)
