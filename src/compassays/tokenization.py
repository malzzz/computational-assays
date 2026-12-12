"""Tokenizer adapters for slot qualification.

A tokenizer here needs three things: ``encode(text, special)``, the exact bytes
each token contributes when decoded (``piece``), and the vocabulary size.
Two adapters are provided:

``HFTokenizer``      a ``tokenizer.json`` via the ``tokenizers`` library
                     (byte-level BPE pieces are unmapped to raw bytes).
``NativeTokenizer``  the pinned llama.cpp runtime itself, through
                     ``native/batch_tokenize`` (vocabulary only; no weights, no
                     inference, CUDA devices hidden).

For Qwen4 the native tokenizer is authoritative: it is the one the native
runtime uses. Qualification runs both and records whether they agree.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import cached_property
from pathlib import Path
from typing import Protocol

REPO = Path(__file__).resolve().parents[2]
QWEN4_HF_TOKENIZER = Path("/data/qwen4-reference/stock/tokenizer-compat/tokenizer.json")
QWEN4_GGUF = Path("/data/repos/qwen4-research/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
NATIVE_BIN = REPO / "native" / "batch_tokenize"


class Tokenizer(Protocol):
    name: str
    fingerprint: str

    def encode(self, text: str, special: bool) -> list[int]: ...

    def piece(self, token_id: int) -> bytes: ...

    @property
    def vocab_size(self) -> int: ...


def _sha256_file(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if limit is None:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        else:
            h.update(f.read(limit))
    return h.hexdigest()


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level alphabet (as used by ByteLevel pre-tokenizers)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class HFTokenizer:
    def __init__(self, path: str | Path = QWEN4_HF_TOKENIZER):
        from tokenizers import Tokenizer as _T  # optional dependency

        self.path = Path(path)
        self._tok = _T.from_file(str(self.path))
        spec = json.loads(self.path.read_text())
        if (spec.get("decoder") or {}).get("type") != "ByteLevel":
            raise ValueError("HFTokenizer expects a byte-level BPE tokenizer.json")
        self._added = {t["id"]: t["content"] for t in spec.get("added_tokens", [])}
        self.name = f"hf:{self.path}"
        self.fingerprint = _sha256_file(self.path)
        self._u2b = {u: b for b, u in _bytes_to_unicode().items()}

    def encode(self, text: str, special: bool) -> list[int]:
        # tokenizers always matches added special tokens; callers guarantee
        # that data text (special=False) contains no control strings.
        return self._tok.encode(text, add_special_tokens=False).ids

    @cached_property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size(with_added_tokens=True)

    @cached_property
    def _pieces(self) -> list[bytes]:
        out = []
        for i in range(self.vocab_size):
            if i in self._added:
                out.append(self._added[i].encode())
                continue
            s = self._tok.id_to_token(i)
            out.append(b"" if s is None else bytes(self._u2b[c] for c in s))
        return out

    def piece(self, token_id: int) -> bytes:
        # IDs past the tokenizer's vocabulary are the model's padding rows
        # (the Qwen4 GGUF pads 248,077 tokens to 248,320 with empty UNUSED pieces).
        return self._pieces[token_id] if token_id < len(self._pieces) else b""


class NativeTokenizer:
    """Persistent vocab-only llama.cpp tokenizer process."""

    def __init__(self, gguf: str | Path = QWEN4_GGUF, binary: str | Path = NATIVE_BIN):
        self.gguf = Path(gguf)
        self.binary = Path(binary)
        if not self.binary.exists():
            raise FileNotFoundError(f"{self.binary} missing; run native/build.sh")
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CUDA_VISIBLE_DEVICES": "",
               "OMP_NUM_THREADS": "1"}
        self._p = subprocess.Popen([str(self.binary), str(self.gguf)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, env=env)
        self.name = f"native:{self.gguf.name}"
        # identity: the binary, the pinned build provenance and the GGUF header bytes
        prov = REPO / "native" / "provenance.json"
        h = hashlib.sha256()
        h.update(_sha256_file(self.binary).encode())
        if prov.exists():
            h.update(prov.read_bytes())
        h.update(_sha256_file(self.gguf, limit=64 << 20).encode())
        self.fingerprint = h.hexdigest()
        self._vocab: list[bytes] | None = None
        self._attr: list[int] | None = None

    def _readline(self) -> str:
        line = self._p.stdout.readline()
        if not line:
            raise RuntimeError("native tokenizer exited")
        return line.decode()

    def encode(self, text: str, special: bool) -> list[int]:
        b = text.encode()
        self._p.stdin.write(f"T {1 if special else 0} {len(b)}\n".encode() + b)
        self._p.stdin.flush()
        parts = self._readline().split()
        n = int(parts[0])
        ids = [int(x) for x in parts[1:]]
        if len(ids) != n:
            raise RuntimeError("native tokenizer: malformed response")
        return ids

    def _load_vocab(self) -> None:
        self._p.stdin.write(b"V\n")
        self._p.stdin.flush()
        n = int(self._readline())
        vocab, attr = [], []
        for i in range(n):
            parts = self._readline().rstrip("\n").split(" ")
            if int(parts[0]) != i:
                raise RuntimeError("native tokenizer: vocabulary out of order")
            attr.append(int(parts[1]))
            vocab.append(bytes.fromhex(parts[2]) if len(parts) > 2 else b"")
        self._vocab, self._attr = vocab, attr

    @property
    def vocab_size(self) -> int:
        if self._vocab is None:
            self._load_vocab()
        return len(self._vocab)

    def piece(self, token_id: int) -> bytes:
        if self._vocab is None:
            self._load_vocab()
        return self._vocab[token_id]

    def close(self) -> None:
        if self._p.poll() is None:
            self._p.stdin.write(b"Q\n")
            self._p.stdin.flush()
            self._p.wait(timeout=30)

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


def open_tokenizer(spec: str) -> Tokenizer:
    """``hf[:path]`` or ``native[:gguf]``."""
    kind, _, path = spec.partition(":")
    if kind == "hf":
        return HFTokenizer(path or QWEN4_HF_TOKENIZER)
    if kind == "native":
        return NativeTokenizer(path or QWEN4_GGUF)
    raise ValueError(f"unknown tokenizer spec {spec!r}")
