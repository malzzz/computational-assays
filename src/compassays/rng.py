"""Deterministic, fully specified randomness.

Python's ``random`` module is not used: its derived methods (``choice``,
``shuffle``, ``sample``) have changed between versions. Every draw here is
defined by SHA-256 seed derivation and a SplitMix64 stream with rejection
sampling, so a panel can be regenerated bit-for-bit from its recorded salt on
any Python version, or reimplemented in another language.
"""
from __future__ import annotations

import hashlib
from typing import Sequence, TypeVar

T = TypeVar("T")

_MASK64 = (1 << 64) - 1
NAMESPACE = "computational-assays/v1"


def derive_seed(*parts: object) -> str:
    """Hex SHA-256 of the namespace and the parts, joined unambiguously."""
    h = hashlib.sha256()
    h.update(NAMESPACE.encode())
    for p in parts:
        b = repr(p).encode() if not isinstance(p, (bytes, str)) else (p.encode() if isinstance(p, str) else p)
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


class DetRNG:
    """SplitMix64 stream seeded from a hex seed string."""

    def __init__(self, seed_hex: str):
        if len(seed_hex) < 16:
            raise ValueError("seed must be at least 64 bits of hex")
        self.seed_hex = seed_hex
        self._state = int(seed_hex[:16], 16)

    def child(self, *parts: object) -> "DetRNG":
        """Independent named sub-stream; does not consume from this stream."""
        return DetRNG(derive_seed(self.seed_hex, *parts))

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        """Uniform integer in [0, n) by rejection sampling."""
        if n <= 0:
            raise ValueError("n must be positive")
        if n == 1:
            return 0
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            x = self.next_u64()
            if x < limit:
                return x % n

    def randint(self, lo: int, hi: int) -> int:
        """Uniform integer in [lo, hi] inclusive."""
        if hi < lo:
            raise ValueError(f"empty range [{lo}, {hi}]")
        return lo + self.below(hi - lo + 1)

    def choice(self, seq: Sequence[T]) -> T:
        if not seq:
            raise ValueError("choice from empty sequence")
        return seq[self.below(len(seq))]

    def shuffle(self, items: list) -> None:
        """In-place Fisher-Yates."""
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]

    def sample(self, seq: Sequence[T], k: int) -> list[T]:
        if k > len(seq):
            raise ValueError(f"sample of {k} from {len(seq)}")
        pool = list(seq)
        # partial Fisher-Yates from the front
        for i in range(k):
            j = i + self.below(len(pool) - i)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]

    def bernoulli(self, num: int, den: int) -> bool:
        """True with probability num/den, exactly."""
        return self.below(den) < num
