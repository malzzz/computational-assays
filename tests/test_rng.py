"""The generator's randomness is fully specified and pinned."""
from collections import Counter

from compassays.rng import DetRNG, derive_seed


def test_splitmix_reference_vector():
    r = DetRNG("0123456789abcdef" * 4)
    assert [r.next_u64() for _ in range(3)] == [1547611027431991965, 15380727978956804243, 3427440727199435966]


def test_seed_derivation_reference():
    assert derive_seed("a", 1, "b") == "97216dabd009b611c17af013e7ae6dacfa8a1bca0d27e4d79624b836928b7648"
    assert derive_seed("ab", "c") != derive_seed("a", "bc")  # length-prefixed, unambiguous


def test_derived_methods_reference():
    r = DetRNG(derive_seed("x"))
    assert r.sample(list(range(20)), 5) == [1, 16, 10, 13, 2]
    assert r.below(10) == 0
    assert r.randint(3, 9) == 3


def test_children_are_independent_of_consumption():
    a = DetRNG(derive_seed("p"))
    c1 = a.child("k").next_u64()
    a.next_u64()
    assert a.child("k").next_u64() == c1


def test_below_is_unbiased_enough():
    r = DetRNG(derive_seed("uniform"))
    c = Counter(r.below(7) for _ in range(70000))
    assert all(9400 < v < 10600 for v in c.values())


def test_shuffle_and_sample_are_permutations():
    r = DetRNG(derive_seed("perm"))
    xs = list(range(50))
    r.shuffle(xs)
    assert sorted(xs) == list(range(50))
    s = r.sample(range(50), 50)
    assert sorted(s) == list(range(50))
