"""Exact arithmetic helpers."""
import random
from fractions import Fraction

from ecrank.arith import (is_square, sqrt_exact, valuation, is_prime, factor, squarefree_part,
                          legendre, sqrt_mod_prime, integer_roots, rational_roots, primes_upto)
from ecrank import poly as P


def test_squares_and_valuations():
    for n in range(0, 2000):
        assert is_square(n) == (int(n ** 0.5 + 0.5) ** 2 == n)
    assert sqrt_exact(10 ** 40) == 10 ** 20 and sqrt_exact(10 ** 40 + 1) is None
    assert valuation(2 ** 10 * 3 ** 4, 2) == 10 and valuation(2 ** 10 * 3 ** 4, 3) == 4


def test_primes_and_factoring():
    ps = primes_upto(1000)
    assert len(ps) == 168 and ps[:5] == [2, 3, 5, 7, 11]
    for p in ps:
        assert is_prime(p)
    assert not is_prime(561) and not is_prime(1105) and is_prime(2 ** 61 - 1)
    rng = random.Random(1)
    for _ in range(50):
        n = rng.randrange(2, 10 ** 12)
        f = factor(n)
        prod = 1
        for p, e in f.items():
            assert is_prime(p)
            prod *= p ** e
        assert prod == n
    assert squarefree_part(72) == 2 and squarefree_part(-18) == -2


def test_legendre_and_sqrt_mod():
    for p in (3, 5, 7, 11, 13, 101, 1009, 65537):
        for a in range(1, min(p, 60)):
            l = legendre(a, p)
            r = sqrt_mod_prime(a, p)
            if l == 1:
                assert r is not None and r * r % p == a % p
            else:
                assert r is None and l == -1


def test_integer_and_rational_roots():
    # (x - 3)(x + 5)(2x - 1)(x^2 + 1)
    f = [Fraction(1)]
    for g in ([-3, 1], [5, 1], [-1, 2], [1, 0, 1]):
        f = P.mul(f, [Fraction(c) for c in g])
    assert sorted(rational_roots(f)) == [Fraction(-5), Fraction(1, 2), Fraction(3)]
    g = P.mul([Fraction(-10 ** 30), Fraction(1)], [Fraction(7), Fraction(1)])
    assert sorted(integer_roots([int(c) for c in g])) == [-7, 10 ** 30]
