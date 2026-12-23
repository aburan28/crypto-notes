"""Direct search for rational points of bounded naive height on E/Q.

A rational point has x = m/n^2, y = k/n^3 with gcd(m, n) = 1 (on an integral
model).  Completing the square, (2y + a1 x + a3)^2 = 4x^3 + b2 x^2 + 2 b4 x + b6,
so with Y = 2y + a1 x + a3 = k/n^3 we need
    k^2 = 4 m^3 + b2 m^2 n^2 + 2 b4 m n^4 + b6 n^6.
We enumerate n ≥ 1, |m| ≤ B with max(|m|, n^2) ≤ B (naive height ≤ log B),
sieving the right-hand side with quadratic-residue tables modulo small primes.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, isqrt, exp

from .curve import EllipticCurve
from .arith import sqrt_exact


def search_points(E: EllipticCurve, height_bound: float, primes=(3, 5, 7, 11, 13, 17, 19, 23, 29, 31),
                  limit: int | None = None):
    """All rational points with naive height h(x) <= height_bound (plus sign pairs),
    i.e. x = m/n^2 with max(|m|, n^2) <= exp(height_bound), on the integral model E."""
    assert E.is_integral()
    B = int(exp(height_bound)) + 1
    b2, b4, b6 = int(E.b2), int(E.b4), int(E.b6)
    a1, a3 = E.a1, E.a3

    def rhs(m, n):
        n2 = n * n
        return 4 * m ** 3 + b2 * m * m * n2 + 2 * b4 * m * n2 * n2 + b6 * n2 ** 3

    # The small primes are combined into one residue pattern modulo Q, stepped
    # through class by class; the rest are applied to the survivors.  Q is kept
    # below the width of the m-range, or building the pattern costs more than
    # the scan it saves.
    small, Q = [], 1
    for q in primes:
        if q <= 13 and Q * q * 4 <= 2 * B:
            small.append(q)
            Q *= q
    large = [q for q in primes if q not in small]
    tables = {}
    for q in primes:
        sq = bytearray(q)
        for v in range(q):
            sq[v * v % q] = 1
        tab = bytearray(q * q)
        for mm in range(q):
            for nn in range(q):
                tab[mm * q + nn] = sq[rhs(mm, nn) % q]
        tables[q] = tab

    out = []
    n = 1
    while n * n <= B:
        acc = None
        for q in small:
            tab, r = tables[q], n % q
            row = bytes(tab[j * q + r] for j in range(q))
            mask = int.from_bytes(row * (Q // q), "little")
            acc = mask if acc is None else acc & mask
        if acc is None:
            allowed = [0]
            step = 1
        else:
            patt = acc.to_bytes(Q, "little")
            allowed = []
            i = patt.find(1)
            while i >= 0:
                allowed.append(i)
                i = patt.find(1, i + 1)
            step = Q
        lq = [(q, tables[q], n % q) for q in large]
        for m0 in allowed:
            start = -B + (m0 + B) % step
            for m in range(start, B + 1, step):
                if gcd(m, n) != 1:
                    continue
                if not all(tab[(m % q) * q + r] for q, tab, r in lq):
                    continue
                v = rhs(m, n)
                if v < 0:
                    continue
                k = sqrt_exact(v)
                if k is None:
                    continue
                x = Fraction(m, n * n)
                Y = Fraction(k, n ** 3)
                y = (Y - a1 * x - a3) / 2
                P = (x, y)
                assert E.is_on(P)
                out.append(P)
                if k:
                    out.append(E.neg(P))
                if limit and len(out) >= limit:
                    return out
        n += 1
    return out
