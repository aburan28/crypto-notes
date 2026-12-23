"""Dense univariate polynomials over Q (lists of Fractions, index = degree) and
modulo a prime.  Small, exact and dependency-free."""
from __future__ import annotations

from fractions import Fraction
from math import gcd
from functools import reduce


def trim(f):
    f = list(f)
    while f and f[-1] == 0:
        f.pop()
    return f


def deg(f) -> int:
    f = trim(f)
    return len(f) - 1  # -1 for the zero polynomial


def add(f, g):
    n = max(len(f), len(g))
    return trim([(f[i] if i < len(f) else 0) + (g[i] if i < len(g) else 0) for i in range(n)])


def sub(f, g):
    return add(f, [-c for c in g])


def mul(f, g):
    if not f or not g:
        return []
    out = [0] * (len(f) + len(g) - 1)
    for i, a in enumerate(f):
        if a == 0:
            continue
        for j, b in enumerate(g):
            out[i + j] += a * b
    return trim(out)


def scale(f, c):
    return trim([c * a for a in f])


def evaluate(f, x):
    r = 0
    for c in reversed(f):
        r = r * x + c
    return r


def deriv(f):
    return trim([i * c for i, c in enumerate(f)][1:])


def compose(f, g):
    """f(g(x))."""
    r = []
    for c in reversed(f):
        r = add(mul(r, g), [c])
    return r


def div_q(f, g):
    """Quotient and remainder over Q."""
    f = [Fraction(c) for c in trim(f)]
    g = [Fraction(c) for c in trim(g)]
    if not g:
        raise ZeroDivisionError
    q = [Fraction(0)] * max(0, len(f) - len(g) + 1)
    while f and len(f) >= len(g):
        c = f[-1] / g[-1]
        k = len(f) - len(g)
        q[k] = c
        for i, b in enumerate(g):
            f[i + k] -= c * b
        f = trim(f)
    return trim(q), f


def gcd_q(f, g):
    """Monic gcd over Q."""
    f, g = trim(f), trim(g)
    while g:
        f, g = g, div_q(f, g)[1]
    if not f:
        return []
    return [Fraction(c) / Fraction(f[-1]) for c in f]


def primitive(f):
    """Integer polynomial = f times the positive rational making it primitive."""
    f = trim([Fraction(c) for c in f])
    if not f:
        return []
    den = reduce(lambda a, b: a * b // gcd(a, b), (c.denominator for c in f), 1)
    ints = [int(c * den) for c in f]
    g = reduce(gcd, (abs(c) for c in ints), 0)
    if ints[-1] < 0:
        g = -g
    return [c // g for c in ints]


def content(f) -> int:
    return reduce(gcd, (abs(int(c)) for c in f), 0)


def resultant(f, g):
    """Resultant over Q by the subresultant-free Euclidean method."""
    f, g = trim([Fraction(c) for c in f]), trim([Fraction(c) for c in g])
    if not f or not g:
        return Fraction(0)
    res = Fraction(1)
    while True:
        df, dg = len(f) - 1, len(g) - 1
        if dg == 0:
            return res * g[0] ** df
        if df == 0:
            return res * f[0] ** dg
        _, r = div_q(f, g)
        if not r:
            return Fraction(0)
        dr = len(r) - 1
        res *= (-1) ** (df * dg) * g[-1] ** (df - dr)
        f, g = g, r


def discriminant(f):
    f = trim([Fraction(c) for c in f])
    n = len(f) - 1
    if n < 1:
        return Fraction(0)
    an = f[-1]
    return (-1) ** (n * (n - 1) // 2) * resultant(f, deriv(f)) / an


def shift(f, r):
    """f(x + r)."""
    return compose(f, [r, 1])


def reverse(f, n=None):
    """x^n f(1/x) (n defaults to deg f)."""
    f = trim(f)
    if n is None:
        n = len(f) - 1
    out = [0] * (n + 1)
    for i, c in enumerate(f):
        out[n - i] = c
    return trim(out)


# ---- modulo p -----------------------------------------------------------

def mod_p(f, p):
    return trim([int(c) % p for c in f])


def mul_mod(f, g, p):
    if not f or not g:
        return []
    out = [0] * (len(f) + len(g) - 1)
    for i, a in enumerate(f):
        if a:
            for j, b in enumerate(g):
                out[i + j] = (out[i + j] + a * b) % p
    return trim(out)


def divmod_mod(f, g, p):
    f, g = trim([c % p for c in f]), trim([c % p for c in g])
    inv = pow(g[-1], -1, p)
    q = [0] * max(0, len(f) - len(g) + 1)
    while f and len(f) >= len(g):
        c = f[-1] * inv % p
        k = len(f) - len(g)
        q[k] = c
        for i, b in enumerate(g):
            f[i + k] = (f[i + k] - c * b) % p
        f = trim(f)
    return trim(q), f


def gcd_mod(f, g, p):
    f, g = trim([c % p for c in f]), trim([c % p for c in g])
    while g:
        f, g = g, divmod_mod(f, g, p)[1]
    if not f:
        return []
    inv = pow(f[-1], -1, p)
    return [c * inv % p for c in f]


def powmod_poly(base, e, mod, p):
    """base^e modulo (mod, p)."""
    result = [1]
    base = divmod_mod(base, mod, p)[1]
    while e:
        if e & 1:
            result = divmod_mod(mul_mod(result, base, p), mod, p)[1]
        base = divmod_mod(mul_mod(base, base, p), mod, p)[1]
        e >>= 1
    return result


def roots_mod_p(f, p):
    """Roots in F_p of f (brute force for small p, Cantor-Zassenhaus otherwise)."""
    f = mod_p(f, p)
    if not f:
        return list(range(p))
    if p <= 2000:
        return [x for x in range(p) if evaluate(f, x) % p == 0]
    # gcd with x^p - x restricts to roots in F_p
    xp = powmod_poly([0, 1], p, f, p)
    g = gcd_mod(f, sub_mod(xp, [0, 1], p), p)
    return sorted(_split_roots(g, p))


def sub_mod(f, g, p):
    n = max(len(f), len(g))
    return trim([((f[i] if i < len(f) else 0) - (g[i] if i < len(g) else 0)) % p for i in range(n)])


def _split_roots(g, p):
    import random
    g = trim(g)
    if len(g) <= 1:
        return []
    if len(g) == 2:
        return [(-g[0] * pow(g[1], -1, p)) % p]
    rnd = random.Random(p * len(g))
    while True:
        a = rnd.randrange(p)
        h = powmod_poly([a, 1], (p - 1) // 2, g, p)
        h = sub_mod(h, [1], p)
        d = gcd_mod(g, h, p)
        if 1 < len(d) < len(g):
            q, _ = divmod_mod(g, d, p)
            return _split_roots(d, p) + _split_roots(q, p)
