"""Rational torsion of an elliptic curve over Q.

Method.  By Mazur's theorem E(Q)_tors is one of Z/n (n <= 10 or 12) or
Z/2 x Z/2n (n <= 4).  Reduction modulo good primes p >= 3 is injective on
torsion, so #E(Q)_tors divides gcd_p #E(F_p).  For each n dividing that bound
the points of order dividing n are the integer roots (Nagell-Lutz) of the
n-division polynomial on an integral short model y^2 = x^3 + A x + B, lifted to
points and checked to have finite order; the union is the whole torsion group.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd

from .curve import EllipticCurve
from .arith import integer_roots, primes_upto
from . import poly as P

MAZUR_ORDERS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16)


def division_polynomials(A, B, nmax):
    """psi_n for y^2 = x^3 + A x + B, n = 0..nmax, as pairs (f, e) meaning
    f(x) * (2y)^e with e in {0,1}; (2y)^2 is replaced by 4(x^3+Ax+B)."""
    F4 = [4 * B, 4 * A, 0, 4]  # (2y)^2

    def mul(u, v):
        (p1, e1), (p2, e2) = u, v
        prod = P.mul(p1, p2)
        if e1 + e2 == 2:
            return (P.mul(prod, F4), 0)
        return (prod, e1 + e2)

    def sub(u, v):
        (p1, e1), (p2, e2) = u, v
        assert e1 == e2, "parity mismatch"
        return (P.sub(p1, p2), e1)

    def div2y(u):
        p1, e1 = u
        if e1 == 1:
            return (p1, 0)
        q, r = P.div_q(p1, F4)
        assert not r
        return ([Fraction(c) for c in q], 1)

    psi = [None] * (nmax + 1)
    psi[0] = ([], 0)
    psi[1] = ([1], 0)
    if nmax >= 2:
        psi[2] = ([1], 1)
    if nmax >= 3:
        psi[3] = ([-A * A, 12 * B, 6 * A, 0, 3], 0)
    if nmax >= 4:
        psi[4] = (P.scale([-8 * B * B - A ** 3, -4 * A * B, -5 * A * A, 20 * B, 5 * A, 0, 1], 2), 1)
    for n in range(5, nmax + 1):
        m = n // 2
        if n % 2:
            psi[n] = sub(mul(psi[m + 2], mul(psi[m], mul(psi[m], psi[m]))),
                         mul(psi[m - 1], mul(psi[m + 1], mul(psi[m + 1], psi[m + 1]))))
        else:
            t = sub(mul(psi[m + 2], mul(psi[m - 1], psi[m - 1])),
                    mul(psi[m - 2], mul(psi[m + 1], psi[m + 1])))
            psi[n] = div2y(mul(psi[m], t))
    return [(P.trim([Fraction(c) for c in f]), e) for f, e in psi]


def multiplication_by_n_x(A, B, n, psi=None):
    """(phi_n, psi_n^2) with x(nP) = phi_n(x)/psi_n^2(x) on y^2 = x^3 + Ax + B."""
    if psi is None:
        psi = division_polynomials(A, B, n + 1)
    F4 = [4 * B, 4 * A, 0, 4]

    def sq(u):
        f, e = u
        s = P.mul(f, f)
        return P.mul(s, F4) if e else s

    def prod(u, v):
        (f1, e1), (f2, e2) = u, v
        s = P.mul(f1, f2)
        assert (e1 + e2) % 2 == 0
        return P.mul(s, F4) if e1 + e2 == 2 else s

    psin2 = sq(psi[n])
    phin = P.sub(P.mul([0, 1], psin2), prod(psi[n - 1], psi[n + 1]))
    return phin, psin2


def torsion_bound(E: EllipticCurve, nprimes: int = 12) -> int:
    Emin, _ = E.minimal_model()
    disc = int(Emin.disc)
    g = 0
    cnt = 0
    for p in primes_upto(500):
        if p < 3 or disc % p == 0:
            continue
        g = gcd(g, p + 1 - Emin.ap(p))
        cnt += 1
        if cnt >= nprimes or g == 1:
            break
    return g


def torsion_points(E: EllipticCurve):
    """All rational torsion points of E (including O), as points on E."""
    Es, urst = E.short_model()
    A, B = int(Es.a4), int(Es.a6)
    bound = torsion_bound(E)
    orders = [n for n in MAZUR_ORDERS if n > 1 and bound % n == 0]
    if not orders:
        return [None]
    nmax = max(orders)
    psi = division_polynomials(A, B, nmax + 1)
    F = [B, A, 0, 1]
    pts = {None}
    for n in orders:
        f, e = psi[n]
        g = P.primitive(P.mul(f, F) if e else f)
        for x in integer_roots(g):
            Q = Es.lift_x(Fraction(x))
            if Q is None:
                continue
            if Es.order(Q, 16) is not None:
                pts.add(Q)
                pts.add(Es.neg(Q))
    out = []
    for Q in pts:
        out.append(EllipticCurve.unmap_point(Q, urst) if Q is not None else None)
    return out


def torsion_structure(E: EllipticCurve):
    """(invariants, generators): invariants [] , [n] or [2, 2m] and matching generators."""
    pts = [Q for Q in torsion_points(E) if Q is not None]
    N = len(pts) + 1
    if N == 1:
        return [], []
    orders = {Q: E.order(Q, 16) for Q in pts}
    two = [Q for Q in pts if orders[Q] == 2]
    if len(two) == 3:
        m = N // 2
        g1 = next(Q for Q in pts if orders[Q] == m)
        span = set()
        R = None
        for k in range(m):
            span.add(R)
            R = E.add(R, g1)
        g2 = next(Q for Q in two if Q not in span)
        if m == 2:
            return [2, 2], [g2, g1]
        return [2, m], [g2, g1]
    g = next(Q for Q in pts if orders[Q] == N)
    return [N], [g]
