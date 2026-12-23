"""Tate's algorithm: Kodaira type, conductor exponent and Tamagawa number of an
elliptic curve over Q at a prime p (Silverman, Advanced Topics IV.9.4; Cremona,
Algorithms for Modular Elliptic Curves, §3.2).  The conductor exponent is taken
from Ogg's formula f_p = v_p(Δ) + 1 - m, where m is the number of irreducible
components of the special fibre of the minimal regular model."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .curve import EllipticCurve
from .arith import valuation, legendre, factor
from .poly import roots_mod_p, mod_p, divmod_mod, trim


@dataclass
class LocalData:
    p: int
    kodaira: str
    f: int
    cp: int
    vdisc: int
    split: bool | None
    model: EllipticCurve
    urst: tuple


def _quadratic_roots_mod_p(a, b, c, p):
    """Number of roots in F_p of a T^2 + b T + c (a != 0 mod p), counted without multiplicity;
    returns (n_roots, has_double_root)."""
    rs = roots_mod_p([c % p, b % p, a % p], p)
    if len(rs) == 1:
        # distinguish a double root from a single simple root (impossible for a quadratic
        # over a field: a single root means it is double)
        return 1, True
    return len(rs), False


def _int(a: Fraction) -> int:
    assert a.denominator == 1, a
    return a.numerator


def _ainvs(E):
    return [_int(a) for a in E.ainvs]


def local_data(E: EllipticCurve, p: int) -> LocalData:
    Emin, urst0 = E.minimal_model()
    return _tate(Emin, p, urst0)


def _tate(E: EllipticCurve, p: int, urst) -> LocalData:
    """Run Tate's algorithm on an integral model E at p.  If the model is found
    to be non-minimal at p it is scaled down and the algorithm restarts."""
    model0 = E
    while True:
        a1, a2, a3, a4, a6 = _ainvs(E)
        disc = _int(E.disc)
        if disc % p:
            return LocalData(p, "I0", 0, 1, 0, None, E, urst)
        n = valuation(disc, p)
        # --- step 2: move the singular point to (0, 0) -------------------
        r, t = _singular_point(E, p)
        E = E.transform(1, r, 0, t)
        urst = EllipticCurve.compose(urst, (1, r, 0, t))
        a1, a2, a3, a4, a6 = _ainvs(E)
        b2 = _int(E.b2)
        assert a3 % p == 0 and a4 % p == 0 and a6 % p == 0
        # --- step 3: multiplicative -----------------------------------------
        if b2 % p:
            # T^2 + a1 T - a2 splits over F_p ?
            nroots, _ = _quadratic_roots_mod_p(1, a1, -a2, p)
            split = nroots == 2
            cp = n if split else (2 if n % 2 == 0 else 1)
            return LocalData(p, "I%d" % n, 1, cp, n, split, E, urst)
        # --- step 4: II ------------------------------------------------------
        if a6 % p ** 2:
            return LocalData(p, "II", n, 1, n, None, E, urst)
        # --- step 5: III -----------------------------------------------------
        if _int(E.b8) % p ** 3:
            return LocalData(p, "III", n - 1, 2, n, None, E, urst)
        # --- step 6: IV ------------------------------------------------------
        if _int(E.b6) % p ** 3:
            nroots, _ = _quadratic_roots_mod_p(1, a3 // p, -(a6 // p ** 2), p)
            return LocalData(p, "IV", n - 2, 3 if nroots == 2 else 1, n, None, E, urst)
        # --- step 7: make p | a1, a2 ; p^2 | a3, a4 ; p^3 | a6 ---------------
        s, t = _step7_shift(E, p)
        E = E.transform(1, 0, s, t)
        urst = EllipticCurve.compose(urst, (1, 0, s, t))
        a1, a2, a3, a4, a6 = _ainvs(E)
        assert a1 % p == 0 and a2 % p == 0 and a3 % p ** 2 == 0 and a4 % p ** 2 == 0 and a6 % p ** 3 == 0, (E, p)
        # cubic P(T) = T^3 + (a2/p) T^2 + (a4/p^2) T + a6/p^3 mod p
        P = [a6 // p ** 3, a4 // p ** 2, a2 // p, 1]
        roots = roots_mod_p(P, p)
        mults = _multiplicities(P, roots, p)
        if len(roots) == 3 or (len(roots) == 1 and mults[0] == 1) or (len(roots) == 0):
            # distinct roots (possibly not all in F_p): I0*
            return LocalData(p, "I0*", n - 4, 1 + len(roots), n, None, E, urst)
        if max(mults) == 2:
            # ----- I_m* : double root -----------------------------------
            dbl = roots[mults.index(2)]
            E = E.transform(1, p * dbl, 0, 0)
            urst = EllipticCurve.compose(urst, (1, p * dbl, 0, 0))
            m = 1
            # now the double root is at 0: p^2 | a2? (a2/p has T=0 as double root => p | a4/p^2, p | a6/p^3)
            while True:
                a1, a2, a3, a4, a6 = _ainvs(E)
                # quadratic Y^2 + (a3/p^(k+1)) Y - a6/p^(2k+2)  with k = (m+1)//2 ...
                k = (m + 1) // 2
                if m % 2 == 1:
                    # Y^2 + a3/p^(k+1) Y - a6/p^(2k+2)
                    A, B, C = 1, a3 // p ** (k + 1), -(a6 // p ** (2 * k + 2))
                else:
                    # (a2/p) X^2 + (a4/p^(k+2)) X + a6/p^(2k+3)
                    A, B, C = a2 // p, a4 // p ** (k + 2), a6 // p ** (2 * k + 3)
                rs = roots_mod_p([C % p, B % p, A % p], p)
                if len(rs) == 1:
                    # double root: translate and continue
                    rt = rs[0]
                    if m % 2 == 1:
                        tt = p ** (k + 1) * rt
                        E = E.transform(1, 0, 0, tt)
                        urst = EllipticCurve.compose(urst, (1, 0, 0, tt))
                    else:
                        rr = p ** (k + 1) * rt
                        E = E.transform(1, rr, 0, 0)
                        urst = EllipticCurve.compose(urst, (1, rr, 0, 0))
                    m += 1
                    continue
                cp = 4 if len(rs) == 2 else 2
                return LocalData(p, "I%d*" % m, n - 4 - m, cp, n, None, E, urst)
        # ----- triple root ------------------------------------------------
        tr = roots[0]
        E = E.transform(1, p * tr, 0, 0)
        urst = EllipticCurve.compose(urst, (1, p * tr, 0, 0))
        a1, a2, a3, a4, a6 = _ainvs(E)
        assert a2 % p ** 2 == 0 and a4 % p ** 3 == 0 and a6 % p ** 4 == 0
        # Y^2 + (a3/p^2) Y - a6/p^4
        rs = roots_mod_p([(-(a6 // p ** 4)) % p, (a3 // p ** 2) % p, 1], p)
        if len(rs) != 1:
            return LocalData(p, "IV*", n - 6, 3 if len(rs) == 2 else 1, n, None, E, urst)
        tt = p ** 2 * rs[0]
        E = E.transform(1, 0, 0, tt)
        urst = EllipticCurve.compose(urst, (1, 0, 0, tt))
        a1, a2, a3, a4, a6 = _ainvs(E)
        assert a3 % p ** 3 == 0 and a6 % p ** 5 == 0
        if a4 % p ** 4:
            return LocalData(p, "III*", n - 7, 2, n, None, E, urst)
        if a6 % p ** 6:
            return LocalData(p, "II*", n - 8, 1, n, None, E, urst)
        # non-minimal: scale down and restart
        E = E.transform(p, 0, 0, 0)
        urst = EllipticCurve.compose(urst, (p, 0, 0, 0))


def _multiplicities(P, roots, p):
    out = []
    for r in roots:
        q = mod_p(P, p)
        m = 0
        while True:
            qq, rem = divmod_mod(q, [(-r) % p, 1], p)
            if rem:
                break
            q = qq
            m += 1
            if len(q) <= 1:
                break
        out.append(m)
    return out


def _singular_point(E: EllipticCurve, p: int):
    """Integers (r, t) with (r, t) reducing to the singular point of E mod p."""
    a1, a2, a3, a4, a6 = [a % p for a in _ainvs(E)]
    if p <= 3:
        for x in range(p):
            for y in range(p):
                F = (y * y + a1 * x * y + a3 * y - x ** 3 - a2 * x * x - a4 * x - a6) % p
                Fx = (a1 * y - 3 * x * x - 2 * a2 * x - a4) % p
                Fy = (2 * y + a1 * x + a3) % p
                if F == 0 and Fx == 0 and Fy == 0:
                    return x, y
        raise ValueError("no singular point mod %d" % p)
    b2, b4, b6 = _int(E.b2) % p, _int(E.b4) % p, _int(E.b6) % p
    # singular x is a repeated root of C(x) = 4x^3 + b2 x^2 + 2 b4 x + b6
    C = [b6, 2 * b4 % p, b2, 4]
    Cd = [2 * b4 % p, 2 * b2 % p, 12 % p]
    from .poly import gcd_mod
    g = gcd_mod(C, Cd, p)
    if len(g) == 2:
        x0 = (-g[0] * pow(g[1], -1, p)) % p
    else:
        # triple root
        x0 = (-b2 * pow(12, -1, p)) % p
    y0 = (-(a1 * x0 + a3) * pow(2, -1, p)) % p
    return x0, y0


def _step7_shift(E: EllipticCurve, p: int):
    """(s, t) such that after transform(1,0,s,t): p | a1, a2; p^2 | a3, a4; p^3 | a6."""
    a1, a2, a3, a4, a6 = _ainvs(E)
    if p == 2:
        for s in range(2):
            for t in range(8):
                F = E.transform(1, 0, s, t)
                A1, A2, A3, A4, A6 = _ainvs(F)
                if A1 % 2 == 0 and A2 % 2 == 0 and A3 % 4 == 0 and A4 % 4 == 0 and A6 % 8 == 0:
                    return s, t
        raise ValueError("step 7 failed at p=2")
    s = (-a1 * pow(2, -1, p)) % p
    A3 = a3  # unchanged by s with r=0?  a3' = a3 + 2t (independent of s)
    t = (-A3 * pow(2, -1, p * p)) % (p * p)
    return s, t


def kodaira_symbols(E: EllipticCurve) -> dict[int, LocalData]:
    Emin, urst0 = E.minimal_model()
    out = {}
    for p in sorted(factor(_int(Emin.disc))):
        out[p] = _tate(Emin, p, urst0)
    return out


def conductor(E: EllipticCurve) -> int:
    N = 1
    for p, ld in kodaira_symbols(E).items():
        N *= p ** ld.f
    return N


def tamagawa_product(E: EllipticCurve) -> int:
    c = 1
    for ld in kodaira_symbols(E).values():
        c *= ld.cp
    return c
