"""Rational isogenies of prime degree ℓ (Vélu / Kohel) and the isogeny class of E/Q.

Why: the rank of E(Q) is an isogeny invariant, and a 2-descent costs roughly
|I|^{3/2} quartics to sift, so it is far cheaper on the curve of the isogeny
class with the smallest invariants (Cremona computed his tables this way).  The
driver runs the descent there and pulls generators back through the dual
isogeny; the image of E'(Q) under the dual has finite index in E(Q) (a power
of ℓ), which saturation at ℓ removes.

ℓ = 2.  Move the rational point T of order 2 to (0, 0) on y² = x³ + A x² + B x;
then E' : Y² = X³ - 2A X² + (A² - 4B) X and φ(x, y) = (y²/x², y (B - x²)/x²).

ℓ odd.  On the short model y² = x³ + a x + b a rational subgroup C of order ℓ
has kernel polynomial h(x) = ∏_{±P ∈ C∖O} (x - x(P)) ∈ Q[x] of degree
d = (ℓ-1)/2, a factor of the ℓ-division polynomial ψ_ℓ.  Kohel's formulas
(thesis, §2.4) give the codomain and the map from h = x^d - s1 x^{d-1} + s2 x^{d-2} - …:
    t = 6 (s1² - 2 s2) + d·b4·(…)     (see `_velu_odd` for the exact expressions),
    E' : a4' = a4 - 5t,  a6' = a6 - 7w,
    X = x + Σ_{Q ∈ C∖O} (x(P+Q) - x(Q))
      = [ (4x³ + 2·2a·x + 4b)(h'² - h'' h) - (6x² + 2a) h' h + (ℓ x - 2 s1) h² ] / h²,
    Y = y · dX/dx.
Finding h: the roots of h are x(P), x(2P), …, x(dP) with x(kP) = φ_k(x)/ψ_k²(x);
so in the algebra Q[x]/(ψ_ℓ) the elementary symmetric functions e_i of these
rational functions are *rational numbers* on the component belonging to C.
We compute e_1 in the algebra, its characteristic polynomial, the rational
roots c, and h = gcd(ψ_ℓ, e_1(x) - c) (refined with e_2 if the gcd is too big),
and finally verify that the root set of h is closed under [k].  This finds
every rational ℓ-isogeny (ℓ = 3, 5, 7, 11, 13 are the degrees that occur over Q
besides 2, 17, 19, 37, 43, 67, 163; we try ℓ ≤ 13).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd

from .curve import EllipticCurve
from .arith import rational_roots
from . import poly as P


# ---------------------------------------------------------------------------
# polynomial helpers over Q

def _monic(f):
    f = P.trim(f)
    return [Fraction(c) / f[-1] for c in f] if f else f


def _xgcd(f, g):
    """(d, u, v) with u f + v g = d (monic gcd) over Q."""
    r0, r1 = [Fraction(c) for c in P.trim(f)], [Fraction(c) for c in P.trim(g)]
    u0, u1 = [Fraction(1)], []
    v0, v1 = [], [Fraction(1)]
    while r1:
        q, r = P.div_q(r0, r1)
        r0, r1 = r1, P.trim(r)
        u0, u1 = u1, P.sub(u0, P.mul(q, u1))
        v0, v1 = v1, P.sub(v0, P.mul(q, v1))
    lc = r0[-1]
    return [c / lc for c in r0], [c / lc for c in u0], [c / lc for c in v0]


def _inv_mod(f, m):
    d, u, _ = _xgcd(f, m)
    if P.deg(d) != 0:
        return None
    _, r = P.div_q(u, m)
    return P.trim(r)


def _mod(f, m):
    _, r = P.div_q(f, m)
    return P.trim(r)


def _charpoly(g, m):
    """Characteristic polynomial of multiplication by g on Q[x]/(m) (Faddeev–LeVerrier)."""
    n = P.deg(m)
    cols = []
    for i in range(n):
        xi = [Fraction(0)] * i + [Fraction(1)]
        col = _mod(P.mul(xi, g), m)
        col = list(col) + [Fraction(0)] * (n - len(col))
        cols.append(col)
    M = [[cols[j][i] for j in range(n)] for i in range(n)]   # M[i][j]
    # Faddeev–LeVerrier: c_n = 1; M_1 = M; c_{n-k} = -tr(M_k)/k; M_{k+1} = M (M_k + c_{n-k} I)
    Mk = [row[:] for row in M]
    coeffs = [Fraction(0)] * (n + 1)
    coeffs[n] = Fraction(1)
    for k in range(1, n + 1):
        c = -sum(Mk[i][i] for i in range(n)) / k
        coeffs[n - k] = c
        if k == n:
            break
        for i in range(n):
            Mk[i][i] += c
        Mk = [[sum(M[i][l] * Mk[l][j] for l in range(n)) for j in range(n)] for i in range(n)]
    return coeffs


# ---------------------------------------------------------------------------
# kernel polynomials of odd prime degree

def kernel_polynomials(a: int, b: int, ell: int):
    """Monic h ∈ Q[x] of degree (ell-1)/2 whose roots are the x-coordinates of the
    nonzero points of a rational subgroup of order ell on y² = x³ + a x + b."""
    from .torsion import division_polynomials, multiplication_by_n_x
    d = (ell - 1) // 2
    psi = division_polynomials(a, b, ell + 1)
    f, e = psi[ell]
    assert e == 0
    psil = _monic(f)
    if ell == 3:
        return [[-r, Fraction(1)] for r in rational_roots(psil)]
    # x(kP) in the algebra Q[x]/(psil), k = 1..d
    xs = [[Fraction(0), Fraction(1)]]
    for k in range(2, d + 1):
        phin, psin2 = multiplication_by_n_x(a, b, k, psi)
        inv = _inv_mod(psin2, psil)
        if inv is None:
            return []
        xs.append(_mod(P.mul(phin, inv), psil))
    # elementary symmetric functions e_1, e_2 of xs in the algebra
    e1 = [Fraction(0)]
    for u in xs:
        e1 = P.add(e1, u)
    e1 = _mod(e1, psil)
    e2 = [Fraction(0)]
    for i in range(d):
        for j in range(i + 1, d):
            e2 = P.add(e2, P.mul(xs[i], xs[j]))
    e2 = _mod(e2, psil)
    out = []
    for c in rational_roots(_charpoly(e1, psil)):
        h = P.gcd_q(psil, P.sub(e1, [c]))
        h = _monic(h)
        cands = [h] if P.deg(h) == d else []
        if P.deg(h) > d:
            hm = h
            for c2 in rational_roots(_charpoly(_mod(e2, hm), hm)):
                h2 = _monic(P.gcd_q(hm, P.sub(e2, [c2])))
                if P.deg(h2) == d:
                    cands.append(h2)
        for h in cands:
            if _closed_under_multiplication(h, xs, psil) and all(h != k for k in out):
                out.append(h)
    return out


def _closed_under_multiplication(h, xs, psil):
    """Is the root set of h stable under x(P) -> x(kP) for k = 2..d ?  (h(x(kP)) ≡ 0 mod h)"""
    for u in xs[1:]:
        # evaluate h at u in the algebra Q[x]/(h) (u reduced mod h)
        um = _mod(u, h)
        val = [Fraction(0)]
        for coeff in reversed(h):
            val = _mod(P.add(P.mul(val, um), [coeff]), h)
        if P.trim(val):
            return False
    return True


# ---------------------------------------------------------------------------
# Vélu / Kohel

def _velu_odd(a: int, b: int, h, ell: int):
    """Codomain (a', b') and the rational function X(x) = N(x)/h(x)² for the
    isogeny with kernel polynomial h on y² = x³ + a x + b (Kohel's formulas)."""
    d = (ell - 1) // 2
    a, b = Fraction(a), Fraction(b)
    s1 = -h[d - 1] if d >= 1 else Fraction(0)
    s2 = h[d - 2] if d >= 2 else Fraction(0)
    s3 = -h[d - 3] if d >= 3 else Fraction(0)
    # b-invariants of y² = x³ + a x + b: b2 = 0, b4 = 2a, b6 = 4b
    b2, b4, b6 = Fraction(0), 2 * a, 4 * b
    t = 6 * (s1 * s1 - 2 * s2) + b2 * s1 + d * b4
    w = 10 * (s1 ** 3 - 3 * s1 * s2 + 3 * s3) + 2 * b2 * (s1 * s1 - 2 * s2) + 3 * b4 * s1 + d * b6
    a4p = a - 5 * t
    a6p = b - b2 * t - 7 * w
    hp = P.deriv(h)
    hpp = P.deriv(hp)
    F = [b6, 2 * b4, b2, Fraction(4)]            # 4x³ + b2 x² + 2 b4 x + b6
    Fp = [b4, b2, Fraction(6)]                   # 6x² + b2 x + b4
    N = P.add(P.sub(P.mul(F, P.sub(P.mul(hp, hp), P.mul(hpp, h))), P.mul(Fp, P.mul(hp, h))),
              P.mul([-2 * s1, Fraction(ell)], P.mul(h, h)))
    return a4p, a6p, P.trim(N)


class Isogeny:
    """A rational isogeny φ : E → E' of prime degree with E' given by its minimal model."""

    def __init__(self, E: EllipticCurve, degree: int, kernel):
        self.E = E
        self.degree = degree
        if degree == 2:
            T = kernel
            x0 = Fraction(T[0])
            a1, a2, a3, a4, a6 = E.ainvs
            self.urst = (Fraction(1), x0, -a1 / 2, -(a3 + a1 * x0) / 2)
            Es = E.transform(*self.urst)
            assert Es.a1 == 0 and Es.a3 == 0 and Es.a6 == 0
            self.A, self.B = Es.a2, Es.a4
            self.Es = Es
            self.Ep_raw = EllipticCurve([0, -2 * self.A, 0, self.A * self.A - 4 * self.B, 0])
        else:
            Es, self.urst = E.short_model()
            self.Es = Es
            a, b = int(Es.a4), int(Es.a6)
            self.h = kernel
            a4p, a6p, N = _velu_odd(a, b, kernel, degree)
            self.N = N
            self.h2 = P.mul(kernel, kernel)
            self.Ep_raw = EllipticCurve([0, 0, 0, a4p, a6p])
        self.Ep, self.urst_p = self.Ep_raw.minimal_model()
        self._dual = None

    def __call__(self, Pt):
        if Pt is None:
            return None
        x, y = EllipticCurve.map_point(Pt, self.urst)
        if self.degree == 2:
            if x == 0:
                return None
            X = y * y / (x * x)
            Y = y * (self.B - x * x) / (x * x)
        else:
            den = P.evaluate(self.h2, x)
            if den == 0:
                return None
            X = P.evaluate(self.N, x) / den
            # Y = y · dX/dx with X = N/h²: X' = (N' h² - N (h²)') / h⁴
            Np = P.evaluate(P.deriv(self.N), x)
            h2p = P.evaluate(P.deriv(self.h2), x)
            Y = y * (Np * den - P.evaluate(self.N, x) * h2p) / (den * den)
        assert self.Ep_raw.is_on((X, Y)), (self.E, Pt, X, Y)
        return EllipticCurve.map_point((X, Y), self.urst_p)

    def dual(self, Q):
        """φ̂(Q) ∈ E(Q) for Q on E' (φ̂ ∘ φ = ±[degree])."""
        if self._dual is None:
            self._dual = self._find_dual()
        psi, iso = self._dual
        R = psi(Q)
        return EllipticCurve.unmap_point(R, iso) if R is not None else None

    def _find_dual(self):
        """An isogeny E' -> E'' of the same degree with E'' ≅ E, plus the isomorphism E -> E''."""
        for psi in isogenies_of_degree(self.Ep, self.degree):
            iso = isomorphism(self.E, psi.Ep)
            if iso is not None:
                return psi, iso
        raise ArithmeticError("dual isogeny not found")


def isomorphism(E: EllipticCurve, F: EllipticCurve):
    """(u, r, s, t) with E.transform(u, r, s, t) == F, or None."""
    if E.j != F.j:
        return None
    c4, c6, C4, C6 = E.c4, E.c6, F.c4, F.c6
    cands = []
    if c4 != 0 and c6 != 0:
        u2 = (c6 / C6) / (c4 / C4) if C4 and C6 else None   # u² = (c6/C6)/(c4/C4)
        cands = [u2] if u2 is not None else []
    elif c6 == 0:   # j = 1728: u⁴ = c4 / C4
        q = c4 / C4
        from .arith import sqrt_exact
        for sgn in (1, -1):
            if sgn * q > 0:
                n, dd = sqrt_exact((sgn * q).numerator), sqrt_exact((sgn * q).denominator)
                if n is not None and dd is not None:
                    cands.append(sgn * Fraction(n, dd))
    else:           # j = 0: u⁶ = c6 / C6
        q = c6 / C6
        for sgn in (1, -1):
            r = _rational_root(sgn * q, 3)
            if r is not None and r > 0:
                cands.append(r)
    for u2 in cands:
        if u2 <= 0:
            continue
        from .arith import sqrt_exact
        n, dd = sqrt_exact(u2.numerator), sqrt_exact(u2.denominator)
        if n is None or dd is None:
            continue
        for u in (Fraction(n, dd), -Fraction(n, dd)):
            a1, a2, a3, a4, a6 = E.ainvs
            A1, A2, A3, A4, A6 = F.ainvs
            s = (A1 * u - a1) / 2
            r = (A2 * u * u - a2 + s * a1 + s * s) / 3
            t = (A3 * u ** 3 - a3 - r * a1) / 2
            if E.transform(u, r, s, t) == F:
                return (u, r, s, t)
    return None


def _rational_root(q: Fraction, k: int):
    if q < 0:
        return None
    n, d = q.numerator, q.denominator
    rn = round(n ** (1.0 / k))
    rd = round(d ** (1.0 / k))
    for cn in (rn - 1, rn, rn + 1):
        for cd in (rd - 1, rd, rd + 1):
            if cn > 0 and cd > 0 and cn ** k == n and cd ** k == d:
                return Fraction(cn, cd)
    return None


def _frobenius_filter(E: EllipticCurve, ell: int, nprimes: int = 25) -> bool:
    """Necessary condition for a rational ℓ-isogeny: for every good prime p the
    Frobenius polynomial X² - a_p X + p has a root in F_ℓ (E[ℓ] has a stable line)."""
    from .arith import primes_upto, legendre
    Emin, _ = E.minimal_model()
    disc = int(Emin.disc)
    count = 0
    for p in primes_upto(2000):
        if p == ell or disc % p == 0:
            continue
        ap = Emin.ap(p)
        D = (ap * ap - 4 * p) % ell
        if ell == 2:
            return True
        if D and legendre(D, ell) == -1:
            return False
        count += 1
        if count >= nprimes:
            break
    return True


_ISOGENY_CACHE: dict = {}


def isogenies_of_degree(E: EllipticCurve, ell: int):
    key = (tuple(E.ainvs), ell)
    if key in _ISOGENY_CACHE:
        return _ISOGENY_CACHE[key]
    if ell == 2:
        out = [Isogeny(E, 2, T) for T in E.two_torsion_points()]
    elif not _frobenius_filter(E, ell):
        out = []
    else:
        Es, _ = E.short_model()
        out = [Isogeny(E, ell, h) for h in kernel_polynomials(int(Es.a4), int(Es.a6), ell)]
    _ISOGENY_CACHE[key] = out
    return out


ISOGENY_DEGREES = (2, 3, 5, 7)   # 11 and 13 occur over Q but their kernel search is slow (ψ_ℓ of degree 60, 84)


def isogeny_class(E: EllipticCurve, degrees=ISOGENY_DEGREES, max_size: int = 8):
    """Curves reachable from E by chains of rational isogenies of the given prime
    degrees, as (curve, chain of isogenies from the minimal model of E) pairs; the
    first entry is E's minimal model with the empty chain."""
    Emin, urst0 = E.minimal_model()
    out = [(Emin, [])]
    seen = {tuple(Emin.ainvs)}
    frontier = [(Emin, [])]
    while frontier and len(out) < max_size:
        new = []
        for C, chain in frontier:
            for ell in degrees:
                for phi in isogenies_of_degree(C, ell):
                    key = tuple(phi.Ep.ainvs)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append((phi.Ep, chain + [phi]))
                    new.append((phi.Ep, chain + [phi]))
        frontier = new
    return out, urst0


def pull_back(chain, Q):
    """Map a point on the last curve of `chain` back to the first through the duals."""
    for phi in reversed(chain):
        Q = phi.dual(Q)
    return Q


def push_forward(chain, Pt):
    for phi in chain:
        Pt = phi(Pt)
    return Pt
