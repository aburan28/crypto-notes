"""Saturation of a subgroup of E(Q) of full rank, and reduction of its basis.

Given independent points P_1..P_r of infinite order spanning a subgroup Λ of
finite index in E(Q)/E(Q)_tors, we enlarge Λ until it is p-saturated for every
prime p up to a bound:

* Index bound (when a height lower bound is available).  Every point with
  ĥ(P) < λ has naive height h(x(P)) < λ - lo, where lo is the lower bound of
  Silverman's height difference; searching all such points and finding only
  torsion proves ĥ ≥ λ on non-torsion points.  Hermite's inequality for the
  height lattice gives Reg(E) ≥ (λ/γ_r)^r, so the index satisfies
  [E(Q)/tors : Λ]^2 = Reg(Λ)/Reg(E) ≤ Reg(Λ) (γ_r/λ)^r.
* p-saturation test (Siksek, "Infinite descent on elliptic curves", 1995):
  reduce modulo good primes q with p | #E(F_q); if the images of P_1..P_r in
  ⊕_q E(F_q)/pE(F_q) have F_p-rank r then Λ is p-saturated (a point of Λ
  divisible by p in E(Q) would map to 0).  Otherwise the common kernel gives
  the only candidate relation Σ c_i P_i ∈ pE(Q) + E(Q)_tors, which is tested by
  exact p-division (rational roots of φ_p(x) - x0 ψ_p(x)^2 on a short model);
  a successful division enlarges Λ and the test is repeated.
* Finally the basis is LLL-reduced with respect to the height pairing.
"""
from __future__ import annotations

from fractions import Fraction
from math import log, sqrt, exp, floor

from .curve import EllipticCurve
from .arith import primes_upto, is_prime, factor, rational_roots, sqrt_mod_prime
import random
from math import isqrt
from .heights import canonical_height, height_matrix, regulator, height_difference_bound
from . import poly as P_
from .torsion import division_polynomials, multiplication_by_n_x, torsion_points

# Hermite constants gamma_r^r for r = 1..8 (exact values known)
_HERMITE_R = {1: 1.0, 2: 4 / 3, 3: 2.0, 4: 4.0, 5: 8.0, 6: 64 / 3, 7: 64.0, 8: 256.0}


def hermite_power(r: int) -> float:
    if r in _HERMITE_R:
        return _HERMITE_R[r]
    # Blichfeldt's upper bound gamma_r <= (2/π) Γ(2 + r/2)^(2/r)
    from math import gamma, pi
    return ((2 / pi) * gamma(2 + r / 2) ** (2 / r)) ** r


# ---------------------------------------------------------------------------
# finite field group

class _CurveModQ:
    def __init__(self, E: EllipticCurve, q: int):
        self.q = q
        self.a = [int(a.numerator * pow(a.denominator, -1, q)) % q for a in E.ainvs]
        a1, a2, a3, a4, a6 = self.a
        # (2y + a1 x + a3)^2 = 4x^3 + b2 x^2 + 2 b4 x + b6
        self.b = ((a1 * a1 + 4 * a2) % q, (a1 * a3 + 2 * a4) % q, (a3 * a3 + 4 * a6) % q)
        self._order = None

    def reduce(self, P):
        if P is None:
            return None
        x, y = P
        q = self.q
        if x.denominator % q == 0:
            return None
        return (x.numerator * pow(x.denominator, -1, q) % q, y.numerator * pow(y.denominator, -1, q) % q)

    def add(self, P, Q):
        if P is None:
            return Q
        if Q is None:
            return P
        q = self.q
        a1, a2, a3, a4, a6 = self.a
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if (y1 + y2 + a1 * x2 + a3) % q == 0:
                return None
            lam = (3 * x1 * x1 + 2 * a2 * x1 + a4 - a1 * y1) * pow(2 * y1 + a1 * x1 + a3, -1, q) % q
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, q) % q
        nu = (y1 - lam * x1) % q
        x3 = (lam * lam + a1 * lam - a2 - x1 - x2) % q
        y3 = (-(lam + a1) * x3 - nu - a3) % q
        return (x3, y3)

    def neg(self, P):
        if P is None:
            return None
        x, y = P
        return (x, (-y - self.a[0] * x - self.a[2]) % self.q)

    def mul(self, n, P):
        R = None
        while n:
            if n & 1:
                R = self.add(R, P)
            P = self.add(P, P)
            n >>= 1
        return R

    def random_point(self, rng):
        q = self.q
        a1, _, a3, _, _ = self.a
        b2, b4, b6 = self.b
        inv2 = pow(2, -1, q)
        while True:
            x = rng.randrange(q)
            rhs = (4 * x ** 3 + b2 * x * x + 2 * b4 * x + b6) % q
            Y = sqrt_mod_prime(rhs, q)
            if Y is None:
                continue
            if rng.randrange(2):
                Y = (-Y) % q
            y = (Y - a1 * x - a3) * inv2 % q
            return (x, y)

    def order(self, rng=None) -> int:
        """#E(F_q) by baby-step giant-step on the Hasse interval (Mestre/Shanks),
        falling back to a Legendre-symbol count if random points do not pin it down."""
        if self._order is not None:
            return self._order
        q = self.q
        rng = rng or random.Random(q)
        lo = q + 1 - 2 * isqrt(q) - 1
        hi = q + 1 + 2 * isqrt(q) + 1
        width = hi - lo + 1
        s = isqrt(width) + 1
        cand = None
        for _ in range(12):
            P = self.random_point(rng)
            baby = {}
            R = None
            small_order = None
            for j in range(s):
                baby[R] = j
                R = self.add(R, P)
                if R is None:              # ord(P) = j + 1 < s: list its multiples directly
                    small_order = j + 1
                    break
            if small_order is not None:
                found = {N for N in range(lo, hi + 1) if N % small_order == 0}
            else:
                # ord(P) >= s, so each block of s consecutive multipliers holds at most one N with N P = O
                step = R                   # s P
                Q = self.mul(lo, P)
                found = set()
                for i in range(s + 1):
                    # (lo + i s) P + j P = O  <=>  -(Q) = j P
                    j = baby.get(self.neg(Q))
                    if j is not None:
                        N = lo + i * s + j
                        if lo <= N <= hi:
                            found.add(N)
                    Q = self.add(Q, step)
            cand = found if cand is None else cand & found
            if len(cand) == 1:
                self._order = next(iter(cand))
                return self._order
        # fallback: exact count
        b2, b4, b6 = self.b
        chi = bytearray(q)
        for v in range(1, q):
            chi[v * v % q] = 1
        n = 1
        for x in range(q):
            r = (4 * x ** 3 + b2 * x * x + 2 * b4 * x + b6) % q
            n += 1 + (1 if chi[r] else -1) if r else 1
        self._order = n
        return n


def _mod_p_image_matrix(E, points, p, q, rng=None, max_group: int = 20000):
    """Rows: the coordinates of each point's image in G/pG, where G is the
    p-primary part of E(F_q) (an F_p-space of dimension 1 or 2), or None when
    p ∤ #E(F_q) or G is too large to enumerate.

    Cyclic G (order p^k, generator g): x ↦ c with p^{k-1} x = c · p^{k-1} g.
    Non-cyclic G ≅ Z/p^a × Z/p^b: G is enumerated (|G| ≤ max_group), pG listed,
    a basis of G/pG chosen and coordinates found by exhaustion.  The non-cyclic
    primes are essential when E has rational p-torsion: with E(Q)[2] ≠ 0, a
    point in the image of the dual of the 2-isogeny lies in 2E(F_q) for every q
    whose 2-primary part is cyclic, and only primes with E[2] ⊆ E(F_q) can
    show that it is not divisible by 2 in E(Q)."""
    C = _CurveModQ(E, q)
    rng = rng or random.Random(q * 7919 + p)
    n = C.order(rng)
    if n % p:
        return None
    m, k = n, 0
    while m % p == 0:
        m //= p
        k += 1
    pk1 = p ** (k - 1)
    for _ in range(8):
        g0 = C.mul(m, C.random_point(rng))
        if g0 is not None and C.mul(pk1, g0) is not None:
            # cyclic case
            h = C.mul(pk1, g0)
            table = {}
            R = None
            for c in range(p):
                table[R] = c
                R = C.add(R, h)
            rows = []
            for P in points:
                x = C.mul(pk1, C.mul(m, C.reduce(P)))
                c = table.get(x)
                if c is None:
                    return None
                rows.append([c])
            return rows
    if p ** k > max_group:
        return None
    # non-cyclic: enumerate G = m E(F_q)
    G = {None}
    tries = 0
    while len(G) < p ** k and tries < 200:
        tries += 1
        g = C.mul(m, C.random_point(rng))
        if g in G:
            continue
        # G <- G + <g>
        mult = [None]
        R = g
        while R is not None and R not in G:
            mult.append(R)
            R = C.add(R, g)
        new = set(G)
        for a_ in G:
            for b_ in mult[1:]:
                new.add(C.add(a_, b_))
        G = new
    if len(G) != p ** k:
        return None
    pG = {C.mul(p, x) for x in G}
    basis = []
    span = set(pG)
    for x in G:
        if x not in span:
            basis.append(x)
            new = set(span)
            for s_ in span:
                R = s_
                for _ in range(p - 1):
                    R = C.add(R, x)
                    new.add(R)
            span = new
            if len(span) == len(G):
                break
    dim = len(basis)
    rows = []
    for P in points:
        x = C.mul(m, C.reduce(P))
        found = None
        for c1 in range(p):
            for c2 in range(p if dim == 2 else 1):
                y = C.mul(c1, basis[0])
                if dim == 2:
                    y = C.add(y, C.mul(c2, basis[1]))
                if C.add(x, C.neg(y)) in pG:
                    found = [c1, c2][:dim]
                    break
            if found is not None:
                break
        if found is None:
            return None
        rows.append(found)
    return rows


def _neg(C, P):
    if P is None:
        return None
    x, y = P
    return (x, (-y - C.a[0] * x - C.a[2]) % C.q)


def _rank_mod_p(rows, p):
    """Rank over F_p of a matrix given as list of rows, plus a basis of the left kernel."""
    M = [row[:] for row in rows]
    n = len(M)
    if n == 0:
        return 0, []
    ncols = len(M[0])
    # augment with identity to track row operations
    A = [M[i] + [1 if j == i else 0 for j in range(n)] for i in range(n)]
    rank = 0
    pivrow = 0
    for col in range(ncols):
        piv = next((i for i in range(pivrow, n) if A[i][col] % p), None)
        if piv is None:
            continue
        A[pivrow], A[piv] = A[piv], A[pivrow]
        inv = pow(A[pivrow][col], -1, p)
        A[pivrow] = [v * inv % p for v in A[pivrow]]
        for i in range(n):
            if i != pivrow and A[i][col] % p:
                f = A[i][col]
                A[i] = [(u - f * v) % p for u, v in zip(A[i], A[pivrow])]
        pivrow += 1
        rank += 1
    kernel = [A[i][ncols:] for i in range(pivrow, n)]
    return rank, kernel


# ---------------------------------------------------------------------------
# p-division

def divide_point(E: EllipticCurve, Q, p: int):
    """All R in E(Q) with pR = Q (Q != O), by rational roots of φ_p(x) - x(Q) ψ_p(x)^2."""
    Es, urst = E.short_model()
    A, B = int(Es.a4), int(Es.a6)
    Qs = EllipticCurve.map_point(Q, urst)
    psi = division_polynomials(A, B, p + 1)
    phi, psi2 = multiplication_by_n_x(A, B, p, psi)
    poly = P_.sub(phi, P_.scale(psi2, Qs[0]))
    out = []
    for x in rational_roots(poly):
        R = Es.lift_x(x)
        if R is None:
            continue
        for RR in (R, Es.neg(R)):
            if Es.mul(p, RR) == Qs:
                out.append(EllipticCurve.unmap_point(RR, urst))
                break
    return out


# ---------------------------------------------------------------------------

class Saturator:
    def __init__(self, E: EllipticCurve, points, torsion=None, torsion_generators=None, verbose=False):
        self.E = E
        self.points = list(points)
        self.torsion = torsion if torsion is not None else torsion_points(E)
        if torsion_generators is None:
            from .torsion import torsion_structure
            torsion_generators = torsion_structure(E)[1]
        self.torsion_generators = list(torsion_generators)
        self.verbose = verbose
        self.log = []

    def saturate_at(self, p: int, max_primes: int = 40) -> bool:
        """Make the subgroup p-saturated in E(Q)/E(Q)_tors; returns True if proven.

        Saturation is modulo torsion, so a point P counts as divisible by p when
        P + T = pR for *some* torsion point T.  The sieve therefore carries one
        extra column per torsion generator: the images of the points in
        E(F_q)/(p E(F_q) + image of torsion) are what has to stay independent.
        Without those columns a point like (-7, 12) on 117a3, whose double root
        exists only after adding the 2-torsion point, is wrongly reported
        saturated (its image in E(F_q)/2E(F_q) equals the image of the torsion
        point, not zero)."""
        E = self.E
        r = len(self.points)
        if r == 0:
            return True
        tgens = [T for T in self.torsion_generators if T is not None]
        disc = int(E.minimal_model()[0].disc)
        while True:
            cols = self.points + tgens
            rows_all = [[] for _ in range(len(cols))]
            kernel = None
            used = 0
            for q in primes_upto(2 * 10 ** 6):
                if q < 5 or disc % q == 0 or q == p:
                    continue
                if any(P[0].denominator % q == 0 for P in cols):
                    continue
                if any(a.denominator % q == 0 for a in E.ainvs):
                    continue
                rows = _mod_p_image_matrix(E, cols, p, q)
                if rows is None:
                    continue
                used += 1
                for i in range(len(cols)):
                    rows_all[i] += rows[i]
                _, kernel = _rank_mod_p(rows_all, p)
                # saturated iff no relation involves the points themselves
                if all(all(c % p == 0 for c in vec[:r]) for vec in kernel or []):
                    return True
                if used >= max_primes:
                    break
            # not proven: try to divide the candidate relations
            divided = False
            for vec in kernel or []:
                i0 = next((i for i, c in enumerate(vec[:r]) if c % p), None)
                if i0 is None:
                    continue
                # normalise so that the pivot coefficient is 1: then P_{i0} lies in the
                # group generated by the p-th root, the other points and the torsion
                inv = pow(vec[i0], -1, p)
                vec = [c * inv % p for c in vec]
                Q = None
                for c, P in zip(vec, cols):
                    if c:
                        Q = E.add(Q, E.mul(c, P))
                for T in self.torsion:
                    target = E.add(Q, T) if T is not None else Q
                    if target is None:
                        continue
                    Rs = divide_point(E, target, p)
                    if Rs:
                        R = Rs[0]
                        self.log.append("index divisible by %d: replaced P%d by a %d-th root" % (p, i0 + 1, p))
                        self.points[i0] = R
                        divided = True
                        break
                if divided:
                    break
            if not divided:
                self.log.append("p = %d: sieve inconclusive after %d primes and no division found" % (p, used))
                return False

    def saturate(self, prime_bound: int):
        proven = []
        for p in primes_upto(prime_bound):
            ok = self.saturate_at(p)
            proven.append((p, ok))
        return proven


def height_lower_bound(E: EllipticCurve, search_height: float = 7.0):
    """A positive lower bound for the canonical height of every non-torsion point
    of E(Q), or None if the search is too shallow to give one.

    Every point with ĥ(P) < search_height + lo, where lo is Silverman's lower
    bound for ĥ - h(x), has naive height h(x) < search_height; so after an
    exhaustive search up to that naive height, the smallest canonical height
    found (or search_height + lo if nothing was found) is such a bound."""
    from .search import search_points
    Ei, urst = E.integral_model()
    lo, _ = height_difference_bound(Ei)
    lam = search_height + lo
    if lam <= 0:
        return None
    for Pi in search_points(Ei, search_height):
        P = EllipticCurve.unmap_point(Pi, urst)
        if E.order(P, 16) is None:
            lam = min(lam, canonical_height(E, P))
    return lam if lam > 0 else None


def index_bound_from_lambda(E: EllipticCurve, points, lam: float):
    """Hermite bound for the index of <points> in E(Q)/tors, given that every
    non-torsion point has canonical height at least lam > 0: a sublattice of
    index n has a nonzero vector of height at most gamma_r (Reg/n^2)^(1/r)."""
    r = len(points)
    reg = regulator(E, points)
    return floor(sqrt(reg * hermite_power(r) / lam ** r) + 1e-9)


def index_bound(E: EllipticCurve, points, search_height: float = 7.0):
    """(index bound, height lower bound) for the subgroup generated by `points`
    in E(Q)/tors; (None, None) when the search height is too small."""
    lam = height_lower_bound(E, search_height)
    if lam is None:
        return None, None
    return index_bound_from_lambda(E, points, lam), lam


def lll_reduce_points(E: EllipticCurve, points):
    """Basis of the same lattice with small height pairing (LLL, delta = 0.99)."""
    r = len(points)
    if r <= 1:
        return list(points)
    G = height_matrix(E, points)
    # integer LLL on the Gram matrix
    basis = [[1 if i == j else 0 for j in range(r)] for i in range(r)]

    def ip(u, v):
        return sum(u[i] * G[i][j] * v[j] for i in range(r) for j in range(r))

    def gso(b):
        bstar, mu = [], [[0.0] * r for _ in range(r)]
        for i in range(r):
            v = [float(x) for x in b[i]]
            for j in range(i):
                mu[i][j] = ip(b[i], bstar[j]) / ip(bstar[j], bstar[j])
                v = [a - mu[i][j] * c for a, c in zip(v, bstar[j])]
            bstar.append(v)
        return bstar, mu

    k = 1
    while k < r:
        bstar, mu = gso(basis)
        for j in range(k - 1, -1, -1):
            qf = round(mu[k][j])
            if qf:
                basis[k] = [a - qf * c for a, c in zip(basis[k], basis[j])]
                bstar, mu = gso(basis)
        if ip(bstar[k], bstar[k]) >= (0.99 - mu[k][k - 1] ** 2) * ip(bstar[k - 1], bstar[k - 1]):
            k += 1
        else:
            basis[k], basis[k - 1] = basis[k - 1], basis[k]
            k = max(k - 1, 1)
    out = []
    for vec in basis:
        Pt = None
        for c, P in zip(vec, points):
            if c:
                Pt = E.add(Pt, E.mul(c, P))
        out.append(Pt)
    return out
