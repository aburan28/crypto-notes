"""Binary quartic forms g(x, z) = a x^4 + b x^3 z + c x^2 z^2 + d x z^3 + e z^4
with integer coefficients: invariants, covariants, numerical roots, the map
from a rational point of y^2 = g(x, z) to the Jacobian E_{I,J}: Y^2 = X^3 -
27 I X - 27 J, and a sieved search for rational points.

Formulas (Cremona, "Classical invariants and 2-descent on elliptic curves"):
  I = 12ae - 3bd + c^2,
  J = 72ace + 9bcd - 27ad^2 - 27eb^2 - 2c^3,
  seminvariants H = 8ac - 3b^2, R = b^3 + 8a^2 d - 4abc,
  syzygy  H^3 - 48 a^2 I H + 64 a^3 J = -27 R^2,
  covariant G4 = (g_xx g_zz - g_xz^2)/3  (quartic, G4(1,0) = H).
If a = q^2 is a square the point at infinity of the quartic maps to
  (X, Y) = (-3H/(4a), 27R/(8q^3)) on E_{I,J}.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, isqrt
import cmath

from .arith import is_square, sqrt_exact


def invariants(g):
    a, b, c, d, e = g
    I = 12 * a * e - 3 * b * d + c * c
    J = 72 * a * c * e + 9 * b * c * d - 27 * a * d * d - 27 * e * b * b - 2 * c ** 3
    return I, J


def seminvariants(g):
    a, b, c, d, e = g
    return 8 * a * c - 3 * b * b, b ** 3 + 8 * a * a * d - 4 * a * b * c


def discriminant(g):
    I, J = invariants(g)
    return (4 * I ** 3 - J * J) // 27 if (4 * I ** 3 - J * J) % 27 == 0 else Fraction(4 * I ** 3 - J * J, 27)


def covariant_G4(g):
    """Coefficients of G4(x,z) = (g_xx g_zz - g_xz^2)/3 (a quartic form)."""
    a, b, c, d, e = g
    # from Cremona: -(3b^2-8ac) x^4 - 4(bc-6ad) x^3 z - 2(2c^2-24ae-3bd) x^2 z^2 - 4(cd-6be) x z^3 - (3d^2-8ce) z^4
    return (8 * a * c - 3 * b * b, -4 * (b * c - 6 * a * d), -2 * (2 * c * c - 24 * a * e - 3 * b * d),
            -4 * (c * d - 6 * b * e), -(3 * d * d - 8 * c * e))


def evaluate(g, x, z):
    a, b, c, d, e = g
    return a * x ** 4 + b * x ** 3 * z + c * x * x * z * z + d * x * z ** 3 + e * z ** 4


def transform(g, M):
    """g(αx + βz, γx + δz) for M = ((α, β), (γ, δ))."""
    (al, be), (ga, de) = M
    a, b, c, d, e = g
    # expand via polynomial composition in two variables
    # represent forms as dict {(i,j): coeff} with i+j = 4
    X = {(1, 0): al, (0, 1): be}
    Z = {(1, 0): ga, (0, 1): de}

    def mul(f1, f2):
        out = {}
        for (i1, j1), c1 in f1.items():
            for (i2, j2), c2 in f2.items():
                out[(i1 + i2, j1 + j2)] = out.get((i1 + i2, j1 + j2), 0) + c1 * c2
        return out

    def add(f1, f2):
        out = dict(f1)
        for k, v in f2.items():
            out[k] = out.get(k, 0) + v
        return out

    def scal(f, s):
        return {k: s * v for k, v in f.items()}

    X2, Z2 = mul(X, X), mul(Z, Z)
    X3, Z3 = mul(X2, X), mul(Z2, Z)
    X4, Z4 = mul(X3, X), mul(Z3, Z)
    tot = scal(X4, a)
    tot = add(tot, scal(mul(X3, Z), b))
    tot = add(tot, scal(mul(X2, Z2), c))
    tot = add(tot, scal(mul(X, Z3), d))
    tot = add(tot, scal(Z4, e))
    return tuple(tot.get((4 - k, k), 0) for k in range(5))


def unimodular_with_first_column(x0, z0):
    """A matrix ((x0, β), (z0, δ)) of determinant 1 (gcd(x0, z0) = 1)."""
    g, s, t = _xgcd(x0, z0)
    assert g == 1
    # x0*s + z0*t = 1  ->  det [[x0, -t],[z0, s]] = x0 s + t z0 = 1
    return ((x0, -t), (z0, s))


def _xgcd(a, b):
    if b == 0:
        return (a, 1, 0) if a >= 0 else (-a, -1, 0)
    g, s, t = _xgcd(b, a % b)
    return g, t, s - (a // b) * t


def point_to_jacobian(g, x0, z0, y0):
    """Rational point (x0 : z0), y0^2 = g(x0, z0), g integral, gcd(x0,z0)=1 ->
    the point (X, Y) on E_{I,J}: Y^2 = X^3 - 27 I X - 27 J (Fractions)."""
    if y0 == 0:
        # a root of g: the image is a 2-torsion point; handled by the caller
        return None
    M = unimodular_with_first_column(x0, z0)
    g2 = transform(g, M)
    assert g2[0] == y0 * y0
    H, R = seminvariants(g2)
    X = Fraction(-3 * H, 4 * g2[0])
    Y = Fraction(27 * R, 8 * y0 ** 3)
    I, J = invariants(g)
    assert Y * Y == X ** 3 - 27 * I * X - 27 * J
    return (X, Y)


# -- numerical roots -------------------------------------------------------

def complex_roots(g):
    """Roots of g(x, 1) (a != 0) by Durand-Kerner with polishing."""
    a, b, c, d, e = (float(v) for v in g)
    coeffs = [1.0, b / a, c / a, d / a, e / a]
    n = 4
    radius = 1 + max(abs(v) for v in coeffs[1:])
    roots = [radius * cmath.exp(2j * cmath.pi * (k + 0.25) / n) for k in range(n)]

    def ev(x):
        r = 0j
        for cc in coeffs:
            r = r * x + cc
        return r

    for _ in range(500):
        new = []
        for i, r in enumerate(roots):
            denom = 1
            for j, s in enumerate(roots):
                if i != j:
                    denom *= (r - s)
            new.append(r - ev(r) / denom if denom != 0 else r + 1e-6)
        if max(abs(u - v) for u, v in zip(new, roots)) < 1e-15 * radius:
            roots = new
            break
        roots = new
    return roots


def real_root_count(g) -> int:
    """Number of real roots of g (a != 0), decided exactly via Sturm sequences."""
    from .poly import div_q, deriv as pderiv, evaluate as pev
    f = [Fraction(v) for v in g[::-1]]  # coefficients by degree: e, d, c, b, a
    return _sturm_real_roots(f)


def _sturm_real_roots(f):
    from .poly import div_q, deriv as pderiv, trim
    f = trim(f)
    seq = [f, pderiv(f)]
    while len(seq[-1]) > 1:
        _, r = div_q(seq[-2], seq[-1])
        if not r:
            break
        seq.append([-c for c in r])

    def sign_changes(at_inf):
        signs = []
        for s in seq:
            s = trim(s)
            if not s:
                continue
            lc = s[-1]
            sg = (1 if lc > 0 else -1) * ((-1) ** (len(s) - 1) if at_inf < 0 else 1)
            signs.append(sg)
        return sum(1 for u, v in zip(signs, signs[1:]) if u != v)

    return sign_changes(-1) - sign_changes(1)


def quartic_type(g) -> int:
    """1: four real roots, 2: no real roots, 3: two real roots (nonzero disc)."""
    n = real_root_count(g)
    return {4: 1, 0: 2, 2: 3}[n]


# -- rational points -------------------------------------------------------

def search_points(g, bound: int, primes=(3, 5, 7, 11, 13, 17, 19, 23), limit: int | None = 1):
    """Rational points on y^2 = g(x, z): coprime (x, z) with |x| <= bound, 0 <= z <= bound
    (z = 0 means the point at infinity), found with a quadratic-residue sieve.
    Returns a list of (x, z, y) with y >= 0."""
    a, b, c, d, e = (int(v) for v in g)
    found = []
    if is_square(a):
        found.append((1, 0, isqrt(a)))
        if limit and len(found) >= limit:
            return found
    # sieve tables: for each prime q, ok[q][(x mod q, z mod q)]
    tables = []
    for q in primes:
        sq = bytearray(q)
        for v in range(q):
            sq[v * v % q] = 1
        tab = bytearray(q * q)
        for xm in range(q):
            for zm in range(q):
                tab[xm * q + zm] = sq[evaluate((a, b, c, d, e), xm, zm) % q]
        tables.append((q, tab))
    for z in range(1, bound + 1):
        # precompute residues of z
        zr = [(q, tab, z % q) for q, tab, in tables]
        for x in range(-bound, bound + 1):
            if gcd(x, z) != 1:
                continue
            ok = True
            for q, tab, zm in zr:
                if not tab[(x % q) * q + zm]:
                    ok = False
                    break
            if not ok:
                continue
            v = evaluate((a, b, c, d, e), x, z)
            if v >= 0:
                y = sqrt_exact(v)
                if y is not None:
                    found.append((x, z, y))
                    if limit and len(found) >= limit:
                        return found
    return found
