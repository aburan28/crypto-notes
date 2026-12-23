"""Néron–Tate canonical heights on E(Q), after Silverman, "Computing heights on
elliptic curves", Math. Comp. 51 (1988) 339–358.

ĥ(P) = Σ_v λ_v(P) with Silverman's model-independent local heights, then
doubled so that ĥ(P) = h(x(P)) + O(1) (the normalization of PARI, Sage and
the LMFDB; ĥ(nP) = n² ĥ(P)).

Non-archimedean places (Theorem 5.2, E minimal at p, N = v_p(Δ),
ψ2 = 2y + a1 x + a3, ψ3 = 3x⁴ + b2 x³ + 3 b4 x² + 3 b6 x + b8):
  * P nonsingular mod p: λ_p = ½ max(0, -v(x)) log p - (N/12) log p;
  * P singular, multiplicative reduction: λ_p = -(N/2) B2(α) log p with
    α = v(ψ2(P))/N and B2(T) = T² - T + 1/6 (symmetric under α -> 1-α);
  * P singular, additive reduction: λ_p = -(1/3) v(ψ2) log p - (N/12) log p if
    v(ψ3) ≥ 3 v(ψ2), else -(1/8) v(ψ3) log p - (N/12) log p.
Archimedean place (Tate's series, §4): on a translate of the model on which
every real point has x ≥ 1 (so no term vanishes),
  λ_∞ = ½ log|x| + ⅛ Σ_{n≥0} 4^{-n} log|z(2^n P)| + (1/12) log|Δ|,
  (the (1/12) log|Δ|_v terms over all places cancel by the product formula),
  z(t) = 1 - b4 t² - 2 b6 t³ - b8 t⁴, t = 1/x, t(2P) = w(t)/z(t),
  w(t) = 4t + b2 t² + 2 b4 t³ + b6 t⁴.
The series converges geometrically and is summed in 60-digit decimal
arithmetic (double precision loses ~1e-7 to cancellation on models with large
coefficients); prec_bits sets the number of terms.
"""
from __future__ import annotations

from fractions import Fraction
from math import log, floor

from .curve import EllipticCurve
from .arith import factor, valuation


def naive_height(P) -> float:
    if P is None:
        return 0.0
    x = Fraction(P[0])
    return log(max(abs(x.numerator), x.denominator))


def _vfrac(q: Fraction, p: int) -> int:
    if q == 0:
        return 10 ** 9
    return valuation(q.numerator, p) - valuation(q.denominator, p)


def _local_height_nonarch(E: EllipticCurve, P, p: int, N: int) -> float:
    """Silverman's λ_p(P) (his normalization) for a model minimal at p, in units of log p."""
    x, y = P
    vx = _vfrac(x, p)
    if N == 0 or vx < 0:
        # points with p | denominator reduce to O (nonsingular)
        return 0.5 * max(0, -vx) - N / 12.0
    a1, a2, a3, a4, a6 = E.ainvs
    psi2 = 2 * y + a1 * x + a3
    # singular point of the reduction?  P is singular mod p iff p | psi2(P) and p | f_x(P)
    fx = 3 * x * x + 2 * a2 * x + a4 - a1 * y
    if _vfrac(psi2, p) <= 0 or _vfrac(fx, p) <= 0:
        return -N / 12.0
    if int(E.c4) % p:  # multiplicative
        alpha = min(_vfrac(psi2, p) / N, 0.5)
        B2 = alpha * alpha - alpha + 1.0 / 6
        # = -(N/12) - i(N-i)/(2N) with i = N*alpha the component index
        return N / 2.0 * B2 - N / 6.0
    # additive
    psi3 = 3 * x ** 4 + E.b2 * x ** 3 + 3 * E.b4 * x * x + 3 * E.b6 * x + E.b8
    v2, v3 = _vfrac(psi2, p), _vfrac(psi3, p)
    if v3 >= 3 * v2:
        return -v2 / 3.0 - N / 12.0
    return -v3 / 8.0 - N / 12.0


def _real_roots_lower_bound(E: EllipticCurve) -> float:
    """A float r with r <= x(P) for every real point P of E (real roots of the cubic)."""
    b2, b4, b6 = float(E.b2), float(E.b4), float(E.b6)
    # roots of 4x^3 + b2 x^2 + 2 b4 x + b6 (real ones)
    import cmath
    a, b, c, d = 4.0, b2, 2 * b4, b6
    # Durand-Kerner
    coeffs = [1.0, b / a, c / a, d / a]
    R = 1 + max(abs(v) for v in coeffs[1:])
    roots = [R * cmath.exp(2j * cmath.pi * (k + 0.25) / 3) for k in range(3)]

    def ev(z):
        r = 0j
        for cc in coeffs:
            r = r * z + cc
        return r
    for _ in range(300):
        new = []
        for i, r in enumerate(roots):
            den = 1
            for j, s in enumerate(roots):
                if i != j:
                    den *= (r - s)
            new.append(r - ev(r) / den if den else r)
        if max(abs(u - v) for u, v in zip(new, roots)) < 1e-14 * R:
            roots = new
            break
        roots = new
    reals = [z.real for z in roots if abs(z.imag) < 1e-6 * (1 + abs(z))]
    return min(reals) if reals else min(z.real for z in roots)


def _local_height_arch(E: EllipticCurve, P, nterms: int, digits: int = 60) -> float:
    """Silverman's λ_∞(P) (his normalization), computed on a translate with x >= 1.

    The series is summed with `decimal` at `digits` significant digits: on
    models with large coefficients z(t) = 1 - b4 t² - 2 b6 t³ - b8 t⁴ suffers
    catastrophic cancellation in double precision (errors of 1e-7 were observed
    on curves of conductor ~6000), while sixty digits leave ~1e-30 headroom.
    """
    from decimal import Decimal, localcontext
    emin = _real_roots_lower_bound(E)
    r = floor(emin) - 1
    Et = E.transform(1, r, 0, 0)
    xq = Fraction(P[0]) - r
    assert xq >= Fraction(1, 2), (xq, emin)
    with localcontext() as ctx:
        ctx.prec = digits
        D = lambda q: Decimal(q.numerator) / Decimal(q.denominator)
        b2, b4, b6, b8 = (D(Fraction(v)) for v in (Et.b2, Et.b4, Et.b6, Et.b8))
        x = D(xq)
        t = 1 / x
        total = Decimal(0)
        four_n = Decimal(1)
        for n in range(nterms):
            t2 = t * t
            t3 = t2 * t
            t4 = t3 * t
            z = 1 - b4 * t2 - 2 * b6 * t3 - b8 * t4
            w = 4 * t + b2 * t2 + 2 * b4 * t3 + b6 * t4
            total += abs(z).ln() / four_n
            four_n *= 4
            t = w / z
        lam = x.ln() / 2 + total / 8
        lam += abs(D(Fraction(E.disc))).ln() / 12
    return float(lam)


def canonical_height(E: EllipticCurve, P, prec_bits: int = 64) -> float:
    if P is None:
        return 0.0
    Emin, urst = E.minimal_model()
    Pm = EllipticCurve.map_point(P, urst)
    if E.order(P, 16) is not None:
        return 0.0
    nterms = max(20, prec_bits // 2 + 8)
    total = _local_height_arch(Emin, Pm, nterms)
    disc = int(Emin.disc)
    x = Fraction(Pm[0])
    primes = set(factor(disc)) | set(factor(x.denominator)) if x.denominator > 1 else set(factor(disc))
    for p in sorted(primes):
        N = valuation(disc, p) if disc % p == 0 else 0
        total += _local_height_nonarch(Emin, Pm, p, N) * log(p)
    return 2 * total


def height_pairing(E, P, Q, prec_bits=64) -> float:
    return (canonical_height(E, E.add(P, Q), prec_bits) - canonical_height(E, P, prec_bits)
            - canonical_height(E, Q, prec_bits)) / 2


def height_matrix(E, points, prec_bits=64):
    n = len(points)
    h = [canonical_height(E, P, prec_bits) for P in points]
    M = [[0.0] * n for _ in range(n)]
    for i in range(n):
        M[i][i] = h[i]
        for j in range(i + 1, n):
            hij = (canonical_height(E, E.add(points[i], points[j]), prec_bits) - h[i] - h[j]) / 2
            M[i][j] = M[j][i] = hij
    return M


def regulator(E, points, prec_bits=64) -> float:
    M = height_matrix(E, points, prec_bits)
    return _det(M)


def _det(M):
    n = len(M)
    if n == 0:
        return 1.0
    A = [row[:] for row in M]
    det = 1.0
    for i in range(n):
        piv = max(range(i, n), key=lambda k: abs(A[k][i]))
        if abs(A[piv][i]) < 1e-300:
            return 0.0
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            det = -det
        det *= A[i][i]
        for k in range(i + 1, n):
            f = A[k][i] / A[i][i]
            for j in range(i, n):
                A[k][j] -= f * A[i][j]
    return det


def height_difference_bound(E: EllipticCurve) -> tuple[float, float]:
    """(lo, hi) with lo <= ĥ(P) - h(x(P)) <= hi for all P in E(Q) on this
    (integral) model: Silverman 1990, Theorem 1.1, doubled for our
    normalization: -(1/4)h(j) - (1/6)h(Δ) - 1.946 <= ĥ - h(x) <= (1/6)h(j) + (1/6)h(Δ) + 2.14,
    h(j) = log max(|num j|, |den j|), h(Δ) = log|Δ|.  Widened by 1e-9."""
    if not E.is_integral():
        raise ValueError("height_difference_bound needs an integral model")
    j = E.j
    hj = log(max(abs(j.numerator), j.denominator)) if j != 0 else 0.0
    hd = log(abs(int(E.disc)))
    lo = -(hj / 4 + hd / 6 + 2 * 0.973) - 1e-9
    hi = hj / 6 + hd / 6 + 2 * 1.07 + 1e-9
    return lo, hi
