"""The Hasse–Weil L-function L(E, s) near s = 1: coefficients, root number,
derivatives at s = 1, analytic rank, real period and the BSD quotient.

Let N be the conductor, x_n = 2πn/√N and w the root number, so that
Λ(s) = N^{s/2} (2π)^{-s} Γ(s) L(E, s) satisfies Λ(s) = w Λ(2 - s)
(modularity, Wiles et al.).  Expanding Λ(1 + u) as in Buhler–Gross–Zagier /
Cremona (Algorithms for modular elliptic curves, §2.13),

    Λ(1 + u) = (√N/2π) Σ_r u^r (1 + (-1)^r w) Σ_n (a_n/n) G_r(x_n) / r!,
    G_r(x) = ∫_x^∞ e^{-t} (log(t/x))^r dt,

so if L(E, s) vanishes to order exactly r at s = 1 then

    L^{(r)}(E, 1) = (1 + (-1)^r w) Σ_n (a_n/n) G_r(x_n).

G_0(x) = e^{-x}, G_1(x) = E_1(x); in general G_r is computed from the Taylor
coefficients of Γ(1 + u) and the series of ∫_0^x e^{-t} (log t)^k dt in
60-digit decimal arithmetic (the series has terms of size e^x; sixty digits
keep the result accurate to ~1e-20 for x ≤ 70, beyond which G_r is negligible).

The root number is computed from the Fricke involution: for the newform
f(z) = Σ a_n e^{2πinz} of level N and F(t) = Σ a_n e^{-2πnt/√N} = f(it/√N),
f | W_N = -w f gives F(1/t) = w t² F(t) for every t > 0; evaluating both sides
at t = 1.1, 1.3, 1.7 (and checking |ratio| = 1 to 1e-6) determines w.

Coefficients: a_p by Legendre-symbol sums (good p), a_p ∈ {0, ±1} from the
reduction type (bad p), a_{p^k} by the Hecke recursion, a_n multiplicative.

The real period Ω = ∫_{E(R)} |ω| is computed with the AGM (Cohen, A Course in
Computational Algebraic Number Theory, Algorithm 7.4.7).

The analytic rank is the smallest r with L^{(r)}(E, 1) ≠ 0 *numerically*:
a value below `zero_tolerance` is treated as zero.  This is the usual
heuristic (a rigorous proof that a numerically-zero value is exactly zero is
not available in general); the values are returned so callers can judge.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from math import pi, sqrt, exp, ceil, factorial, comb

from .curve import EllipticCurve
from .arith import primes_upto
from .tate import kodaira_symbols

# constants to 50 digits
_GAMMA = Decimal("0.57721566490153286060651209008240243104215933593992")
_PI = Decimal("3.14159265358979323846264338327950288419716939937510")
_ZETA_ODD = {
    3: Decimal("1.20205690315959428539973816151144999076498629234049"),
    5: Decimal("1.03692775514336992633136548645703416805708091950191"),
    7: Decimal("1.00834927738192282683979754984979675959986356056524"),
    9: Decimal("1.00200839282608221441785276923241206048560585139489"),
}
_EVEN_ZETA_OVER_PI = {  # ζ(2k) / π^{2k}
    2: Fraction(1, 6), 4: Fraction(1, 90), 6: Fraction(1, 945), 8: Fraction(1, 9450), 10: Fraction(1, 93555),
}


def _zeta(k: int) -> Decimal:
    if k % 2 == 0:
        q = _EVEN_ZETA_OVER_PI[k]
        return _PI ** k * Decimal(q.numerator) / Decimal(q.denominator)
    return _ZETA_ODD[k]


def _gamma_taylor(order: int):
    """Taylor coefficients c_0..c_order of Γ(1 + u) = exp(-γu + Σ_{k≥2} (-1)^k ζ(k) u^k / k)."""
    A = [Decimal(0), -_GAMMA] + [((-1) ** k) * _zeta(k) / k for k in range(2, order + 1)]
    B = [Decimal(1)]
    for n in range(1, order + 1):
        s = Decimal(0)
        for k in range(1, n + 1):
            s += k * A[k] * B[n - k]
        B.append(s / n)
    return B


class LSeries:
    def __init__(self, E: EllipticCurve, verbose: bool = False):
        self.E = E
        self.Emin, _ = E.minimal_model()
        self.kodaira = kodaira_symbols(self.Emin)
        self.N = 1
        for p, ld in self.kodaira.items():
            self.N *= p ** ld.f
        self.verbose = verbose
        self._an = [0, 1]
        self._w = None
        self.tamagawa = 1
        for ld in self.kodaira.values():
            self.tamagawa *= ld.cp

    # -- coefficients -------------------------------------------------------
    def ap(self, p: int) -> int:
        Em = self.Emin
        if int(Em.disc) % p:
            return Em.ap(p)
        if int(Em.c4) % p:
            return 1 if self.kodaira[p].split else -1
        return 0

    def anlist(self, nmax: int) -> list[int]:
        """[a_0 = 0, a_1, ..., a_nmax]."""
        if len(self._an) > nmax:
            return self._an[: nmax + 1]
        an = [0] * (nmax + 1)
        an[1] = 1
        for p in primes_upto(nmax):
            ap = self.ap(p)
            good = int(self.Emin.disc) % p != 0
            pk = p
            apk_prev, apk = 1, ap  # a_{p^0}, a_{p^1}
            powers = []
            while pk <= nmax:
                powers.append((pk, apk))
                pk *= p
                apk_prev, apk = apk, (ap * apk - (p * apk_prev if good else 0))
            # a_{m p^k} = a_m a_{p^k} for p ∤ m; processing primes in increasing
            # order, a_m is already final for every m whose prime factors are < p
            for pk, apk in powers:
                for m in range(1, nmax // pk + 1):
                    if m % p:
                        an[m * pk] = an[m] * apk
        self._an = an
        return an

    # -- root number ----------------------------------------------------------
    def _F(self, t: float, an) -> float:
        c = 2 * pi * t / sqrt(self.N)
        return sum(an[n] * exp(-c * n) for n in range(1, len(an)))

    def root_number(self) -> int:
        if self._w is not None:
            return self._w
        nmax = self.nterms(extra=1.3)
        an = self.anlist(nmax)
        ratios = []
        for t in (1.1, 1.3, 1.7):
            Ft, F1t = self._F(t, an), self._F(1 / t, an)
            if abs(Ft) < 1e-12:
                continue
            ratios.append(F1t / (t * t * Ft))
        if not ratios:
            raise ArithmeticError("root number: all test values of F vanish")
        w = 1 if ratios[0] > 0 else -1
        for r in ratios:
            if abs(r - w) > 1e-6:
                raise ArithmeticError("root number: functional equation not satisfied (%r)" % (ratios,))
        self._w = w
        return w

    # -- special values -----------------------------------------------------
    def nterms(self, extra: float = 1.0, tail: float = 48.0) -> int:
        """Number of terms so that x_n = 2πn/√N exceeds `tail` (e^{-tail} ~ 1e-21)."""
        return max(20, int(ceil(tail * sqrt(self.N) / (2 * pi) * extra)))

    def derivative_at_1(self, r: int, nmax: int | None = None) -> float:
        """L^{(r)}(E, 1) assuming L^{(k)}(E, 1) = 0 for k < r (and r ≡ parity)."""
        w = self.root_number()
        if (1 + (-1) ** r * w) == 0:
            return 0.0
        nmax = nmax or self.nterms()
        an = self.anlist(nmax)
        c = 2 * pi / sqrt(self.N)
        G = _GSeries(r)
        s = Decimal(0)
        for n in range(1, nmax + 1):
            if an[n] == 0:
                continue
            x = c * n
            if x > 70:
                break
            s += Decimal(an[n]) / Decimal(n) * G(x)
        return float(2 * s)

    def analytic_rank(self, zero_tolerance: float = 1e-8, max_rank: int = 8):
        """(rank, value of L^{(rank)}(E, 1)).  Values below zero_tolerance are
        treated as exact zeros (heuristic, see module docstring)."""
        w = self.root_number()
        r = 0 if w == 1 else 1
        while r <= max_rank:
            v = self.derivative_at_1(r)
            if abs(v) > zero_tolerance:
                return r, v
            r += 2
        raise ArithmeticError("analytic rank exceeds %d or L-values too small" % max_rank)

    # -- real period --------------------------------------------------------
    def real_period(self) -> float:
        return real_period(self.Emin)

    def bsd_sha_analytic(self, regulator: float, torsion_order: int, rank: int) -> float:
        """L^{(r)}(E,1)/r! · |E(Q)_tors|² / (Ω · Reg · ∏ c_p): the BSD prediction for #Sha."""
        Lr = self.derivative_at_1(rank)
        return Lr / factorial(rank) * torsion_order ** 2 / (self.real_period() * regulator * self.tamagawa)


class _GSeries:
    """G_r(x) = ∫_x^∞ e^{-t} log(t/x)^r dt, evaluated in decimal arithmetic."""

    def __init__(self, r: int, digits: int = 60):
        self.r = r
        self.digits = digits
        with localcontext() as ctx:
            ctx.prec = digits
            coeffs = _gamma_taylor(r)
            # Γ^{(k)}(1) = k! c_k = ∫_0^∞ e^{-t} (log t)^k dt
            self.gamma_der = [coeffs[k] * factorial(k) for k in range(r + 1)]

    def __call__(self, x: float) -> Decimal:
        r = self.r
        if x > 70:
            return Decimal(0)
        with localcontext() as ctx:
            ctx.prec = self.digits
            X = Decimal(repr(x))
            L = X.ln()
            if r == 0:
                return (-X).exp()
            # I_k(x) = ∫_x^∞ e^{-t} (log t)^k dt = Γ^{(k)}(1) - ∫_0^x e^{-t} (log t)^k dt,
            # ∫_0^x t^m (log t)^k dt = x^{m+1} Σ_{j=0}^k (-1)^j k!/(k-j)! (log x)^{k-j} / (m+1)^{j+1}
            Lpow = [Decimal(1)]
            for _ in range(r):
                Lpow.append(Lpow[-1] * L)
            eps = Decimal(10) ** (-(self.digits - 5))
            I = []
            for k in range(r + 1):
                tot = Decimal(0)
                term_x = X  # x^{m+1}
                mfact = Decimal(1)
                m = 0
                while True:
                    inner = Decimal(0)
                    mp1 = Decimal(m + 1)
                    for j in range(k + 1):
                        inner += ((-1) ** j) * Decimal(factorial(k) // factorial(k - j)) * Lpow[k - j] / mp1 ** (j + 1)
                    tot += ((-1) ** m) * term_x * inner / mfact
                    m += 1
                    term_x *= X
                    mfact *= m
                    if m > 10 and abs(term_x / mfact) * (1 + abs(L)) ** k < eps:
                        break
                I.append(self.gamma_der[k] - tot)
            G = Decimal(0)
            negLpow = Decimal(1)   # (-log x)^(r-k), built by multiplication (0**0 is 1 here)
            for k in range(r, -1, -1):
                G += Decimal(comb(r, k)) * negLpow * I[k]
                negLpow *= -L
            return G


# ---------------------------------------------------------------------------
def _agm(a, b, eps):
    """Arithmetic-geometric mean (Decimal or float)."""
    for _ in range(200):
        if abs(a - b) <= eps * max(abs(a), abs(b)):
            break
        a, b = (a + b) / 2, (a * b).sqrt()
    return (a + b) / 2


def _two_torsion_roots(E: EllipticCurve):
    """Complex roots of 4x^3 + b2 x^2 + 2 b4 x + b6 (Durand–Kerner + Newton polish), double precision."""
    import cmath
    b2, b4, b6 = float(E.b2), float(E.b4), float(E.b6)
    coeffs = [1.0, b2 / 4, b4 / 2, b6 / 4]
    R = 1 + max(abs(v) for v in coeffs[1:])
    roots = [R * cmath.exp(2j * cmath.pi * (k + 0.25) / 3) for k in range(3)]

    def ev(z):
        out = 0j
        for cc in coeffs:
            out = out * z + cc
        return out
    for _ in range(500):
        new = []
        for i, rt in enumerate(roots):
            den = 1
            for j, s in enumerate(roots):
                if i != j:
                    den *= (rt - s)
            new.append(rt - ev(rt) / den if den else rt)
        if max(abs(u - v) for u, v in zip(new, roots)) < 1e-15 * R:
            roots = new
            break
        roots = new
    for i, rt in enumerate(roots):
        for _ in range(5):
            d = 3 * rt * rt + 2 * coeffs[1] * rt + coeffs[2]
            if d != 0:
                rt = rt - ev(rt) / d
        roots[i] = rt
    return roots


def real_period(E: EllipticCurve, digits: int = 40) -> float:
    """Ω = ∫_{E(R)} |dx / (2y + a1 x + a3)|: twice the least real period when
    Δ > 0 (two real components), the least real period when Δ < 0.

    Computed in `digits`-digit decimal arithmetic: the real roots are refined by
    Newton's method from double-precision approximations and, when Δ < 0, the
    complex pair β ± iγ is obtained by exact deflation (β from the trace, γ² from
    the product), which avoids the catastrophic cancellation in
    √(2|e1 - e2| + 2(e1 - β)) when the pair is almost real (observed: a relative
    error of 1e-4 in double precision on 99d3).
    """
    with localcontext() as ctx:
        ctx.prec = digits
        D = lambda q: Decimal(q.numerator) / Decimal(q.denominator)
        # monic cubic x^3 + c2 x^2 + c1 x + c0 = (4x^3 + b2 x^2 + 2 b4 x + b6) / 4
        c2, c1, c0 = D(Fraction(E.b2) / 4), D(Fraction(E.b4) / 2), D(Fraction(E.b6) / 4)

        def newton(x):
            for _ in range(200):
                f = ((x + c2) * x + c1) * x + c0
                df = (3 * x + 2 * c2) * x + c1
                if df == 0:
                    break
                x1 = x - f / df
                if abs(x1 - x) <= Decimal(10) ** (-(digits - 3)) * (1 + abs(x1)):
                    return x1
                x = x1
            return x
        roots = _two_torsion_roots(E)
        eps = Decimal(10) ** (-(digits - 4))
        two_pi = 2 * _PI
        if E.disc > 0:
            es = sorted((newton(Decimal(repr(z.real))) for z in roots), reverse=True)
            e1, e2, e3 = es
            w1 = _PI / _agm((e1 - e3).sqrt(), (e1 - e2).sqrt(), eps)
            return float(2 * w1)
        k = min(range(3), key=lambda i: abs(roots[i].imag))
        e1 = newton(Decimal(repr(roots[k].real)))
        beta = -(e1 + c2) / 2                 # e2 + e3 = -c2 - e1
        gamma2 = (c1 + e1 * (c2 + e1)) - beta * beta   # e2 e3 = c1 - e1 (e2 + e3)  (Vieta)
        if gamma2 < 0:
            gamma2 = Decimal(0)
        d = e1 - beta
        a = (d * d + gamma2).sqrt()           # |e1 - e2|
        # second AGM argument: √(2a + 2(e1 - β)); when e1 - β < 0 use 2a + 2d = 2γ²/(a - d)
        if d < 0:
            second = (2 * gamma2 / (a - d)).sqrt()
        else:
            second = (2 * a + 2 * d).sqrt()
        return float(two_pi / _agm(2 * a.sqrt(), second, eps))
