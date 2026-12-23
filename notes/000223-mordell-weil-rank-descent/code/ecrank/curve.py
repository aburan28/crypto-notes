"""Elliptic curves over Q in long Weierstrass form, with exact point arithmetic,
changes of coordinates, integral and global minimal models (Laska-Kraus-Connell)
and reduction modulo primes.

Points are ``None`` (the point at infinity) or pairs ``(x, y)`` of Fractions.

Coordinate changes follow Silverman's convention: the tuple ``(u, r, s, t)``
means  x = u^2 x' + r,  y = u^3 y' + u^2 s x' + t,  taking the curve ``E`` to the
curve ``E'`` = ``E.transform(u, r, s, t)``.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd
from functools import reduce

from .arith import factor, valuation, val_frac, rational_roots, legendre, sqrt_mod_prime

Point = tuple[Fraction, Fraction] | None


class EllipticCurve:
    def __init__(self, ainvs):
        ainvs = [Fraction(a) for a in ainvs]
        if len(ainvs) == 2:
            ainvs = [Fraction(0), Fraction(0), Fraction(0)] + ainvs
        if len(ainvs) != 5:
            raise ValueError("need [a1,a2,a3,a4,a6] or [a4,a6]")
        self.a1, self.a2, self.a3, self.a4, self.a6 = ainvs
        a1, a2, a3, a4, a6 = ainvs
        self.b2 = a1 * a1 + 4 * a2
        self.b4 = 2 * a4 + a1 * a3
        self.b6 = a3 * a3 + 4 * a6
        self.b8 = a1 * a1 * a6 + 4 * a2 * a6 - a1 * a3 * a4 + a2 * a3 * a3 - a4 * a4
        self.c4 = self.b2 * self.b2 - 24 * self.b4
        self.c6 = -self.b2 ** 3 + 36 * self.b2 * self.b4 - 216 * self.b6
        self.disc = -self.b2 * self.b2 * self.b8 - 8 * self.b4 ** 3 - 27 * self.b6 * self.b6 + 9 * self.b2 * self.b4 * self.b6
        if self.disc == 0:
            raise ValueError("singular curve")
        self.j = self.c4 ** 3 / self.disc

    # -- basics -------------------------------------------------------------
    @property
    def ainvs(self):
        return [self.a1, self.a2, self.a3, self.a4, self.a6]

    def __repr__(self):
        return "EllipticCurve(%s)" % [str(a) if a.denominator != 1 else int(a) for a in self.ainvs]

    def __eq__(self, other):
        return isinstance(other, EllipticCurve) and self.ainvs == other.ainvs

    def __hash__(self):
        return hash(tuple(self.ainvs))

    def is_integral(self) -> bool:
        return all(a.denominator == 1 for a in self.ainvs)

    def is_on(self, P: Point) -> bool:
        if P is None:
            return True
        x, y = P
        return y * y + self.a1 * x * y + self.a3 * y == x ** 3 + self.a2 * x * x + self.a4 * x + self.a6

    def lift_x(self, x) -> Point:
        """A rational point with the given x-coordinate, or None if none exists."""
        from .arith import sqrt_exact
        x = Fraction(x)
        # (2y + a1 x + a3)^2 = 4x^3 + b2 x^2 + 2 b4 x + b6
        q = 4 * x ** 3 + self.b2 * x * x + 2 * self.b4 * x + self.b6
        if q < 0:
            return None
        n, d = sqrt_exact(q.numerator), sqrt_exact(q.denominator)
        if n is None or d is None:
            return None
        return (x, (Fraction(n, d) - self.a1 * x - self.a3) / 2)

    # -- group law ----------------------------------------------------------
    def neg(self, P: Point) -> Point:
        if P is None:
            return None
        x, y = P
        return (x, -y - self.a1 * x - self.a3)

    def add(self, P: Point, Q: Point) -> Point:
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        a1, a2, a3, a4, a6 = self.ainvs
        if x1 == x2:
            if y1 + y2 + a1 * x2 + a3 == 0:
                return None
            lam = (3 * x1 * x1 + 2 * a2 * x1 + a4 - a1 * y1) / (2 * y1 + a1 * x1 + a3)
        else:
            lam = (y2 - y1) / (x2 - x1)
        nu = y1 - lam * x1
        x3 = lam * lam + a1 * lam - a2 - x1 - x2
        y3 = -(lam + a1) * x3 - nu - a3
        return (x3, y3)

    def sub(self, P, Q):
        return self.add(P, self.neg(Q))

    def mul(self, n: int, P: Point) -> Point:
        if n < 0:
            n, P = -n, self.neg(P)
        R = None
        while n:
            if n & 1:
                R = self.add(R, P)
            P = self.add(P, P)
            n >>= 1
        return R

    def double(self, P):
        return self.add(P, P)

    def order(self, P: Point, bound: int = 12) -> int | None:
        """Order of P if it is torsion (<= bound, 12 by Mazur), else None."""
        Q = P
        for n in range(1, bound + 1):
            if Q is None:
                return n
            Q = self.add(Q, P)
        return None

    # -- coordinate changes --------------------------------------------------
    def transform(self, u, r, s, t) -> "EllipticCurve":
        u, r, s, t = Fraction(u), Fraction(r), Fraction(s), Fraction(t)
        a1, a2, a3, a4, a6 = self.ainvs
        A1 = (a1 + 2 * s) / u
        A2 = (a2 - s * a1 + 3 * r - s * s) / u ** 2
        A3 = (a3 + r * a1 + 2 * t) / u ** 3
        A4 = (a4 - s * a3 + 2 * r * a2 - (t + r * s) * a1 + 3 * r * r - 2 * s * t) / u ** 4
        A6 = (a6 + r * a4 + r * r * a2 + r ** 3 - t * a3 - t * t - r * t * a1) / u ** 6
        return EllipticCurve([A1, A2, A3, A4, A6])

    @staticmethod
    def map_point(P: Point, urst) -> Point:
        """Image of P on E under E -> E' = E.transform(u,r,s,t)."""
        if P is None:
            return None
        u, r, s, t = (Fraction(v) for v in urst)
        x, y = P
        X = (x - r) / u ** 2
        Y = (y - s * u * u * X - t) / u ** 3
        return (X, Y)

    @staticmethod
    def unmap_point(P: Point, urst) -> Point:
        """Image of P' on E' under the inverse of E -> E'."""
        if P is None:
            return None
        u, r, s, t = (Fraction(v) for v in urst)
        X, Y = P
        return (u * u * X + r, u ** 3 * Y + u * u * s * X + t)

    @staticmethod
    def compose(urst1, urst2):
        """Transformation E -> E'' given E -> E' (urst1) then E' -> E'' (urst2)."""
        u1, r1, s1, t1 = (Fraction(v) for v in urst1)
        u2, r2, s2, t2 = (Fraction(v) for v in urst2)
        # x = u1^2 x' + r1 and x' = u2^2 x'' + r2
        u = u1 * u2
        r = u1 * u1 * r2 + r1
        s = u1 * s2 + s1
        t = u1 ** 3 * t2 + u1 * u1 * s1 * r2 + t1
        return (u, r, s, t)

    def integral_model(self):
        """An integral model E' with the transformation (u, r, s, t) = (1/n,0,0,0)."""
        den = 1
        for a, k in zip(self.ainvs, (1, 2, 3, 4, 6)):
            for p, e in factor(a.denominator).items() if a.denominator > 1 else []:
                need = -(-e // k)  # ceil(e/k)
                den_p = valuation(den, p) if den % p == 0 else 0
                if need > den_p:
                    den *= p ** (need - den_p)
        urst = (Fraction(1, den), 0, 0, 0)
        return self.transform(*urst), urst

    def short_model(self):
        """Isomorphic curve y^2 = x^3 + A x + B with integral A, B and the urst."""
        # first complete the square and cube: standard (u,r,s,t) with u = 1/6
        # y^2 = x^3 - 27 c4 x - 54 c6  via  x = 36 X + 3 b2 ... use the formulas
        E = self
        # step 1: kill a1, a3:  s = -a1/2, t = -a3/2  (u=1,r=0)
        urst1 = (1, 0, -E.a1 / 2, -E.a3 / 2)
        E1 = E.transform(*urst1)
        # step 2: kill a2: r = -a2/3
        urst2 = (1, -E1.a2 / 3, 0, 0)
        E2 = E1.transform(*urst2)
        urst = EllipticCurve.compose(urst1, urst2)
        E3, urst3 = E2.integral_model()
        return E3, EllipticCurve.compose(urst, urst3)

    # -- minimal model (Laska-Kraus-Connell) --------------------------------
    def minimal_model(self):
        """Global minimal model and the transformation (u,r,s,t) from self to it."""
        E, urst0 = self.integral_model()
        c4, c6 = int(E.c4), int(E.c6)
        disc = int(E.disc)
        u = 1
        for p, e in factor(disc).items():
            if e < 12:
                continue
            vc4 = valuation(c4, p) if c4 else 10 ** 9
            vc6 = valuation(c6, p) if c6 else 10 ** 9
            k = min(vc4 // 4, vc6 // 6, e // 12)
            while k > 0:
                c4p, c6p = c4 // p ** (4 * k), c6 // p ** (6 * k)
                if _kraus(c4p, c6p, p):
                    break
                k -= 1
            u *= p ** k
        c4m, c6m = c4 // u ** 4, c6 // u ** 6
        Emin = _curve_from_c4c6(c4m, c6m)
        # determine r, s, t with E.transform(u, r, s, t) == Emin
        r = (u * u * Emin.b2 - E.b2) / 12
        s = (u * Emin.a1 - E.a1) / 2
        t = (u ** 3 * Emin.a3 - E.a3 - r * E.a1) / 2
        urst1 = (Fraction(u), r, s, t)
        assert E.transform(*urst1) == Emin, "minimal model transformation failed"
        return Emin, EllipticCurve.compose(urst0, urst1)

    def is_minimal(self) -> bool:
        Emin, _ = self.minimal_model()
        return self.is_integral() and abs(Emin.disc) == abs(self.disc)

    # -- reduction ----------------------------------------------------------
    def bad_primes(self) -> list[int]:
        Emin, _ = self.minimal_model()
        return sorted(factor(int(Emin.disc)))

    def two_torsion_x(self) -> list[Fraction]:
        """x-coordinates of the rational points of order 2."""
        return rational_roots([self.b6, 2 * self.b4, self.b2, 4])

    def two_torsion_points(self):
        pts = []
        for x in self.two_torsion_x():
            pts.append((x, -(self.a1 * x + self.a3) / 2))
        return pts

    def ap(self, p: int) -> int:
        """Trace of Frobenius a_p = p + 1 - #E(F_p) for a prime p of good
        reduction of this (assumed p-integral) model; for bad p returns the
        usual 0 / +-1 according to the reduction type of this model."""
        a1, a2, a3, a4, a6 = (int(a.numerator * pow(a.denominator, -1, p)) % p if a.denominator % p else None for a in self.ainvs)
        if a1 is None:
            raise ValueError("model not p-integral")
        if p == 2:
            cnt = 1
            for x in range(2):
                for y in range(2):
                    if (y * y + a1 * x * y + a3 * y - (x ** 3 + a2 * x * x + a4 * x + a6)) % 2 == 0:
                        cnt += 1
            return 3 - cnt
        # complete the square: (2y + a1 x + a3)^2 = 4x^3 + b2 x^2 + 2 b4 x + b6
        b2, b4, b6 = int(self.b2.numerator * pow(self.b2.denominator, -1, p)) % p, int(self.b4.numerator * pow(self.b4.denominator, -1, p)) % p, int(self.b6.numerator * pow(self.b6.denominator, -1, p)) % p
        if p == 3:
            cnt = 1
            for x in range(3):
                q = (4 * x ** 3 + b2 * x * x + 2 * b4 * x + b6) % 3
                cnt += 1 + legendre(q, 3) if q else 1
            return 4 - cnt
        # Legendre symbol sum with a table of quadratic residues
        chi = bytearray(p)
        for v in range(1, p):
            chi[v * v % p] = 1
        s = 0
        for x in range(p):
            q = (4 * x ** 3 + b2 * x * x + 2 * b4 * x + b6) % p
            if q:
                s += 1 if chi[q] else -1
        return -s

    def reduction_type(self, p: int) -> str:
        """'good', 'split', 'nonsplit' or 'additive' for the minimal model at p."""
        Emin, _ = self.minimal_model()
        if val_frac(Emin.disc, p) == 0 if Emin.disc % p else True:
            pass
        if int(Emin.disc) % p != 0:
            return "good"
        if int(Emin.c4) % p != 0:
            # multiplicative: split iff the tangent slopes at the node are in F_p.
            # The node of y^2 + a1xy + a3y = ... reduces; use the b-invariants:
            # singular point x0 with slopes satisfying T^2 + a1 T - (3x0 + a2) ... easier:
            # split iff -c6 is a square mod p (p odd); for p=2 test directly.
            if p == 2:
                return "split" if _split_at_2(Emin) else "nonsplit"
            if p == 3:
                return "split" if legendre(int(-Emin.c6) % 3, 3) == 1 else "nonsplit"
            return "split" if legendre(int(-Emin.c6) % p, p) == 1 else "nonsplit"
        return "additive"

    def points_mod_p(self, p: int):
        """All points of E(F_p) for this p-integral model as (x, y) pairs plus None."""
        a = [int(a.numerator * pow(a.denominator, -1, p)) % p for a in self.ainvs]
        a1, a2, a3, a4, a6 = a
        pts = [None]
        for x in range(p):
            rhs = (x ** 3 + a2 * x * x + a4 * x + a6) % p
            for y in range(p):
                if (y * y + a1 * x * y + a3 * y - rhs) % p == 0:
                    pts.append((x, y))
        return pts


def _split_at_2(E: "EllipticCurve") -> bool:
    """Split multiplicative reduction test at p = 2 for a minimal model."""
    # Find the singular point mod 2 and test whether the tangent cone splits over F_2.
    a1, a2, a3, a4, a6 = [int(a) % 2 for a in E.ainvs]
    for x0 in range(2):
        for y0 in range(2):
            f = (y0 * y0 + a1 * x0 * y0 + a3 * y0 - x0 ** 3 - a2 * x0 * x0 - a4 * x0 - a6) % 2
            fx = (a1 * y0 - 3 * x0 * x0 - 2 * a2 * x0 - a4) % 2
            fy = (2 * y0 + a1 * x0 + a3) % 2
            if f == 0 and fx == 0 and fy == 0:
                # tangent cone: quadratic form from second derivatives in (X,Y)=(x-x0,y-y0)
                # F = Y^2 + a1 X Y - a2 X^2 - 3 x0 X^2 ... mod 2: Y^2 + a1 XY + (a2 + x0) X^2
                A = (a2 + 3 * x0) % 2
                # Y^2 + a1 XY + A X^2 splits over F_2 iff it has a root (X,Y)!=(0,0) in F_2^2
                # other than the degenerate case; check reducibility
                for X in range(2):
                    for Y in range(2):
                        if (X, Y) != (0, 0) and (Y * Y + a1 * X * Y + A * X * X) % 2 == 0:
                            return True
                return False
    raise ValueError("no singular point mod 2")


def _kraus(c4: int, c6: int, p: int) -> bool:
    """Kraus' conditions for (c4, c6) to be the invariants of an integral model."""
    if (c4 ** 3 - c6 ** 2) % 1728:
        return False
    if p == 3:
        return c6 == 0 or valuation(c6, 3) != 2
    if p == 2:
        if c6 % 4 == 3:
            return True
        if c4 % 16 == 0 and c6 % 32 in (0, 8):
            return True
        return False
    return True


def _curve_from_c4c6(c4: int, c6: int) -> "EllipticCurve":
    """Integral model with the given (Kraus-admissible) invariants, Connell's recipe."""
    if (c4 ** 3 - c6 ** 2) % 1728:
        raise ValueError("not an elliptic curve")
    # choose b2 = -c6 mod 12 in a residue class making a1, a2 integral
    for b2 in range(-5, 7):
        if (b2 + c6) % 12:
            continue
        b4, rem = divmod(b2 * b2 - c4, 24)
        if rem:
            continue
        b6, rem = divmod(-b2 ** 3 + 36 * b2 * b4 - c6, 216)
        if rem:
            continue
        a1 = b2 % 2
        a3 = b6 % 2
        if (b2 - a1) % 4:
            continue
        a2 = (b2 - a1) // 4
        if (b4 - a1 * a3) % 2 or (b6 - a3 * a3) % 4:
            continue
        a4 = (b4 - a1 * a3) // 2
        a6 = (b6 - a3 * a3) // 4
        E = EllipticCurve([a1, a2, a3, a4, a6])
        if int(E.c4) == c4 and int(E.c6) == c6:
            return E
    raise ValueError("Kraus conditions fail for c4=%d c6=%d" % (c4, c6))
