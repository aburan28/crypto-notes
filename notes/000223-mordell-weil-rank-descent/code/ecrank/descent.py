"""Two-descent on an elliptic curve E/Q by enumeration of binary quartics
(Birch and Swinnerton-Dyer 1963; Cremona, "Classical invariants and 2-descent
on elliptic curves", J. Symb. Comp. 31 (2001)).

Outline.  Let E have minimal model with invariants c4, c6 and put
(I, J) = (c4, 2c6), divided by (16, 64) when possible.  E is isomorphic to
E_{I,J}: Y^2 = X^3 - 27 I X - 27 J.  Every element of the 2-Selmer group
Sel^2(E/Q) is represented by an everywhere-locally-soluble (ELS) integral
quartic y^2 = g(x, z) with invariants (I, J) or (16 I, 64 J), and every
GL2(Z)-class of quartics contains one satisfying Cremona's bounds on
a, b and H = 8ac - 3b^2 (in terms of the real roots φ of X^3 - 3 I X + J);
given (a, b, c) the syzygy forces R and hence d, e.  Hence a finite search
finds a representative quartic of every Selmer element.

Identification.  With K = Q[θ]/(θ^3 - 27 I θ - 27 J) and the Kummer map
E(Q)/2E(Q) -> K*/K*^2, P -> X(P) - θ, the Selmer element of a quartic g is
the class of ξ(g) = -(4 a θ + 3 H) (more generally -(4 g(x,z) θ + 3 G4(x,z))
for any (x, z) where this is a unit of K; the covariant 4gθ + 3G4 is -ξ times
the square of a quadratic form over K).  Equality of Selmer elements is
decided exactly by testing whether ξ(g1) ξ(g2) is a square in K, so the
number of Selmer elements found is independent of any equivalence-testing of
quartics.  A rational point on y^2 = g(x,z) maps to a rational point on E whose
Kummer image is ξ(g); Selmer elements of E(Q)[2] are the images of the
2-torsion points.

Result.  dim_F2 Sel^2 = s, dim E(Q)[2] = t, so rank E(Q) <= s - t, and the
points found whose Selmer classes are F2-independent modulo the torsion
classes give a lower bound.  Equality proves the rank; a gap is explained by
nontrivial elements of Sha(E/Q)[2] or by rational points beyond the search
bound (second descent would decide; it is not implemented here).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import sqrt, floor, ceil, log2, isqrt, gcd
import cmath

from .curve import EllipticCurve
from .cubic import CubicAlgebra
from .arith import factor, primes_upto, is_square, sqrt_exact
from . import quartic as Q
from .locsol import locally_soluble, r_soluble

_SIG_PRIMES = [p for p in primes_upto(400) if p > 3]


@dataclass
class SelmerElement:
    xi: tuple
    quartic: tuple | None          # a representative quartic (None for torsion / trivial)
    pair: int                       # 0 for (I,J), 1 for (16I, 64J)
    point: object = None            # point on E (None if unknown)
    source: str = ""                # 'trivial', 'torsion', 'quartic'
    quartic_point: tuple | None = None
    searched_to: int = 0
    sig: tuple = ()


@dataclass
class DescentResult:
    E: EllipticCurve
    Emin: EllipticCurve
    I: int
    J: int
    pairs: int
    selmer_rank: int
    two_torsion_rank: int
    rank_lower: int
    rank_upper: int
    points: list                    # independent points of infinite order on E
    elements: list                  # all Selmer elements
    n_quartics: int
    n_els_quartics: int
    notes: list = field(default_factory=list)

    def summary(self):
        lines = [
            "2-descent on %s" % self.E,
            "  minimal model %s, (I, J) = (%d, %d), %d pair(s)" % (self.Emin, self.I, self.J, self.pairs),
            "  dim Sel^2(E/Q) = %d, dim E(Q)[2] = %d" % (self.selmer_rank, self.two_torsion_rank),
            "  %d quartics examined, %d everywhere locally soluble classes" % (self.n_quartics, self.n_els_quartics),
            "  %d <= rank E(Q) <= %d" % (self.rank_lower, self.rank_upper),
        ]
        for P in self.points:
            lines.append("  point %s" % (P,))
        lines += ["  " + n for n in self.notes]
        return "\n".join(lines)


# ---------------------------------------------------------------------------

def _cubic_roots(I: float, J: float):
    """Roots of X^3 - 3 I X + J as complex numbers (Cardano + Newton polish)."""
    # depressed: X^3 + pX + q with p = -3I, q = J
    p, q = -3.0 * I, float(J)
    if p == 0 and q == 0:
        return [0j, 0j, 0j]
    disc = -(4 * p ** 3 + 27 * q * q)  # = 108 (4I^3 - J^2)... sign only matters
    D = (q / 2) ** 2 + (p / 3) ** 3
    if D >= 0:
        s = cmath.sqrt(D)
        u = -q / 2 + s
        v = -q / 2 - s
        cu = _cbrt(u)
        cv = _cbrt(v) if abs(u) < 1e-300 else (-p / 3) / cu if cu != 0 else _cbrt(v)
        w = complex(-0.5, sqrt(3) / 2)
        roots = [cu + cv, w * cu + w.conjugate() * cv, w.conjugate() * cu + w * cv]
    else:
        # three real roots: trigonometric form
        r = 2 * sqrt(-p / 3)
        phi = cmath.acos(3 * q / (p * r) ) if p != 0 else 0
        phi = phi.real
        roots = [complex(r * cmath.cos((phi + 2 * cmath.pi * k) / 3).real) for k in range(3)]
    out = []
    for x in roots:
        for _ in range(60):
            fx = x ** 3 + p * x + q
            dfx = 3 * x * x + p
            if dfx == 0:
                break
            x2 = x - fx / dfx
            if abs(x2 - x) <= 1e-16 * (1 + abs(x)):
                x = x2
                break
            x = x2
        out.append(x)
    return out


def _cbrt(z: complex) -> complex:
    if z == 0:
        return 0j
    if abs(z.imag) < 1e-300:
        r = z.real
        return complex(abs(r) ** (1 / 3) * (1 if r >= 0 else -1))
    return z ** (1 / 3)


def _phi_data(I: int, J: int):
    roots = _cubic_roots(float(I), float(J))
    disc = 4 * I ** 3 - J * J
    reals = sorted([r.real for r in roots], reverse=True)
    if disc > 0:
        return {"disc": disc, "phis": reals}
    # one real root
    real_idx = min(range(3), key=lambda k: abs(roots[k].imag))
    phi = roots[real_idx].real
    cplx = [roots[k] for k in range(3) if k != real_idx]
    return {"disc": disc, "phi": phi, "cplx": cplx}


class QuarticEnumerator:
    """Enumerate integral quartics with invariants (I, J) in Cremona's reduced region."""

    def __init__(self, I: int, J: int, eps: float = 1e-7):
        self.I, self.J = I, J
        self.eps = eps
        self.data = _phi_data(I, J)
        self.sieve_primes = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
        self._tables = {}
        for q in self.sieve_primes:
            sq = bytearray(q)
            for v in range(q):
                sq[v * v % q] = 1
            tab = bytearray(q * q)
            for am in range(q):
                for hm in range(q):
                    val = -(hm ** 3 - 48 * am * am * I * hm + 64 * am ** 3 * J) * 27
                    tab[am * q + hm] = sq[val % q]
            self._tables[q] = tab

    # -- ranges -------------------------------------------------------------
    def a_ranges(self):
        """List of (type, amin, amax) integer ranges (a = 0 is skipped by the caller).
        Types follow Cremona: 1 = Δ > 0 and no real roots (a > 0 only, since the
        quartic is then positive definite), 2 = Δ > 0 and four real roots (both
        signs of a), 3 = Δ < 0 (two real roots, both signs of a)."""
        I = float(self.I)
        d = self.data
        eps = self.eps
        out = []
        if d["disc"] > 0:
            p1, p2, p3 = d["phis"]
            # type 1: no real roots, a > 0
            out.append((1, 1, floor((p1 - p3) / 9 + eps)))
            # type 2: four real roots; a may be negative
            out.append((2, ceil((p3 - p2) / 9 - eps), floor((p1 - p2) / 9 + eps)))
        else:
            phi = d["phi"]
            c1, c2 = d["cplx"]
            const2 = max(phi * phi - 4 * I, 0.0)
            const5 = phi * phi - I
            const6 = sqrt(const2)
            amax0 = (abs(c1 - c2) + 2 * abs(c1 - phi)) / 18
            root27 = sqrt(27)
            if phi > 0:
                amax2 = (phi + const6) / 6
                amax3 = 2 * const5 / (9 * phi)
                amax = min(amax0, max(amax2, amax3))
                amin = max(-const6 / root27, -amax0)
            elif phi < 0:
                amax = min(const6 / root27, amax0)
                amin2 = (phi - const6) / 6
                amin3 = 2 * const5 / (9 * phi)
                amin = max(-amax0, min(amin2, amin3))
            else:
                amax, amin = amax0, -amax0
            out.append((3, ceil(amin - eps), floor(amax + eps)))
        return out

    def h_range(self, typ: int, a: int):
        """Bounds (hmin, hmax) for H = 8ac - 3b^2 given the type and a.  For a < 0
        the bounds come out reversed (hmin >= hmax), exactly as in Cremona's mwrank:
        the c-range is then [ceil((hmin + 3b^2)/8a), floor((hmax + 3b^2)/8a)] for
        either sign of a."""
        I = float(self.I)
        d = self.data
        xa4 = 4.0 * a
        if typ == 1:
            p1, p2, p3 = d["phis"]
            hmax0 = 4 * (p3 * p3 - I) / 3
            hmin = xa4 * p2
            hmax = min(xa4 * p3 + hmax0, xa4 * p1)
            return hmin, hmax
        if typ == 2:
            p1, p2, p3 = d["phis"]
            hmin0 = 4 * (p2 * p2 - I) / 3
            if a > 0:
                return xa4 * p2 + hmin0, xa4 * p3
            return xa4 * p1, xa4 * p2 + hmin0
        phi = d["phi"]
        const2 = max(phi * phi - 4 * I, 0.0)
        const5 = phi * phi - I
        hmin0 = 4 * const5 / 3
        hmax = xa4 * phi
        const3 = const2 * (4 * const5 - 27 * a * a)
        const3 = 2 * sqrt(const3) / 3 if const3 > 0 else 0.0
        hmax2 = -hmax / 2 + const3
        hmin = hmax - hmin0
        hmin2 = -hmax / 2 - const3
        hmin = max(hmin, hmin2)
        hmax = min(hmax, hmax2)
        if a < 0:
            hmin, hmax = hmax, hmin
        return hmin, hmax

    def cost(self) -> int:
        """Estimated work: the total number of H values to sift (sum of the H-range widths over a)."""
        total = 0
        for typ, amin, amax in self.a_ranges():
            for a in range(amin, amax + 1):
                if a == 0:
                    continue
                hmin, hmax = self.h_range(typ, a)
                if a < 0:
                    hmin, hmax = hmax, hmin
                w = floor(hmax) - ceil(hmin) + 1
                if w > 0:
                    total += w
        return total

    # -- enumeration ----------------------------------------------------------
    def __iter__(self):
        """Yield (type, (a, b, c, d, e)) over all integral quartics with invariants
        (I, J) in Cremona's reduced region.

        The syzygy H³ - 48 a² I H + 64 a³ J = -27 R² depends on (a, H) only, so for
        each a the admissible H in [hmin, hmax] are found by sieving a byte array
        over the whole H-range modulo small primes (C-speed slice assignments),
        testing the survivors exactly, and only then solving 3 b² ≡ -H (mod 8a)
        for b, which gives c = (H + 3b²)/8a, d = (R - b³ + 4abc)/8a², and
        e = (I - c² + 3bd)/12a."""
        I, J = self.I, self.J
        eps = self.eps
        for typ, amin, amax in self.a_ranges():
            for a in range(amin, amax + 1):
                if a == 0:
                    continue
                hmin, hmax = self.h_range(typ, a)
                if a < 0:
                    hmin, hmax = hmax, hmin
                scale = 1 + abs(hmin) + abs(hmax)
                Hlo, Hhi = ceil(hmin - eps * scale), floor(hmax + eps * scale)
                W = Hhi - Hlo + 1
                if W <= 0:
                    continue
                aa = abs(a)
                m8 = 8 * aa
                bres = None   # residues of 3 b^2 modulo 8|a| for b in (-2|a|, 2|a|], built on first use
                # sieve the H-range: tile a pattern for the primes 5, 7, 11, 13 (period 5005),
                # then strike the remaining primes with slice assignments (all at C speed)
                M = 5005
                pat = bytearray(b"\x01") * M
                for q in (5, 7, 11, 13):
                    tab = self._tables[q]
                    aq = (a % q) * q
                    for hm in range(q):
                        if not tab[aq + hm]:
                            start = (hm - Hlo) % q
                            pat[start::q] = bytes(len(range(start, M, q)))
                arr = bytearray((bytes(pat) * (W // M + 1))[:W])
                for q in self.sieve_primes:
                    if q <= 13:
                        continue
                    tab = self._tables[q]
                    aq = (a % q) * q
                    for hm in range(q):
                        if not tab[aq + hm]:
                            start = (hm - Hlo) % q
                            if start < W:
                                arr[start::q] = bytes(len(range(start, W, q)))
                a2, a3 = a * a, a ** 3
                idx = arr.find(1)
                while idx != -1:
                    H = Hlo + idx
                    idx = arr.find(1, idx + 1)
                    val = -(H ** 3 - 48 * a2 * I * H + 64 * a3 * J)
                    if val < 0 or val % 27:
                        continue
                    R = sqrt_exact(val // 27)
                    if R is None:
                        continue
                    if bres is None:
                        bres = {}
                        for b in range(-2 * aa + 1, 2 * aa + 1):
                            bres.setdefault(3 * b * b % m8, []).append(b)
                    bs = bres.get((-H) % m8)
                    if not bs:
                        continue
                    for b in bs:
                        c = (H + 3 * b * b) // (8 * a)
                        for Rs in ((R, -R) if R else (0,)):
                            num = Rs - b ** 3 + 4 * a * b * c
                            if num % (8 * a2):
                                continue
                            d = num // (8 * a2)
                            num2 = I - c * c + 3 * b * d
                            if num2 % (12 * a):
                                continue
                            e = num2 // (12 * a)
                            g = (a, b, c, d, e)
                            if Q.invariants(g) != (I, J):
                                continue
                            yield typ, g


# ---------------------------------------------------------------------------

class TwoDescent:
    def __init__(self, E: EllipticCurve, search_bound: int = 100, verbose: bool = False,
                 second_pair: bool | None = None):
        self.E = E
        self.verbose = verbose
        self.search_bound = search_bound
        self.Emin, self.urst_E_min = E.minimal_model()
        c4, c6 = int(self.Emin.c4), int(self.Emin.c6)
        I, J = c4, 2 * c6
        self.k = 0
        if I % 16 == 0 and J % 64 == 0:
            I //= 16
            J //= 64
            self.k = 1
        self.I, self.J = I, J
        if second_pair is None:
            # When is the pair (16 I, 64 J) unnecessary?  Cremona 2001, Lemma 5.1:
            # (a) I ≡ J ≡ 0 (mod 4) and 2I + J ≡ 0 or 4 (mod 16);
            # (b) I ≡ 1, J ≡ 2 (mod 4) and I + J ≡ -1 or -5 (mod 16).
            # (Birch and Swinnerton-Dyer's original criterion 4 | I, 8 | J, 16 | 2I + J is a subcase of (a).)
            second_pair = True
            if I % 4 == 0 and J % 4 == 0 and (2 * I + J) % 16 in (0, 4):
                second_pair = False
            if I % 4 == 1 and J % 4 == 2 and (I + J) % 16 in (15, 11):
                second_pair = False
        self.pairs = 2 if second_pair else 1
        # E_27: Y^2 = X^3 - 27 c4 X - 54 c6, isomorphic to Emin
        Em = self.Emin
        r = -Em.b2 / 12
        s = -Em.a1 / 2
        t = -(Em.a3 + r * Em.a1) / 2
        self.urst_min_27 = (Fraction(1, 6), r, s, t)
        E27 = Em.transform(*self.urst_min_27)
        assert E27 == EllipticCurve([0, 0, 0, -27 * c4, -54 * c6]), E27
        self.urst_27_IJ = (Fraction(2 ** self.k), 0, 0, 0)
        self.EIJ = E27.transform(*self.urst_27_IJ)
        assert self.EIJ == EllipticCurve([0, 0, 0, -27 * I, -27 * J])
        self.K = CubicAlgebra([Fraction(-27 * J), Fraction(-27 * I), Fraction(0), Fraction(1)])
        self.theta = self.K.elt(0, 1, 0)
        self.two_torsion_x = [Fraction(r_) for r_ in _rational_roots_monic_cubic(-27 * I, -27 * J)]
        self.two_torsion_rank = {0: 0, 1: 1, 3: 2}[len(self.two_torsion_x)]
        self.bad_primes = sorted(set([2, 3]) | set(factor(int(self.Emin.disc))))
        self.elements: list[SelmerElement] = []
        self._sigs: dict = {}
        self.n_quartics = 0
        self.n_els = 0

    def cost(self) -> int:
        """Estimated enumeration work for this curve (see QuarticEnumerator.cost)."""
        c = QuarticEnumerator(self.I, self.J).cost()
        if self.pairs == 2:
            c += QuarticEnumerator(16 * self.I, 64 * self.J).cost()
        return c

    # -- maps -----------------------------------------------------------------
    def point_IJ_to_E(self, P):
        P27 = EllipticCurve.unmap_point(P, self.urst_27_IJ)
        Pmin = EllipticCurve.unmap_point(P27, self.urst_min_27)
        return EllipticCurve.unmap_point(Pmin, self.urst_E_min)

    def point_E_to_IJ(self, P):
        Pmin = EllipticCurve.map_point(P, self.urst_E_min)
        P27 = EllipticCurve.map_point(Pmin, self.urst_min_27)
        return EllipticCurve.map_point(P27, self.urst_27_IJ)

    def kummer(self, P):
        """Kummer image in K*/K*^2 of a point P on E (not O)."""
        X, Y = self.point_E_to_IJ(P)
        K = self.K
        if X not in self.two_torsion_x:
            return K.elt(X, -1, 0)
        # 2-torsion: component at θ = X is f'(X) = 3X^2 - 27 I
        fp = 3 * X * X - 27 * self.I
        # f = (θ - X) g(θ); u = (X - θ) + c g(θ) with c = fp / g(X)
        from . import poly as P_
        g, rem = P_.div_q(K.f, [-X, Fraction(1)])
        assert not rem
        gX = P_.evaluate(g, X)
        c = fp / gX
        u = K.add(K.elt(X, -1, 0), K.reduce(P_.scale(g, c)))
        return u

    def xi_of_quartic(self, g, pair: int):
        """Selmer element -(4 g(x,z) λθ + 3 G4(x,z)) with λ = 4^pair, at a point where it is a unit."""
        K = self.K
        lam = 4 ** pair
        G4 = Q.covariant_G4(g)
        for (x, z) in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (-2, 1), (3, 1), (1, 3), (3, 2)):
            gv = Q.evaluate(g, x, z)
            hv = Q.evaluate(G4, x, z)
            xi = K.elt(-3 * hv, -4 * gv * lam, 0)
            if K.is_unit_everywhere(xi):
                return xi
        raise ValueError("could not find a unit evaluation of the Selmer element")

    # -- classes --------------------------------------------------------------
    def _find(self, xi):
        """Existing element in the same class, or None.  Residue signatures are
        used as a filter (entries None are wildcards), equality is decided exactly."""
        sig = self.K.residue_signature(xi, _SIG_PRIMES)
        for el in self.elements:
            if _compatible(sig, el.sig) and self.K.is_square(self.K.mul(xi, el.xi)):
                return el
        return None

    def _add(self, el: SelmerElement):
        el.sig = self.K.residue_signature(el.xi, _SIG_PRIMES)
        self.elements.append(el)

    # -- main -----------------------------------------------------------------
    def run(self) -> DescentResult:
        K = self.K
        notes = []
        # trivial element and the images of the torsion subgroup
        self._add(SelmerElement(K.elt(1), None, 0, None, "trivial"))
        from .torsion import torsion_structure
        self.torsion_invariants, tors_gens = torsion_structure(self.E)
        tors_classes = []
        for T in tors_gens:
            xi = self.kummer(T)
            if self._find(xi) is None:
                self._add(SelmerElement(xi, None, 0, T, "torsion"))
            tors_classes.append(xi)
        # closure of the torsion image (it is an F2-space of dimension dim E[2])
        for i in range(len(tors_classes)):
            for j in range(i + 1, len(tors_classes)):
                xi = K.mul(tors_classes[i], tors_classes[j])
                if self._find(xi) is None:
                    self._add(SelmerElement(xi, None, 0, self.E.add(tors_gens[i], tors_gens[j]), "torsion"))
        assert sum(1 for el in self.elements if el.source == "torsion") == 2 ** self.two_torsion_rank - 1
        # quartic enumeration
        pairs = [(0, self.I, self.J)]
        if self.pairs == 2:
            pairs.append((1, 16 * self.I, 64 * self.J))
        for pair, I, J in pairs:
            for typ, g in QuarticEnumerator(I, J):
                self.n_quartics += 1
                if not r_soluble(g):
                    continue
                xi = self.xi_of_quartic(g, pair)
                el = self._find(xi)
                if el is not None:
                    if el.point is None and el.source == "quartic" and el.searched_to < self.search_bound:
                        self._search(el, g, pair, min(self.search_bound, 30))
                    continue
                ok, badp = locally_soluble(g, self.bad_primes)
                if not ok:
                    continue
                self.n_els += 1
                el = SelmerElement(xi, g, pair, None, "quartic")
                self._add(el)
                self._search(el, g, pair, self.search_bound)
                if self.verbose:
                    print("new Selmer element from quartic", g, "pair", pair, "point", el.point)
        n = len(self.elements)
        if n & (n - 1):
            notes.append("WARNING: %d Selmer elements found is not a power of 2; enumeration incomplete?" % n)
        s = n.bit_length() - 1
        # closure sanity check
        if n <= 64:
            for i in range(n):
                for j in range(i + 1, n):
                    prod = K.mul(self.elements[i].xi, self.elements[j].xi)
                    if self._find(prod) is None:
                        notes.append("WARNING: Selmer elements not closed under multiplication")
                        break
        self.selmer_rank = s
        self.notes = notes
        return self.result()

    def independent_points(self):
        """Points of infinite order whose Selmer classes are independent modulo the torsion image."""
        points, classes = [], [el.xi for el in self.elements if el.source == "torsion"]
        for el in self.elements:
            if el.source == "quartic" and el.point is not None:
                if not self._in_span(el.xi, classes):
                    classes.append(el.xi)
                    points.append(el.point)
        return points

    def missing(self):
        """Everywhere-locally-soluble classes for which no rational point is known."""
        return [el for el in self.elements if el.source == "quartic" and el.point is None]

    def extend_search(self, bound: int):
        """Search the pointless quartics further (|x|, z <= bound)."""
        for el in self.missing():
            if el.searched_to < bound:
                self._search(el, el.quartic, el.pair, bound)
        self.search_bound = max(self.search_bound, bound)
        return self.result()

    def result(self) -> DescentResult:
        points = self.independent_points()
        s, t = self.selmer_rank, self.two_torsion_rank
        rank_upper = s - t
        rank_lower = len(points)
        notes = [n for n in self.notes if "without a rational point" not in n]
        if rank_lower < rank_upper:
            notes.append("%d everywhere-locally-soluble quartic classes without a rational point found (search bound %d): "
                         "either Sha(E/Q)[2] is nontrivial or their points are large" % (len(self.missing()), self.search_bound))
        return DescentResult(self.E, self.Emin, self.I, self.J, self.pairs, s, t, rank_lower, rank_upper,
                             points, self.elements, self.n_quartics, self.n_els, notes)

    def _in_span(self, xi, classes) -> bool:
        """Exact test: is xi in the F2-span of `classes` in K*/K*^2 ?"""
        K = self.K
        n = len(classes)
        for mask in range(1 << n):
            prod = xi
            for i in range(n):
                if mask >> i & 1:
                    prod = K.mul(prod, classes[i])
            if K.is_square(prod):
                return True
        return False

    def _search(self, el: SelmerElement, g, pair: int, bound: int):
        pts = Q.search_points(g, bound, limit=4)
        el.searched_to = max(el.searched_to, bound)
        for (x, z, y) in pts:
            if y == 0:
                continue
            PIJ = Q.point_to_jacobian(g, x, z, y)
            if pair == 1:
                # point on E_{16I,64J}: scale back to E_{I,J}: X = 4 X', Y = 8 Y' means X' = X/4
                PIJ = (PIJ[0] / 4, PIJ[1] / 8)
            P = self.point_IJ_to_E(PIJ)
            assert self.E.is_on(P), (g, x, z, y, P)
            # consistency: Kummer image equals the class
            assert self.K.is_square(self.K.mul(self.kummer(P), el.xi)), "Selmer class mismatch for %s" % (g,)
            if self.E.order(P, 16) is not None:
                # a torsion point: its class lies in the torsion image (checked above); not a rank witness
                el.source = "torsion"
                el.point = P
                return
            el.point = P
            el.quartic = g
            el.quartic_point = (x, z, y)
            return


def _compatible(s1, s2) -> bool:
    for a, b in zip(s1, s2):
        if a is None or b is None:
            continue
        for u, v in zip(a, b):
            if u is not None and v is not None and u != v:
                return False
    return True


def _rational_roots_monic_cubic(p: int, q: int):
    """Rational (hence integer) roots of X^3 + p X + q."""
    from .arith import integer_roots
    return integer_roots([q, p, 0, 1])


def two_descent(E, search_bound=100, verbose=False) -> DescentResult:
    return TwoDescent(E, search_bound=search_bound, verbose=verbose).run()
