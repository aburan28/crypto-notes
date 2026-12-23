"""The étale algebra K = Q[θ]/(f) for a monic cubic f with rational
coefficients (a cubic field, Q x quadratic field, or Q x Q x Q), with exact
arithmetic and an exact test for squares.

Elements are triples (c0, c1, c2) of Fractions meaning c0 + c1 θ + c2 θ^2.

Squares.  Write f = ∏ f_i with f_i irreducible over Q; then K = ∏ Q[θ]/(f_i)
and α is a square iff each component is.  Degree 1: a rational square.
Degree 2 (field Q(√D)): α = β^2 iff N(α) = n^2 for some rational n and
Tr(α) + 2n is a nonzero rational square (then β = (α + n)/√(Tr α + 2n)), or α is
rational and α or α/D is a rational square.  Degree 3 (cubic field L): let
c(y) = y^3 + c2 y^2 + c1 y + c0 be the characteristic polynomial of α.  If
α = β^2 then c(x^2) = -h(x)h(-x) where h is the characteristic polynomial of β;
conversely a monic cubic h ∈ Q[x] with -h(x)h(-x) = c(x^2) has a root β with
β^2 = α_i for some conjugate, and Q(β) ⊆ L forces β ∈ L (a cubic field has no
quadratic subfield).  Writing h = x^3 + h2 x^2 + h1 x + h0 the identity means
h0^2 = -c0 = N(α), h1 = (h2^2 + c2)/2 and (h2^2 + c2)^2 - 8 h0 h2 - 4 c1 = 0,
a quartic in h2 whose rational roots we find exactly.
"""
from __future__ import annotations

from fractions import Fraction

from .arith import is_square, sqrt_exact, rational_roots, legendre, squarefree_part
from . import poly as P

Elt = tuple[Fraction, Fraction, Fraction]


def _sq_frac(q: Fraction) -> bool:
    return q >= 0 and is_square(q.numerator) and is_square(q.denominator)


def _sqrt_frac(q: Fraction):
    if q < 0:
        return None
    n, d = sqrt_exact(q.numerator), sqrt_exact(q.denominator)
    if n is None or d is None:
        return None
    return Fraction(n, d)


class CubicAlgebra:
    def __init__(self, f):
        f = [Fraction(c) for c in f]
        assert len(f) == 4 and f[3] == 1, "monic cubic required"
        self.f = f
        self.factors = self._factor()

    def _factor(self):
        """Irreducible factors of f over Q (as monic polynomials)."""
        f = self.f
        roots = rational_roots(f)
        if not roots:
            return [f]
        out = []
        rest = f
        for r in roots:
            q, rem = P.div_q(rest, [-r, 1])
            assert not rem
            out.append([Fraction(-r), Fraction(1)])
            rest = q
        if len(rest) == 3:
            out.append(rest)
        return out

    # -- arithmetic ---------------------------------------------------------
    def elt(self, c0, c1=0, c2=0) -> Elt:
        return (Fraction(c0), Fraction(c1), Fraction(c2))

    def reduce(self, poly) -> Elt:
        _, r = P.div_q(poly, self.f)
        r = list(r) + [Fraction(0)] * (3 - len(r))
        return (Fraction(r[0]), Fraction(r[1]), Fraction(r[2]))

    def mul(self, u: Elt, v: Elt) -> Elt:
        return self.reduce(P.mul(list(u), list(v)))

    def add(self, u, v):
        return tuple(a + b for a, b in zip(u, v))

    def neg(self, u):
        return tuple(-a for a in u)

    def scal(self, k, u):
        return tuple(Fraction(k) * a for a in u)

    def is_zero(self, u):
        return all(a == 0 for a in u)

    def charpoly(self, u: Elt):
        """Characteristic polynomial of multiplication by u (monic cubic, list)."""
        # matrix of multiplication by u in basis 1, θ, θ²
        cols = [self.mul(u, self.elt(*[1 if i == k else 0 for i in range(3)])) for k in range(3)]
        M = [[cols[k][i] for k in range(3)] for i in range(3)]  # M[i][k]
        # characteristic polynomial via Faddeev-LeVerrier for 3x3
        tr = M[0][0] + M[1][1] + M[2][2]
        # sum of principal 2x2 minors
        m2 = (M[0][0] * M[1][1] - M[0][1] * M[1][0]) + (M[0][0] * M[2][2] - M[0][2] * M[2][0]) + (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        det = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
               - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
               + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
        return [-det, m2, -tr, Fraction(1)]

    def norm(self, u: Elt) -> Fraction:
        return -self.charpoly(u)[0]

    def component(self, u: Elt, g):
        """u reduced modulo the factor g (list of coefficients)."""
        _, r = P.div_q(list(u), g)
        return list(r) + [Fraction(0)] * (len(g) - 1 - len(r))

    def is_unit_everywhere(self, u) -> bool:
        return all(any(c != 0 for c in self.component(u, g)) for g in self.factors)

    # -- squares ------------------------------------------------------------
    def is_square(self, u: Elt) -> bool:
        for g in self.factors:
            comp = self.component(u, g)
            if len(g) == 2:
                if not _sq_frac(comp[0]):
                    return False
            elif len(g) == 3:
                if not _is_square_quadratic(comp, g):
                    return False
            else:
                if not _is_square_cubic(self, u):
                    return False
        return True

    # -- quadratic residue "hash" ------------------------------------------
    def residue_signature(self, u: Elt, primes) -> tuple:
        """For each prime q in `primes`, for each root r of f mod q, the Legendre
        symbol of u(r) mod q (skipping q with u(r) ≡ 0, bad q, or repeated roots).
        Equal classes in K*/K*^2 give equal signatures (for q coprime to the
        denominators); distinct classes differ with overwhelming probability."""
        sig = []
        fint = [c for c in self.f]
        for q in primes:
            if q == 2:
                continue
            if any(c.denominator % q == 0 for c in fint) or any(c.denominator % q == 0 for c in u):
                sig.append(None)
                continue
            fq = [int(c.numerator * pow(c.denominator, -1, q)) % q for c in fint]
            roots = P.roots_mod_p(fq, q)
            if len(set(roots)) != len(roots):
                sig.append(None)
                continue
            dq = P.deriv(fq)
            vals = []
            for r in sorted(roots):
                if P.evaluate(dq, r) % q == 0:
                    vals.append(None)
                    continue
                ur = sum(int(c.numerator * pow(c.denominator, -1, q)) * pow(r, i, q) for i, c in enumerate(u)) % q
                vals.append(legendre(ur, q) if ur else None)
            sig.append(tuple(vals))
        return tuple(sig)


def _is_square_quadratic(comp, g) -> bool:
    """Is c0 + c1 θ a square in Q[θ]/(θ^2 + b θ + c) (irreducible)?"""
    c0, c1 = Fraction(comp[0]), Fraction(comp[1])
    c, b = Fraction(g[0]), Fraction(g[1])
    D = b * b - 4 * c
    if c1 == 0:
        return _sq_frac(c0) or _sq_frac(c0 / D) if c0 != 0 else True
    # α = c0 + c1 θ ; Tr α = 2 c0 - b c1 ; N α = c0^2 - b c0 c1 + c c1^2
    tr = 2 * c0 - b * c1
    nm = c0 * c0 - b * c0 * c1 + c * c1 * c1
    n = _sqrt_frac(nm)
    if n is None:
        return False
    for sgn in (n, -n):
        m2 = tr + 2 * sgn
        if m2 != 0 and _sq_frac(m2):
            return True
    return False


def _is_square_cubic(K: CubicAlgebra, u: Elt) -> bool:
    """Is u a square in the cubic field K = Q[θ]/(f), f irreducible?"""
    if K.is_zero(u):
        return True
    if u[1] == 0 and u[2] == 0:
        return _sq_frac(u[0])
    c0, c1, c2, _ = K.charpoly(u)
    n = _sqrt_frac(-c0)
    if n is None:
        return False
    for h0 in (n, -n):
        # (h2^2 + c2)^2 - 8 h0 h2 - 4 c1 = 0
        quartic = [c2 * c2 - 4 * c1, -8 * h0, 2 * c2, Fraction(0), Fraction(1)]
        if rational_roots(quartic):
            return True
    return False
