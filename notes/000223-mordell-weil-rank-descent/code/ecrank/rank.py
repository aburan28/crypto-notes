"""Driver: compute (as far as rigorously possible) the rank of E(Q) and a set
of generators of E(Q) modulo torsion.

    local data, torsion ──► isogeny class (cheapest curve for the descent)
    ──► 2-descent there (Selmer group, upper bound, points) ──► wider search on
    the quartics without points ──► generators pulled back through the dual
    isogeny ──► saturation (height lower bound, index bound, Siksek sieve)
    ──► LLL-reduced generators, heights, regulator ──► analytic rank, period,
    parity and BSD cross-checks.

What is proved and what is not is stated explicitly in the result:

* rank_lower ≤ rank ≤ rank_upper is unconditional (points found / 2-Selmer).
* rank is *proved* when the two agree.  Otherwise the difference is accounted
  for by 2-Selmer classes that are either elements of Sha(E/Q)[2] or have
  rational points beyond the search bound; the analytic rank (and the parity
  conjecture) tell which is more likely, but a 2-descent alone cannot decide
  (a second descent would be needed, see README).
* the generators are proved to generate E(Q)/tors when the index bound from
  the height lower bound is finite and every prime up to it has been
  saturated (`saturation_proved`); otherwise they are saturated at all primes
  below `saturation_bound` and the index, if not 1, is divisible only by
  larger primes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction
from math import exp, factorial

from .curve import EllipticCurve
from .descent import TwoDescent
from .heights import canonical_height, height_matrix, regulator, height_difference_bound
from .saturate import Saturator, height_lower_bound, index_bound_from_lambda, lll_reduce_points
from .tate import kodaira_symbols
from .torsion import torsion_structure, torsion_points


def fmt_point(P) -> str:
    if P is None:
        return "O"
    return "(%s, %s)" % (P[0], P[1])


@dataclass
class RankResult:
    E: EllipticCurve
    Emin: EllipticCurve
    conductor: int
    kodaira: dict
    torsion_invariants: list
    torsion_generators: list
    selmer_rank: int | None
    two_torsion_rank: int
    rank_lower: int
    rank_upper: int | None
    generators: list
    heights: list
    regulator: float
    saturation_bound: int
    saturation_proved: bool
    index_bound: int | None
    search_bound: int
    descent_curve: EllipticCurve | None = None
    root_number: int | None = None
    analytic_rank: int | None = None
    L_value: float | None = None
    real_period: float | None = None
    tamagawa: int = 1
    sha_analytic: float | None = None
    notes: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    @property
    def rank(self) -> int | None:
        return self.rank_lower if self.rank_lower == self.rank_upper else None

    @property
    def descent_done(self) -> bool:
        return self.rank_upper is not None

    @property
    def rank_status(self) -> str:
        if self.rank is not None:
            return "proved"
        if not self.descent_done:
            if self.analytic_rank is not None and self.analytic_rank == self.rank_lower:
                return "conjectural (= rank_lower, which the analytic rank agrees with); no descent was done"
            return "only a lower bound; no descent was done"
        if self.analytic_rank is not None and self.analytic_rank == self.rank_lower:
            return "conjectural (= rank_lower; the remaining 2-Selmer classes would be Sha[2])"
        if self.analytic_rank is not None and self.analytic_rank == self.rank_upper:
            return "conjectural (= rank_upper; points of large height missing)"
        return "unknown within bounds"

    def report(self) -> str:
        L = []
        L.append("Elliptic curve %s" % (self.E,))
        if self.Emin != self.E:
            L.append("  minimal model %s" % (self.Emin,))
        L.append("  conductor N = %d;  bad primes: %s" % (
            self.conductor, ", ".join("%d: %s (f=%d, c=%d)" % (p, ld.kodaira, ld.f, ld.cp) for p, ld in self.kodaira.items()) or "none"))
        tors = "trivial" if not self.torsion_invariants else " x ".join("Z/%d" % n for n in self.torsion_invariants)
        L.append("  torsion subgroup: %s" % tors + ("" if not self.torsion_generators else "  generators " + ", ".join(fmt_point(T) for T in self.torsion_generators)))
        if not self.descent_done:
            L.append("  2-descent not attempted: no upper bound for the rank")
        elif self.descent_curve is not None:
            L.append("  2-descent on the isogenous curve %s:" % (self.descent_curve,))
            L.append("    dim Sel^2(E'/Q) = %d, dim E'(Q)[2] = %d  =>  rank <= %d" % (self.selmer_rank, self.two_torsion_rank, self.rank_upper))
        else:
            L.append("  2-descent: dim Sel^2(E/Q) = %d, dim E(Q)[2] = %d  =>  rank <= %d" % (self.selmer_rank, self.two_torsion_rank, self.rank_upper))
        L.append("  independent points found: %d  =>  rank >= %d" % (self.rank_lower, self.rank_lower))
        if self.rank is not None:
            L.append("  RANK = %d (proved)" % self.rank)
        elif not self.descent_done:
            L.append("  RANK >= %d  (status: %s)" % (self.rank_lower, self.rank_status))
        else:
            L.append("  %d <= RANK <= %d  (status: %s)" % (self.rank_lower, self.rank_upper, self.rank_status))
        for P, h in zip(self.generators, self.heights):
            L.append("  generator %s   canonical height %.12f" % (fmt_point(P), h))
        if self.generators:
            L.append("  regulator %.12f" % self.regulator)
            if self.saturation_proved:
                L.append("  generators proved saturated (index bound %d, all primes below checked)" % self.index_bound)
            else:
                L.append("  generators saturated at all primes <= %d (index bound %s)" % (self.saturation_bound, self.index_bound))
        if self.analytic_rank is not None:
            L.append("  L-function: root number %+d, analytic rank %d, L^(%d)(E,1) = %.12f" % (self.root_number, self.analytic_rank, self.analytic_rank, self.L_value))
            L.append("  real period %.12f, Tamagawa product %d" % (self.real_period, self.tamagawa))
            if self.sha_analytic is not None:
                L.append("  BSD: #Sha(E/Q) predicted = %.9f" % self.sha_analytic)
        for n in self.notes:
            L.append("  note: " + n)
        L.append("  timings: " + ", ".join("%s %.2fs" % kv for kv in self.timings.items()))
        return "\n".join(L)


AUTO_HEIGHT_CAP = 13.0   # how deep the index-bound search may go on its own (about 20 s)


class _NoDescent:
    """Stands in for a DescentResult when the descent was skipped: the points come
    from a direct search, so there is a lower bound for the rank and no upper one."""

    class Dummy:
        def __init__(self, search_bound):
            self.search_bound = search_bound

    def __init__(self, points):
        self.points = points
        self.notes = []
        self.selmer_rank = None
        self.two_torsion_rank = 0
        self.rank_lower = len(points)
        self.rank_upper = None


def _search_independent_points(E: EllipticCurve, height_search: float):
    """Independent points of infinite order of naive height at most height_search."""
    from .search import search_points
    from .heights import height_matrix
    Ei, urst = E.integral_model()
    found = []
    for Pi in search_points(Ei, height_search):
        P = EllipticCurve.unmap_point(Pi, urst)
        if E.order(P, 16) is not None:
            continue
        trial = found + [P]
        G = height_matrix(E, trial)
        if _det(G) > 1e-9:
            found = trial
    return found


def _det(G):
    n = len(G)
    M = [row[:] for row in G]
    det = 1.0
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(M[k][i]))
        if abs(M[p][i]) < 1e-12:
            return 0.0
        if p != i:
            M[i], M[p] = M[p], M[i]
            det = -det
        det *= M[i][i]
        for k in range(i + 1, n):
            f = M[k][i] / M[i][i]
            for j in range(i, n):
                M[k][j] -= f * M[i][j]
    return det


def _height_lower_bound_isogeny(E, cls, height_search: float):
    """Lower bound for the canonical height of a non-torsion point of E(Q), taken
    over the whole isogeny class.

    A curve with large coefficients has a poor height-difference bound, so the
    exhaustive search needed for a bound on E itself can be out of reach.  But an
    isogeny φ : E → C of degree d satisfies ĥ_C(φP) = d·ĥ_E(P), and φP is
    non-torsion when P is, so any lower bound λ_C for C(Q) gives λ_C/d for E(Q) —
    and the small-coefficient curves of the class have much better bounds.  (For
    91b3, Silverman's bound on the curve itself needs a search to h(x) ≤ 12.3,
    about 80 s; the two 3-isogenies to 91b1 give the same conclusion in a
    fraction of a second.)"""
    best, how = None, None
    for C, chain in ([(E, [])] if cls is None else cls):
        Ci, _ = C.integral_model()
        lo, _ = height_difference_bound(Ci)
        # the search must reach h(x) > -lo for the bound to say anything; deepen
        # automatically up to AUTO_HEIGHT_CAP, but never below what was asked for
        H = height_search if height_search + lo > 0.1 else max(height_search, min(-lo + 0.5, AUTO_HEIGHT_CAP))
        d = 1
        for phi in chain:
            d *= phi.degree
        if d > 1 and (best is not None and (H + lo) / d <= best):
            continue                      # cannot beat what we have, whatever it finds
        lam = height_lower_bound(C, H)
        if lam is None:
            continue
        if best is None or lam / d > best:
            best = lam / d
            how = (C, d, H)
    if how is None:
        return None, "no height lower bound: the search height %.1f is below Silverman's bound on every curve of the isogeny class" % height_search
    C, d, H = how
    if d == 1:
        return best, "height lower bound from a search to h(x) <= %.1f on the curve itself" % H
    return best, "height lower bound transported from the %d-isogenous curve %s (search to h(x) <= %.1f, divided by %d)" % (d, C, H, d)


def mordell_weil(E, search_bounds=(100, 400, 1500), saturation_bound: int = 100,
                 lseries: bool = True, lseries_conductor_limit: int = 10 ** 7,
                 height_search: float = 7.0, use_isogenies: bool = True,
                 max_descent_cost: float | None = 1e11, verbose: bool = False) -> RankResult:
    if not isinstance(E, EllipticCurve):
        E = EllipticCurve(E)
    T = {}
    t0 = time.time()
    Emin, _ = E.minimal_model()
    kod = kodaira_symbols(Emin)
    N = 1
    for p, ld in kod.items():
        N *= p ** ld.f
    tam = 1
    for ld in kod.values():
        tam *= ld.cp
    T["local"] = time.time() - t0

    t0 = time.time()
    tors_inv, tors_gens = torsion_structure(E)
    T["torsion"] = time.time() - t0

    # choose the cheapest curve of the isogeny class for the 2-descent
    t0 = time.time()
    notes = []
    descent_curve, chain = Emin, []
    cls = None
    best_cost = TwoDescent(Emin).cost()
    if use_isogenies:
        from .isogeny import isogeny_class, pull_back
        cls, urst0 = isogeny_class(E)
        costs = [(TwoDescent(C).cost(), i) for i, (C, _) in enumerate(cls)]
        best_cost, best = min(costs)
        if best != 0 and best_cost * 4 < costs[0][0]:
            descent_curve, chain = cls[best]
            notes.append("2-descent done on the isogenous curve %s (isogeny degrees %s; estimated cost %.2g instead of %.2g)"
                         % (descent_curve, [phi.degree for phi in chain], best_cost, costs[0][0]))
    T["isogenies"] = time.time() - t0

    t0 = time.time()
    if max_descent_cost is not None and best_cost > max_descent_cost:
        # No curve of the class is within reach: give an honest lower bound from a
        # direct search instead of grinding through the quartics.  The enumeration
        # is about |I|^{3/2} sieve steps, so this happens when the whole isogeny
        # class has large invariants.
        notes.append("2-descent not attempted: the cheapest curve of the isogeny class needs about %.2g sieve "
                     "steps, above the limit %.2g; only a lower bound for the rank is proved" % (best_cost, max_descent_cost))
        res = _NoDescent(_search_independent_points(Emin, height_search))
        D = _NoDescent.Dummy(int(exp(height_search)))
        T["descent"] = time.time() - t0
    else:
        D = TwoDescent(descent_curve, search_bound=search_bounds[0], verbose=verbose)
        res = D.run()
        for b in search_bounds[1:]:
            if res.rank_lower >= res.rank_upper:
                break
            res = D.extend_search(b)
        T["descent"] = time.time() - t0
    notes += res.notes
    points = list(res.points)
    if chain:
        # pull the points back to E through the dual isogenies (finite kernel: independence is kept)
        _, urst0 = E.minimal_model()
        points = [EllipticCurve.unmap_point(pull_back(chain, Pt), urst0) for Pt in points]
        assert all(Pt is not None and E.is_on(Pt) for Pt in points)

    t0 = time.time()
    tors_pts = torsion_points(E)
    sat_proved = True   # vacuous when there are no points
    ib = None
    if points:
        sat = Saturator(E, points, torsion=tors_pts, torsion_generators=tors_gens, verbose=verbose)
        lam, lam_note = _height_lower_bound_isogeny(E, cls if use_isogenies else None, height_search)
        if lam_note:
            notes.append(lam_note)
        ib = index_bound_from_lambda(E, points, lam) if lam else None
        if ib is not None:
            notes.append("height lower bound %.4g on non-torsion points gives index bound %d" % (lam, ib))
        # saturating at every prime <= index bound proves the generators; with no
        # (or a huge) index bound, saturate at all primes <= saturation_bound
        bound = ib if ib is not None else saturation_bound
        if ib is not None and ib > 10 ** 4:
            notes.append("index bound %d too large to saturate fully; saturating at primes <= %d" % (ib, saturation_bound))
            bound = saturation_bound
        proven = sat.saturate(bound) if bound >= 2 else []
        points = sat.points
        notes += sat.log
        failed = [p for p, ok in proven if not ok]
        if failed:
            notes.append("saturation at p = %s could not be proved" % failed)
        sat_proved = (ib is not None and bound >= ib and not failed)
        points = lll_reduce_points(E, points)
    T["saturation"] = time.time() - t0

    t0 = time.time()
    heights = [canonical_height(E, P) for P in points]
    reg = regulator(E, points) if points else 1.0
    T["heights"] = time.time() - t0

    w = ran = Lval = om = sha = None
    if lseries and N <= lseries_conductor_limit:
        t0 = time.time()
        try:
            from .lseries import LSeries
            Ls = LSeries(E)
            w = Ls.root_number()
            ran, Lval = Ls.analytic_rank()
            om = Ls.real_period()
            if res.rank_upper is not None and (res.rank_upper - ran) % 2:
                notes.append("WARNING: analytic rank %d and 2-Selmer rank bound %d have different parity; "
                             "Sha[2] would be of non-square order (check the computation)" % (ran, res.rank_upper))
            if ran < res.rank_lower:
                notes.append("WARNING: analytic rank %d < number of independent points %d: contradicts BSD" % (ran, res.rank_lower))
            r = res.rank_lower if res.rank_lower == res.rank_upper else None
            if r is not None and ran != r:
                notes.append("WARNING: analytic rank %d differs from the proved rank %d" % (ran, r))
            if ran == res.rank_lower:
                ntors = 1
                for n in tors_inv:
                    ntors *= n
                sha = Lval / factorial(ran) * ntors ** 2 / (om * reg * tam)
                if points and not sat_proved:
                    notes.append("#Sha prediction assumes the generators are saturated")
        except ArithmeticError as ex:
            notes.append("L-series: %s" % ex)
        T["lseries"] = time.time() - t0
    elif lseries:
        notes.append("conductor %d exceeds the L-series limit %d; analytic rank skipped" % (N, lseries_conductor_limit))

    return RankResult(E, Emin, N, kod, tors_inv, tors_gens, res.selmer_rank, res.two_torsion_rank,
                      res.rank_lower, res.rank_upper, points, heights, reg,
                      bound if points else 0, sat_proved, ib, D.search_bound, descent_curve if chain else None,
                      w, ran, Lval, om, tam, sha, notes, T)
