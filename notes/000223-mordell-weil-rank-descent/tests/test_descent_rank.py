"""2-descent, heights, saturation and the driver on curves with known rank
(Cremona's tables / LMFDB)."""
from fractions import Fraction as F

import pytest

from ecrank.curve import EllipticCurve
from ecrank.descent import two_descent
from ecrank.heights import canonical_height, regulator, height_difference_bound, naive_height
from ecrank.saturate import Saturator, divide_point
from ecrank.rank import mordell_weil

# (a-invariants, rank, dim Sel^2) -- Sel^2 dimensions from PARI's ell2cover
DESCENT = [
    ([0, -1, 1, -10, -20], 0, 0),          # 11a1
    ([0, 0, 1, -1, 0], 1, 1),              # 37a1
    ([0, 1, 1, -2, 0], 2, 2),              # 389a1
    ([0, 0, 1, -7, 6], 3, 3),              # 5077a1
    ([0, 0, 0, -1, 0], 0, 2),              # y^2 = x^3 - x: full 2-torsion, rank 0
    ([1, -1, 0, -6, 0], 1, 2),             # Z/2 torsion, rank 1
    ([0, 0, 0, -7, 10], 2, 2),             # rank 2, trivial torsion
    ([0, 0, 0, -82, 0], 3, 4),             # y^2 = x^3 - 82x: rank 3, E(Q)[2] = Z/2
    ([1, 1, 1, -87552, -10007679], 0, 3),  # 114c3: Sha[2] = (Z/2)^2, rank 0
    ([0, 1, 0, -3200, -70752], 0, 3),      # 120a5: Sha[2] = (Z/2)^2
    ([1, 0, 1, -4, -3], 1, 2),             # 185c1 (was mis-enumerated before the type fix)
    ([1, 0, 0, -1920800, -1024800150], 0, 3),  # 210e7
]


@pytest.mark.parametrize("a, rank, sel", DESCENT)
def test_two_descent(a, rank, sel):
    r = two_descent(EllipticCurve(a), search_bound=100)
    assert r.selmer_rank == sel
    assert r.rank_lower <= rank <= r.rank_upper
    assert not any("WARNING" in n for n in r.notes)
    for P in r.points:
        assert r.E.is_on(P) and r.E.order(P, 16) is None


def test_heights_37a1():
    E = EllipticCurve([0, 0, 1, -1, 0])
    P = (F(0), F(0))
    h = canonical_height(E, P)
    assert abs(h - 0.0511114082399688) < 1e-11       # PARI ellheight
    assert abs(canonical_height(E, E.mul(7, P)) - 49 * h) < 1e-10
    lo, hi = height_difference_bound(E)
    for n in range(1, 8):
        Q = E.mul(n, P)
        assert lo <= canonical_height(E, Q) - naive_height(Q) <= hi


def test_heights_large_model_precision():
    # 6267 [1,1,1,-3584,81092]: double precision lost 1e-7 here before the decimal Tate series
    E = EllipticCurve([1, 1, 1, -3584, 81092])
    assert abs(canonical_height(E, (F(34), F(-16))) - 0.585551362175737) < 1e-11
    # model independence
    E2 = E.transform(F(1, 2), 3, 5, 7)
    P2 = EllipticCurve.map_point((F(34), F(-16)), (F(1, 2), 3, 5, 7))
    assert abs(canonical_height(E2, P2) - 0.585551362175737) < 1e-11


def test_regulator_389a1():
    E = EllipticCurve([0, 1, 1, -2, 0])
    reg = regulator(E, [(F(0), F(0)), (F(1), F(0))])
    assert abs(reg - 0.152460177943144) < 1e-10


def test_saturation_5077a1():
    E = EllipticCurve([0, 0, 1, -7, 6])
    pts = [(F(17, 16), F(-25, 64)), (F(9, 16), F(-133, 64)), (F(0), F(2))]   # index 3 in E(Q)
    s = Saturator(E, pts)
    assert all(ok for _, ok in s.saturate(20))
    assert any("divisible by" in m for m in s.log)
    assert abs(regulator(E, s.points) - 0.417143558758384) < 1e-9
    assert divide_point(E, E.mul(3, (F(-2), F(3))), 3)


@pytest.mark.parametrize("a, rank, tors", [
    ([0, 0, 1, -1, 0], 1, []), ([0, -1, 1, -10, -20], 0, [5]), ([0, 1, 1, -2, 0], 2, []),
    ([0, 0, 1, -7, 6], 3, []), ([1, 1, 0, 8, 10], 1, [2]), ([1, 0, 1, -4, -3], 1, [2]),
])
def test_driver(a, rank, tors):
    r = mordell_weil(a, lseries=True)
    assert r.rank == rank
    assert r.torsion_invariants == tors
    assert r.analytic_rank == rank
    assert r.saturation_proved
    assert r.sha_analytic is not None and abs(r.sha_analytic - 1) < 1e-6
    assert not any("WARNING" in n for n in r.notes)


def test_driver_sha2_curve():
    """114c3 has Sha(E/Q)[2] = (Z/2)^2: a 2-descent cannot prove the rank, and the
    driver must say so instead of guessing."""
    r = mordell_weil([1, 1, 1, -87552, -10007679], lseries=True)
    assert r.rank is None and (r.rank_lower, r.rank_upper) == (0, 2)
    assert r.analytic_rank == 0
    assert r.rank_status.startswith("conjectural")


def test_driver_cost_limit():
    """With the descent out of reach the driver must report a lower bound and say
    that no upper bound was proved, instead of enumerating quartics forever."""
    r = mordell_weil([0, 1, 1, -2, 0], max_descent_cost=1.0, lseries=False)
    assert r.rank is None and r.rank_upper is None and r.rank_lower == 2
    assert not r.descent_done
    assert "not attempted" in r.report()
    assert abs(r.regulator - 0.152460177943144) < 1e-10
