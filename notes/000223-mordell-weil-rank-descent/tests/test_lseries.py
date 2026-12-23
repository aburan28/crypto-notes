"""L-series: coefficients, root numbers, special values (reference values from PARI/GP)."""
from ecrank.curve import EllipticCurve
from ecrank.lseries import LSeries, real_period, _GSeries

REF = [  # a-invariants, root number, analytic rank, L^(r)(E,1), real period
    ([0, 0, 1, -1, 0], -1, 1, 0.305999773834052, 5.98691729246392),
    ([0, -1, 1, -10, -20], 1, 0, 0.253841860855911, 1.26920930427955),
    ([0, 1, 1, -2, 0], 1, 2, 1.518633000576853, 4.98042512171011),
    ([0, 0, 1, -7, 6], -1, 3, 10.39109940071580, 4.15168798308709),
    ([1, 1, 1, -87552, -10007679], 1, 0, 1.387723731825785, 0.277544746365254),
    ([0, 0, 1, -70383, 7187035], 1, 0, 1.684496332975479, 1.684496332975479),
]


def test_an_11a1():
    L = LSeries(EllipticCurve([0, -1, 1, -10, -20]))
    assert L.anlist(20)[1:] == [1, -2, -1, 2, 1, 2, -2, 0, -2, -2, 1, -2, 4, 4, -1, -4, -2, 4, 0, 2]


def test_special_values_and_periods():
    for a, w, r, Lr, om in REF:
        L = LSeries(EllipticCurve(a))
        assert L.root_number() == w
        rank, val = L.analytic_rank()
        assert rank == r
        assert abs(val - Lr) < 1e-10 * max(1, abs(Lr))
        assert abs(real_period(EllipticCurve(a)) - om) < 1e-12 * om


def test_G_series_values():
    # G_1(x) = E_1(x): E_1(1) = 0.219383934395520, E_1(0.5) = 0.559773594776160
    G1 = _GSeries(1)
    assert abs(float(G1(1.0)) - 0.219383934395520) < 1e-14
    assert abs(float(G1(0.5)) - 0.559773594776160) < 1e-14
    # G_2(1) = ∫_1^∞ e^{-t} log(t)^2 dt = 0.19568639443334 (mpmath quadrature)
    assert abs(float(_GSeries(2)(1.0)) - 0.195686394433340) < 1e-12
