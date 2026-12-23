"""Curve arithmetic, minimal models, Tate's algorithm, torsion."""
from fractions import Fraction as F

import pytest

from ecrank.curve import EllipticCurve
from ecrank.tate import kodaira_symbols, conductor, tamagawa_product
from ecrank.torsion import torsion_structure

# (a-invariants, conductor, Kodaira symbols, Tamagawa product, torsion invariants) from Cremona's tables
TABLE = [
    ([0, -1, 1, -10, -20], 11, {11: "I5"}, 5, [5]),
    ([0, 0, 1, -1, 0], 37, {37: "I1"}, 1, []),
    ([0, 1, 1, -2, 0], 389, {389: "I1"}, 1, []),
    ([1, 1, 1, -87552, -10007679], 114, {2: "I5", 3: "I3", 19: "I1"}, 5, [2]),
    ([0, 0, 0, -82, 0], 430336, {2: "III", 41: "III"}, 4, [2]),
    ([1, 0, 1, 4, -6], 14, {2: "I6", 7: "I3"}, 6, [6]),
    ([0, -1, 1, -7820, -263580], 11, {11: "I1"}, 1, []),
    ([1, 1, 1, -11338, -67969], 150, {2: "I3", 3: "I1", 5: "I12*"}, 12, [2]),
]


@pytest.mark.parametrize("a, N, kod, tam, tors", TABLE)
def test_local_data_and_torsion(a, N, kod, tam, tors):
    E = EllipticCurve(a)
    ld = kodaira_symbols(E)
    assert {p: d.kodaira for p, d in ld.items()} == kod
    assert conductor(E) == N
    assert tamagawa_product(E) == tam
    assert torsion_structure(E)[0] == tors


def test_tamagawa_known_values():
    assert tamagawa_product(EllipticCurve([0, -1, 1, -10, -20])) == 5
    assert tamagawa_product(EllipticCurve([0, 0, 0, -82, 0])) == 4
    # torsion of y^2 = x^3 - 82x is Z/2 (x^2 - 82 has no rational root), not full 2-torsion
    assert torsion_structure(EllipticCurve([0, 0, 0, -82, 0]))[0] == [2]


def test_group_law_and_models():
    E = EllipticCurve([0, 0, 1, -1, 0])  # 37a1, generator (0,0)
    P = (F(0), F(0))
    Q = E.mul(5, P)
    assert E.is_on(Q) and E.add(E.mul(3, P), E.mul(2, P)) == Q
    assert E.mul(-5, P) == E.neg(Q)
    # a non-minimal model and its minimal model
    E2 = E.transform(F(1, 6), 3, 5, 7)
    Em, urst = E2.minimal_model()
    assert Em == E
    P2 = EllipticCurve.map_point(P, (F(1, 6), 3, 5, 7))
    assert E2.is_on(P2) and EllipticCurve.map_point(P2, urst) == P
    assert E2.j == E.j
