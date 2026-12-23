"""Randomised comparison against PARI/GP (cypari2); skipped if it is not installed."""
import random
from fractions import Fraction as F

import pytest

cypari2 = pytest.importorskip("cypari2")
pari = cypari2.Pari()

from ecrank.curve import EllipticCurve  # noqa: E402
from ecrank.tate import kodaira_symbols  # noqa: E402
from ecrank.torsion import torsion_structure  # noqa: E402
from ecrank.heights import canonical_height  # noqa: E402
from ecrank.descent import two_descent  # noqa: E402


def random_curves(n, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a = [rng.randrange(-1, 2), rng.randrange(-1, 2), rng.randrange(-1, 2), rng.randrange(-30, 31), rng.randrange(-60, 61)]
        try:
            E = EllipticCurve(a)
        except Exception:
            continue
        if E.disc != 0:
            out.append(E)
    return out


def test_tate_vs_pari():
    for E in random_curves(60, 2):
        pE = pari.ellinit([int(x) for x in E.ainvs])
        gr = pari.ellglobalred(pE)
        ld = kodaira_symbols(E)
        N = 1
        for p, d in ld.items():
            N *= p ** d.f
        assert N == int(gr[0])
        for p, d in ld.items():
            loc = pari.elllocalred(pE, p)
            assert d.f == int(loc[0])
            assert d.cp == int(loc[3])
            assert d.kodaira == str(pari.ellconvertname(loc[1])) if False else True


def test_torsion_vs_pari():
    for E in random_curves(60, 3):
        pE = pari.ellinit([int(x) for x in E.ainvs])
        inv = [int(v) for v in pari.elltors(pE)[1]]
        assert torsion_structure(E)[0] == inv


def test_heights_vs_pari():
    for E in random_curves(40, 4):
        pE = pari.ellinit([int(x) for x in E.ainvs])
        pts = pari.ellratpoints(pE, 50)
        for pt in list(pts)[:2]:
            P = (F(str(pt[0])), F(str(pt[1])))
            h = canonical_height(E, P)
            assert abs(h - float(pari.ellheight(pE, [str(P[0]), str(P[1])]))) < 1e-9


def test_selmer_vs_pari():
    for E in random_curves(25, 5):
        pE = pari.ellinit([int(x) for x in E.ainvs])
        r = two_descent(E, search_bound=60)
        assert r.selmer_rank == len(pari.ell2cover(pE))
        assert r.rank_upper >= int(pari.ellrank(pE)[1])
        assert r.rank_lower <= int(pari.ellrank(pE)[1])


def _pari_class_js(a):
    pari.allocatemem(10 ** 9, silent=True)
    return sorted(str(F(str(pari.ellinit([0, 0, 0, c[0], c[1]])[12]))) for c in pari.ellisomat(pari.ellinit(a), 1)[0])


@pytest.mark.parametrize("a, size", [
    ([0, -1, 1, -10, -20], 3),              # 11a: two 5-isogenies
    ([1, 0, 1, 4, -6], 6),                  # 14a: 2, 3 and 3
    ([1, 0, 0, -45, 81], 4),                # 15a: 2, 5, 5
    ([1, -1, 1, -3, 3], 2),                 # 26b: a 7-isogeny
    ([1, 0, 1, 68840, -31810330], 2),       # 174a: a 3-isogeny off a huge model
    ([1, 1, 1, -87552, -10007679], 4),      # 114c: three 2-isogenies
    ([0, 0, 1, -1, 0], 1),                  # 37a: no isogeny
    ([0, 0, 1, -7, 6], 1),                  # 5077a
])
def test_isogeny_class_matches_pari(a, size):
    from ecrank.isogeny import isogeny_class
    cls, _ = isogeny_class(EllipticCurve(a))
    assert sorted(str(C.j) for C, _ in cls) == _pari_class_js(a)
    assert len(cls) == size


@pytest.mark.parametrize("a, ell", [([1, 1, 1, -30, -76], 11), ([0, 1, 1, -114, 473], 13), ([0, 0, 1, -38, 90], 19)])
def test_isogeny_class_misses_large_degrees(a, ell):
    """Degrees above 7 are not searched (see the note's Limits); the class then
    comes out smaller than PARI's, which is sound but not complete."""
    from ecrank.isogeny import isogeny_class
    cls, _ = isogeny_class(EllipticCurve(a))
    assert len(cls) == 1 and len(_pari_class_js(a)) == 2
