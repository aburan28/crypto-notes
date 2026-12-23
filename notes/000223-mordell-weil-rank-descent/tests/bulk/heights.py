import os
import random
import sys

DATA = os.environ.get('ECDATA', 'data')   # the folder with John Cremona's allcurves/allgens files
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import cypari2
from fractions import Fraction as F
from ecrank.curve import EllipticCurve
from ecrank.heights import canonical_height, height_difference_bound, naive_height, regulator
pari = cypari2.Pari()
random.seed(5)
rows = []
for line in open(DATA + '/allgens.00000-09999'):
    parts = line.split()
    N = int(parts[0]); r = int(parts[4])
    if r == 0: continue
    if N > int(sys.argv[1]): break
    gens = [tuple(int(v) for v in g.strip('[]').split(':')) for g in parts[6:]]
    rows.append((N, eval(parts[3]), gens))
bad = n = 0; maxerr = 0
for N, a, gens in rows:
    E = EllipticCurve(a)
    pE = pari.ellinit(a)
    pts = [(F(x, z), F(y, z)) for (x, y, z) in gens]
    test = list(pts)
    for P in pts:
        test.append(E.mul(2, P)); test.append(E.mul(3, P))
    if len(pts) >= 2:
        test.append(E.add(pts[0], pts[1]))
    lo, hi = height_difference_bound(E)
    for P in test:
        if P is None: continue
        try:
            pass
        except Exception: pass
        if P is None: continue
        assert E.is_on(P)
        h = canonical_height(E, P)
        hp = float(pari.ellheight(pE, [str(P[0]), str(P[1])]))
        err = abs(h - hp); maxerr = max(maxerr, err); n += 1
        if err > 1e-9:
            bad += 1; print('BAD', N, a, P, h, hp)
        d = h - naive_height(P)
        if not (lo <= d <= hi):
            bad += 1; print('BOUND', N, a, P, d, lo, hi)
    # non-minimal model
    E2 = E.transform(F(1,2), 3, 5, 7)
    for P in pts[:1]:
        P2 = EllipticCurve.map_point(P, (F(1,2),3,5,7))
        h2 = canonical_height(E2, P2); h = canonical_height(E, P)
        if abs(h-h2) > 1e-9: bad += 1; print('MODEL', N, a, h, h2)
    if len(pts) >= 2:
        reg = regulator(E, pts)
        preg = float(pari.matdet(pari.ellheightmatrix(pE, [[str(P[0]), str(P[1])] for P in pts])))
        if abs(reg - preg) > 1e-8 * max(1, abs(preg)): bad += 1; print('REG', N, a, reg, preg)
print('COUNT checked', n, 'bad', bad, 'maxerr', maxerr)
