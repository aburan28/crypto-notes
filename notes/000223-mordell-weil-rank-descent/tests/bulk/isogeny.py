"""Isogeny classes against PARI's ellisomat (compared by j-invariant multiset)."""
import os
import sys
import time

DATA = os.environ.get('ECDATA', 'data')   # the folder with John Cremona's allcurves/allgens files
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import cypari2
from fractions import Fraction as F
from ecrank.curve import EllipticCurve
from ecrank.isogeny import isogeny_class
pari = cypari2.Pari(); pari.allocatemem(10**9, silent=True)
Nmax = int(sys.argv[1])
rows = []
for line in open(DATA + '/allcurves.00000-09999'):
    p = line.split(); N = int(p[0])
    if N > Nmax: break
    rows.append((N, p[1] + p[2], eval(p[3])))
bad = n = 0; t0 = time.time(); sizes = {}
for N, lab, a in rows:
    mine = sorted(str(C.j) for C, _ in isogeny_class(EllipticCurve(a))[0])
    theirs = sorted(str(F(str(pari.ellinit([0, 0, 0, c[0], c[1]])[12]))) for c in pari.ellisomat(pari.ellinit(a), 1)[0])
    n += 1
    sizes[len(theirs)] = sizes.get(len(theirs), 0) + 1
    if mine != theirs:
        bad += 1
        print('BAD', N, lab, a, len(mine), len(theirs), flush=True)
    if n % 200 == 0:
        print('...', n, 'done %.0fs' % (time.time() - t0), flush=True)
print('COUNT checked %d classes, %d disagree, sizes %s, %.0fs' % (n, bad, sorted(sizes.items()), time.time() - t0))
