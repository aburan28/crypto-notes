import os
import random
import sys

DATA = os.environ.get('ECDATA', 'data')   # the folder with John Cremona's allcurves/allgens files
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import cypari2
from fractions import Fraction
from ecrank.curve import EllipticCurve
from ecrank.torsion import torsion_structure
pari = cypari2.Pari()
random.seed(2)
curves = []
for line in open(DATA + '/allcurves.00000-09999'):
    parts = line.split(); N = int(parts[0])
    if N > int(sys.argv[1]) and random.random() > 0.01: continue
    curves.append(eval(parts[3]))
curves += [[0,0,0,-1,0],[0,0,0,0,1],[1,0,0,-1070,7812],[0,0,0,-43,166],[1,-1,1,-3,3],[0,1,0,-1,0]]
bad = n = 0
for a in curves:
    E = EllipticCurve(a)
    for Ex in (E, E.transform(Fraction(1,2),3,5,7)):
        inv, gens = torsion_structure(Ex)
        t = pari.elltors(pari.ellinit([str(x) for x in Ex.ainvs]))
        pinv = [int(v) for v in t[1]]
        n += 1
        ok = sorted(inv, reverse=True) == pinv and all(Ex.order(g, 16) == o for g, o in zip(gens, inv)) and all(Ex.is_on(g) for g in gens)
        if not ok:
            bad += 1; print('BAD', a, inv, pinv, gens)
print('checked', n, 'bad', bad)
