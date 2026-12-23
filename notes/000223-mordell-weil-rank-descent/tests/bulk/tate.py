import os
import random
import re
import sys

DATA = os.environ.get('ECDATA', 'data')   # the folder with John Cremona's allcurves/allgens files
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import cypari2
from fractions import Fraction
from ecrank.curve import EllipticCurve
from ecrank.tate import kodaira_symbols, conductor, tamagawa_product
pari = cypari2.Pari()
def kod(code):
    code = int(code)
    if code == 1: return 'I0'
    if code == 2: return 'II'
    if code == 3: return 'III'
    if code == 4: return 'IV'
    if code > 4: return 'I%d' % (code-4)
    if code == -1: return 'I0*'
    if code == -2: return 'II*'
    if code == -3: return 'III*'
    if code == -4: return 'IV*'
    return 'I%d*' % (-code-4)
bad = 0; n = 0
curves = []
for line in open(DATA + '/allcurves.00000-09999'):
    parts = line.split()
    N = int(parts[0])
    if N > int(sys.argv[1]) and random.random() > 0.02: continue
    curves.append(eval(parts[3]))
curves += [[0,0,0,0,1],[0,0,0,-1,0],[0,0,0,0,16],[1,1,1,1,1],[0,0,0,-3,2],[0,0,0,0,-432],[0,0,0,0,-1],[1,0,0,0,-1],[0,0,0,3,0],[0,0,0,0,27],[0,0,0,-27,0]]
random.seed(1)
for _ in range(60):
    a = [random.randint(-9,9) for _ in range(5)]
    curves.append(a)
for a in curves:
    try:
        E = EllipticCurve(a)
    except ValueError:
        continue
    for Ex in (E, E.transform(Fraction(1,2),3,5,7), E.transform(Fraction(1,6),1,1,1)):
        pE = pari.ellinit([str(x) for x in Ex.ainvs])
        gr = pari.ellglobalred(pE)
        mine = kodaira_symbols(Ex)
        n += 1
        ok = int(gr[0]) == conductor(Ex) and int(gr[2]) == tamagawa_product(Ex)
        for p, ld in mine.items():
            lr = pari.elllocalred(pE, p)
            if (int(lr[0]), kod(lr[1]), int(lr[3])) != (ld.f, ld.kodaira, ld.cp):
                ok = False
                print('MISMATCH', a, p, (int(lr[0]), kod(lr[1]), int(lr[3])), (ld.f, ld.kodaira, ld.cp))
        if not ok:
            bad += 1
            print('BAD', a, gr[0], gr[2], conductor(Ex), tamagawa_product(Ex))
print('checked', n, 'bad', bad)
