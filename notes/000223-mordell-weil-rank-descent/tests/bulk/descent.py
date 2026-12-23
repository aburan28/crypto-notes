import os
import random
import sys
import time

DATA = os.environ.get('ECDATA', 'data')   # the folder with John Cremona's allcurves/allgens files
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import cypari2
from ecrank.curve import EllipticCurve
from ecrank.descent import two_descent
pari = cypari2.Pari()
Nmin = 1; Nmax = int(sys.argv[1]); frac = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
if len(sys.argv) > 3: Nmin = int(sys.argv[3])
random.seed(3)
rows = []
for line in open(DATA + '/allcurves.00000-09999'):
    parts = line.split(); N = int(parts[0])
    if N > Nmax: break
    if N < Nmin: continue
    if random.random() > frac: continue
    rows.append((N, parts[1]+parts[2], eval(parts[3]), int(parts[4])))
bad = 0; low = 0; n = 0; tmax = 0
t0 = time.time()
for N, lab, a, rank in rows:
    t = time.time()
    from ecrank.descent import TwoDescent
    E = EllipticCurve(a)
    cost = TwoDescent(E).cost()
    if cost > 3 * 10 ** 9:
        print('SKIP (cost %.1e)' % cost, N, lab, a, flush=True); continue
    try:
        r = two_descent(E, search_bound=60)
    except Exception as ex:
        print('EXC', N, lab, a, repr(ex)); bad += 1; continue
    dt = time.time() - t; tmax = max(tmax, dt)
    pE = pari.ellinit(a)
    pr = pari.ellrank(pE)
    R = int(pr[1])
    sel = len(pari.ell2cover(pE))   # basis of Sel^2(E/Q) including torsion image
    n += 1
    flags = []
    if r.selmer_rank != sel: flags.append('SEL %d vs pari %d' % (r.selmer_rank, sel))
    if r.rank_upper < R: flags.append('UPPER %d < pari %d' % (r.rank_upper, R))
    if r.rank_lower > rank: flags.append('LOWER %d > true %d' % (r.rank_lower, rank))
    if r.rank_upper < rank: flags.append('UPPER %d < true %d' % (r.rank_upper, rank))
    if any('WARNING' in x for x in r.notes): flags.append('WARN')
    if dt > 20: print('SLOW', N, lab, a, '%.1fs' % dt, flush=True)
    if r.rank_lower < rank: low += 1
    if flags:
        bad += 1
        print('BAD', N, lab, a, 'true', rank, 'mine', (r.rank_lower, r.rank_upper, r.selmer_rank), 'pari', list(pr)[:3], 'sel', sel, flags, flush=True)
    if n % 200 == 0: print('...', n, 'done', 'elapsed %.0f' % (time.time()-t0), 'maxt %.1f' % tmax, flush=True)
print('checked', n, 'bad', bad, 'lower<true', low, 'max time %.2f' % tmax, 'total %.0f' % (time.time()-t0))
