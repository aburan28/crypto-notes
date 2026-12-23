"""End-to-end: mordell_weil() against Cremona's tables (rank, regulator via allgens) and PARI."""
import os
import random
import sys
import time

DATA = os.environ.get('ECDATA', 'data')   # the folder with John Cremona's allcurves/allgens files
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import cypari2
from fractions import Fraction as F
from ecrank.curve import EllipticCurve
from ecrank.rank import mordell_weil
from ecrank.heights import regulator
pari = cypari2.Pari()
Nmax = int(sys.argv[1]); frac = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
random.seed(11)
rows = []
for line in open(DATA + '/allgens.00000-09999'):
    parts = line.split(); N = int(parts[0])
    if N > Nmax: break
    if random.random() > frac: continue
    gens = [tuple(int(v) for v in g.strip('[]').split(':')) for g in parts[6:6 + int(parts[4])]]
    rows.append((N, parts[1] + parts[2], eval(parts[3]), int(parts[4]), gens))
bad = n = 0; t0 = time.time(); tmax = 0
for N, lab, a, rank, gens in rows:
    t = time.time()
    try:
        r = mordell_weil(a, lseries=True)
    except Exception as ex:
        print('EXC', N, lab, a, repr(ex), flush=True); bad += 1; continue
    dt = time.time() - t; tmax = max(tmax, dt)
    n += 1
    flags = []
    if r.rank != rank:
        if r.rank is None and r.rank_lower <= rank <= r.rank_upper: flags.append('SHA2-GAP(%d..%d)' % (r.rank_lower, r.rank_upper))
        else: flags.append('RANK %s vs %d' % (r.rank, rank))
    if r.analytic_rank != rank: flags.append('ANRANK %s' % r.analytic_rank)
    if rank == 0 and r.rank is None and r.sha_analytic is not None and abs(r.sha_analytic - round(r.sha_analytic)) < 1e-5 and round(r.sha_analytic) > 1: flags = [f for f in flags if not f.startswith('sha=')]
    if r.analytic_rank is not None and r.real_period is None: flags.append('LSERR %s' % [x for x in r.notes if 'L-series' in x])
    if r.analytic_rank is not None and r.real_period is not None:
        pE = pari.ellinit(a); par = pari.ellanalyticrank(pE)
        if abs(r.L_value - float(par[1])) > 1e-9 * max(1, abs(r.L_value)): flags.append('LVAL %.12f vs pari %.12f' % (r.L_value, float(par[1])))
        pom = float(pari('ellinit(%s).omega[1]' % a)) * (2 if EllipticCurve(a).disc > 0 else 1)
        if abs(r.real_period - pom) > 1e-10 * pom: flags.append('OMEGA %.12f vs pari %.12f' % (r.real_period, pom))
    if rank > 0 and r.rank == rank:
        E = EllipticCurve(a)
        reg_table = regulator(E, [(F(x, z), F(y, z)) for (x, y, z) in gens])
        if abs(r.regulator - reg_table) > 1e-6 * max(1, reg_table): flags.append('REG %.6f vs table %.6f' % (r.regulator, reg_table))
        if not r.saturation_proved: flags.append('SAT-UNPROVED(idx bound %s)' % r.index_bound)
    if r.sha_analytic is not None:
        sh = r.sha_analytic
        if abs(sh - round(sh)) > 1e-5 or round(sh) < 1: flags.append('SHA %.6f' % sh)
        elif round(sh) != 1: flags.append('sha=%d' % round(sh))
    if any('WARNING' in x for x in r.notes): flags.append('WARN')
    if dt > 30: flags.append('SLOW %.0fs' % dt)
    if flags:
        if any(f.startswith(('RANK', 'ANRANK', 'REG', 'SHA', 'WARN', 'EXC', 'LVAL', 'OMEGA', 'LSERR')) for f in flags): bad += 1
        print('FLAG', N, lab, a, 'true rank', rank, 'mine', (r.rank_lower, r.rank_upper), flags, flush=True)
    if n % 50 == 0: print('...', n, 'done', 'elapsed %.0f' % (time.time() - t0), 'maxt %.1f' % tmax, flush=True)
print('checked', n, 'bad', bad, 'max time %.2f' % tmax, 'total %.0f' % (time.time() - t0))
