"""Run the full algorithm on the curves of vectors.txt and compare with the table:
rank, torsion structure, regulator of the listed generators, analytic rank and the
BSD quotient (which must be the square of an integer).  Prints COUNT lines for check.sh."""
import os
import sys
import time
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from ecrank.curve import EllipticCurve  # noqa: E402
from ecrank.rank import mordell_weil  # noqa: E402
from ecrank.heights import regulator  # noqa: E402


def main(path, limit=None, label=None):
    n = bad = undecided = 0
    t0 = time.time()
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        N, lab, a, rank, tors = int(parts[0]), parts[1], eval(parts[2]), int(parts[3]), eval(parts[4])
        gens = [tuple(int(v) for v in g.strip("[]").split(":")) for g in parts[5:5 + rank]]
        if limit and N > limit:
            break
        if label and lab != label:
            continue
        E = EllipticCurve(a)
        r = mordell_weil(E, lseries=True)
        flags = []
        interval = False
        if r.rank != rank:
            if (r.rank is None and r.rank_upper is not None
                    and r.rank_lower <= rank <= r.rank_upper and r.analytic_rank == rank):
                # a 2-descent cannot settle this one: Sha(E/Q)[2] is nontrivial.  The
                # bounds must still contain the true rank and agree with the analytic
                # rank; see the note's Limits.
                interval = True
            else:
                flags.append("rank %s != %d (bounds %s..%s)" % (r.rank, rank, r.rank_lower, r.rank_upper))
        if r.torsion_invariants != tors:
            flags.append("torsion %s != %s" % (r.torsion_invariants, tors))
        if r.analytic_rank != rank:
            flags.append("analytic rank %s" % r.analytic_rank)
        if rank and r.rank == rank and not interval:
            reg = regulator(E, [(F(x, z), F(y, z)) for x, y, z in gens])
            if abs(reg - r.regulator) > 1e-8 * reg:
                flags.append("regulator %.9f != table %.9f" % (r.regulator, reg))
            if not r.saturation_proved:
                flags.append("saturation not proved")
        sha = r.sha_analytic
        if sha is None or abs(sha - round(sha)) > 1e-6 or round(sha) < 1 or int(round(sha) ** 0.5 + 0.5) ** 2 != round(sha):
            flags.append("BSD quotient %s" % sha)
        if any("WARNING" in x for x in r.notes):
            flags.append("warning: " + "; ".join(x for x in r.notes if "WARNING" in x))
        n += 1
        undecided += interval
        if flags:
            bad += 1
            print("FAIL %d%s %s: %s" % (N, lab, a, "; ".join(flags)), flush=True)
    print("COUNT %d curves checked, %d disagree, %d with Sha[2] != 0 (rank bounded, not proved), %.0f s"
          % (n, bad, undecided, time.time() - t0))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors.txt"),
                  int(sys.argv[1]) if len(sys.argv) > 1 else None,
                  sys.argv[2] if len(sys.argv) > 2 else None))
