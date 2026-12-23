"""Command line: python -m ecrank "[a1,a2,a3,a4,a6]" [options]"""
import argparse
import json
import sys

from .curve import EllipticCurve
from .rank import mordell_weil


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ecrank", description="rank and generators of an elliptic curve over Q")
    ap.add_argument("curve", help='a-invariants, e.g. "[0,0,1,-1,0]" or "[a4,a6]"')
    ap.add_argument("--search", type=int, nargs="+", default=[100, 400, 1500], help="quartic point search bounds (increasing)")
    ap.add_argument("--saturate", type=int, default=100, help="saturate at all primes up to this bound (at least)")
    ap.add_argument("--no-lseries", action="store_true", help="skip the analytic rank")
    ap.add_argument("--height-search", type=float, default=7.0, help="log-height bound for the exhaustive point search used by the index bound")
    ap.add_argument("--max-cost", type=float, default=1e11,
                    help="skip the descent when the cheapest curve of the isogeny class needs more sieve steps than this (0 = no limit)")
    ap.add_argument("--no-isogenies", action="store_true", help="descend on the curve itself, not on the isogeny class")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    from fractions import Fraction
    a = [Fraction(x.strip()) for x in args.curve.strip("[] ").split(",")]
    if len(a) == 2:
        a = [0, 0, 0] + a
    E = EllipticCurve(a)
    r = mordell_weil(E, search_bounds=tuple(args.search), saturation_bound=args.saturate,
                     lseries=not args.no_lseries, height_search=args.height_search,
                     use_isogenies=not args.no_isogenies, max_descent_cost=args.max_cost or None,
                     verbose=args.verbose)
    if args.json:
        out = {
            "curve": [str(x) for x in E.ainvs], "minimal_model": [str(x) for x in r.Emin.ainvs], "conductor": r.conductor,
            "torsion": r.torsion_invariants, "selmer_rank": r.selmer_rank, "rank_lower": r.rank_lower, "rank_upper": r.rank_upper,
            "rank": r.rank, "rank_status": r.rank_status,
            "generators": [[str(P[0]), str(P[1])] for P in r.generators], "heights": r.heights, "regulator": r.regulator,
            "saturation_proved": r.saturation_proved, "saturation_bound": r.saturation_bound, "index_bound": r.index_bound,
            "root_number": r.root_number, "analytic_rank": r.analytic_rank, "L_value": r.L_value, "real_period": r.real_period,
            "tamagawa": r.tamagawa, "sha_analytic": r.sha_analytic, "notes": r.notes, "timings": r.timings,
        }
        print(json.dumps(out, indent=1))
    else:
        print(r.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
