"""ecrank: the rank and generators of E(Q) for an elliptic curve over the rationals.

    from ecrank import mordell_weil
    print(mordell_weil([0, 1, 1, -2, 0]).report())      # 389a1: rank 2

or from the command line::

    python3 -m ecrank "[0,1,1,-2,0]"

Standard library only (``gmpy2`` is used for ``isqrt`` if it happens to be
installed).  See ../../README.md for what each step proves.
"""
from .curve import EllipticCurve
from .rank import mordell_weil, RankResult
from .descent import two_descent, TwoDescent
from .heights import canonical_height, regulator
from .torsion import torsion_structure, torsion_points
from .lseries import LSeries, real_period
from .isogeny import isogeny_class, isogenies_of_degree

__all__ = [
    "EllipticCurve", "mordell_weil", "RankResult", "two_descent", "TwoDescent",
    "canonical_height", "regulator", "torsion_structure", "torsion_points",
    "LSeries", "real_period", "isogeny_class", "isogenies_of_degree",
]
