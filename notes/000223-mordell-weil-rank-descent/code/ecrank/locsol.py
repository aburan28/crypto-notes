"""Local solubility of y^2 = g(x) for an integral quartic g over Q_p and R.

The p-adic test is the recursive residue-class search of Birch and
Swinnerton-Dyer ("Notes on elliptic curves I", Lemmas 6 and 7), which decides,
for a class x ≡ x0 (mod p^ν), whether the class surely contains a solution
(Hensel), surely contains none, or must be refined to classes mod p^(ν+1).
Termination is guaranteed by the lemmas (the undecided case needs
v(g(x0)) ≥ 2ν, which cannot persist for a squarefree g).  The point at infinity
(x = ∞) is covered by testing the reversed quartic in the class x ≡ 0 (mod p).
"""
from __future__ import annotations

from .arith import is_padic_square, valuation, legendre


def _val(n: int, p: int) -> int:
    return 10 ** 9 if n == 0 else valuation(n, p)


def _lemma6(g, p, nu, x):
    """Odd p.  +1 soluble, -1 insoluble, 0 undecided for the class x mod p^nu."""
    a, b, c, d, e = g
    gx = (((a * x + b) * x + c) * x + d) * x + e
    if is_padic_square(gx, p):
        return 1
    gdx = ((4 * a * x + 3 * b) * x + 2 * c) * x + d
    lam = _val(gx, p)
    if gdx == 0:
        return 0 if lam >= 2 * nu else -1
    mu = _val(gdx, p)
    if lam - mu >= nu and nu > mu:
        return 1
    if lam >= 2 * nu and mu >= nu:
        return 0
    return -1


def _lemma7(g, p, nu, x):
    """p = 2 version."""
    a, b, c, d, e = g
    gx = (((a * x + b) * x + c) * x + d) * x + e
    if is_padic_square(gx, 2):
        return 1
    gdx = ((4 * a * x + 3 * b) * x + 2 * c) * x + d
    lam = _val(gx, 2)
    odd = gx if gx else 1
    while odd % 2 == 0:
        odd //= 2
    odd4 = odd % 4 == 1
    if gdx == 0:
        if lam >= 2 * nu:
            return 0
        if lam == 2 * nu - 2 and odd4:
            return 0
        return -1
    mu = _val(gdx, 2)
    if lam - mu >= nu and nu > mu:
        return 1
    if nu > mu and lam == mu + nu - 1 and lam % 2 == 0:
        return 1
    if nu > mu and lam == mu + nu - 2 and lam % 2 == 0 and odd4:
        return 1
    if mu >= nu and lam >= 2 * nu:
        return 0
    if mu >= nu and lam == 2 * nu - 2 and odd4:
        return 0
    return -1


def _zp_soluble_class(g, p, x0, nu, depth=0):
    lemma = _lemma7 if p == 2 else _lemma6
    r = lemma(g, p, nu, x0)
    if r == 1:
        return True
    if r == -1:
        return False
    if depth > 200:  # cannot happen for squarefree g; be conservative
        return True
    pnu = p ** nu
    x = x0
    for _ in range(p):
        if _zp_soluble_class(g, p, x, nu + 1, depth + 1):
            return True
        x += pnu
    return False


def zp_soluble(g, p: int, only_multiples_of_p: bool = False) -> bool:
    """Is y^2 = g(x) soluble with x in Z_p (or in p Z_p)?"""
    g = [int(c) for c in g]
    if only_multiples_of_p:
        return _zp_soluble_class(g, p, 0, 1)
    return _zp_soluble_class(g, p, 0, 0)


def qp_soluble(g, p: int) -> bool:
    """Is y^2 = g(x, z) (homogeneous quartic) soluble over Q_p?"""
    a, b, c, d, e = (int(v) for v in g)
    if zp_soluble((a, b, c, d, e), p):
        return True
    # x = 1/t with t in pZ_p : reversed quartic
    return zp_soluble((e, d, c, b, a), p, only_multiples_of_p=True)


def r_soluble(g, roots=None) -> bool:
    """Is y^2 = g(x, z) soluble over R, i.e. does g take a positive value?"""
    a, b, c, d, e = g
    if a > 0 or e > 0:
        return True
    # a <= 0 and e <= 0: positive somewhere iff g has a real root or a=e=0...
    if a == 0 or e == 0:
        return True  # g(1,0)=0 or g(0,1)=0 gives y=0 solutions
    from .quartic import real_root_count
    return real_root_count(g) > 0


def locally_soluble(g, primes) -> tuple[bool, int | None]:
    """Everywhere locally soluble?  Returns (ok, bad_prime or None; 0 means R)."""
    if not r_soluble(g):
        return False, 0
    for p in primes:
        if not qp_soluble(g, p):
            return False, p
    return True, None
