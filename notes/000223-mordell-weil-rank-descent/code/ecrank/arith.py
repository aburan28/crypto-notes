"""Integer arithmetic helpers: squares, valuations, factoring, modular roots,
Hensel lifting and exact rational roots of integer polynomials.

Everything here is exact (Python integers / fractions).  Nothing depends on a
third-party library; ``gmpy2`` is used for ``isqrt`` when present only because
it is faster on very large integers.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, isqrt
import random

try:  # optional accelerator, same semantics
    import gmpy2 as _g

    def _isqrt(n):
        return int(_g.isqrt(n))
except Exception:  # pragma: no cover
    _isqrt = isqrt


def is_square(n: int) -> bool:
    """True iff n is the square of an integer (n >= 0)."""
    if n < 0:
        return False
    if n & 15 not in (0, 1, 4, 9):
        return False
    r = _isqrt(n)
    return r * r == n


def sqrt_exact(n: int) -> int | None:
    if n < 0:
        return None
    r = _isqrt(n)
    return r if r * r == n else None


def valuation(n: int, p: int) -> int:
    """p-adic valuation of a nonzero integer (ValueError for 0)."""
    if n == 0:
        raise ValueError("valuation of 0")
    n = abs(n)
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def val_frac(q: Fraction, p: int) -> int:
    if q == 0:
        raise ValueError("valuation of 0")
    return valuation(q.numerator, p) - valuation(q.denominator, p)


def sign(n) -> int:
    return (n > 0) - (n < 0)


# ---------------------------------------------------------------------------
# primality and factoring (deterministic Miller-Rabin for < 3.3e24, probable
# beyond that; Pollard-Brent rho with trial division first)

_SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    bases = _SMALL_PRIMES if n < 3317044064679887385961981 else _SMALL_PRIMES + [
        random.randrange(2, n - 1) for _ in range(8)]
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n: int) -> int:
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    rnd = random.Random(n)
    while True:
        y, c, m = rnd.randrange(1, n), rnd.randrange(1, n), 128
        g = r = q = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = gcd(q, n)
                k += m
            r *= 2
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
        if g != n:
            return g


def factor(n: int, trial_bound: int = 10000) -> dict[int, int]:
    """Prime factorisation of |n| (n != 0) as {p: e}."""
    if n == 0:
        raise ValueError("factor(0)")
    n = abs(n)
    out: dict[int, int] = {}
    for p in (2, 3, 5):
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    f = 7
    steps = (4, 2, 4, 2, 4, 6, 2, 6)
    i = 0
    while f <= trial_bound and f * f <= n:
        while n % f == 0:
            out[f] = out.get(f, 0) + 1
            n //= f
        f += steps[i]
        i = (i + 1) % 8
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            out[m] = out.get(m, 0) + 1
            continue
        r = sqrt_exact(m)
        if r is not None:
            stack += [r, r]
            continue
        d = _pollard_brent(m)
        stack += [d, m // d]
    return dict(sorted(out.items()))


def squarefree_part(n: int) -> int:
    """Signed squarefree kernel: n = squarefree_part(n) * square."""
    if n == 0:
        return 0
    s = sign(n)
    for p, e in factor(n).items():
        if e % 2:
            s *= p
    return s


def primes_upto(n: int) -> list[int]:
    if n < 2:
        return []
    sieve = bytearray([1]) * (n + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, isqrt(n) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(range(i * i, n + 1, i)))
    return [i for i, b in enumerate(sieve) if b]


# ---------------------------------------------------------------------------
# modular arithmetic

def legendre(a: int, p: int) -> int:
    """Legendre symbol (a/p) for an odd prime p, in {-1, 0, 1}."""
    a %= p
    if a == 0:
        return 0
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1


def kronecker(a: int, n: int) -> int:
    """Kronecker symbol (a/n) for any integer n."""
    if n == 0:
        return 1 if abs(a) == 1 else 0
    res = 1
    if n < 0:
        n = -n
        if a < 0:
            res = -res
    while n % 2 == 0:
        n //= 2
        if a % 2 == 0:
            return 0
        if a % 8 in (3, 5):
            res = -res
    a %= n
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                res = -res
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


def sqrt_mod_prime(a: int, p: int) -> int | None:
    """A square root of a modulo the prime p (Tonelli-Shanks), or None."""
    a %= p
    if p == 2 or a == 0:
        return a
    if legendre(a, p) != 1:
        return None
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while legendre(z, p) != -1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


def crt(residues, moduli) -> tuple[int, int]:
    """Chinese remainder theorem for pairwise coprime moduli -> (x, M)."""
    x, M = 0, 1
    for r, m in zip(residues, moduli):
        t = ((r - x) * pow(M, -1, m)) % m
        x += M * t
        M *= m
    return x % M, M


def is_padic_square(a: int, p: int) -> bool:
    """True iff the integer a is a square in Q_p (0 counts as a square)."""
    if a == 0:
        return True
    v = valuation(a, p)
    if v % 2:
        return False
    a //= p ** v
    if p == 2:
        return a % 8 == 1
    return legendre(a, p) == 1


# ---------------------------------------------------------------------------
# polynomial roots over Z and Q (exact)

def poly_eval(coeffs, x):
    """Horner evaluation; coeffs[i] is the coefficient of x**i."""
    r = 0
    for c in reversed(coeffs):
        r = r * x + c
    return r


def poly_eval_mod(coeffs, x, m):
    r = 0
    for c in reversed(coeffs):
        r = (r * x + c) % m
    return r


def poly_deriv(coeffs):
    return [i * c for i, c in enumerate(coeffs)][1:]


def _roots_mod_p(coeffs, p):
    return [x for x in range(p) if poly_eval(coeffs, x) % p == 0]


def integer_roots(coeffs) -> list[int]:
    """All integer roots of a nonzero integer polynomial (with multiplicity 1).

    Method: Cauchy bound on |root|, then Hensel lifting of simple roots modulo a
    prime p that does not divide the discriminant-like quantity
    gcd(f, f') mod p, followed by exact verification.  Repeated roots are
    removed first by dividing by gcd(f, f').
    """
    coeffs = [int(c) for c in coeffs]
    while coeffs and coeffs[-1] == 0:
        coeffs.pop()
    if not coeffs:
        raise ValueError("zero polynomial")
    # strip factors of x
    roots = set()
    while coeffs[0] == 0:
        roots.add(0)
        coeffs = coeffs[1:]
    if len(coeffs) == 1:
        return sorted(roots)
    if len(coeffs) == 2:
        a0, a1 = coeffs
        if a0 % a1 == 0:
            roots.add(-a0 // a1)
        return sorted(roots)
    n = len(coeffs) - 1
    an = coeffs[-1]
    bound = 1 + max(abs(c) for c in coeffs[:-1]) // abs(an) + 1
    deriv = poly_deriv(coeffs)
    # choose a prime p with all roots mod p simple; a polynomial with a repeated
    # rational root never has one, so after a few failures take the squarefree part
    p = 1009
    tries = 0
    while True:
        p = _next_prime(p)
        if an % p == 0:
            continue
        rs = _roots_mod_p(coeffs, p)
        if all(poly_eval(deriv, r) % p for r in rs):
            break
        tries += 1
        if tries == 12:
            coeffs = _squarefree_int(coeffs)
            return sorted(roots | set(integer_roots(coeffs)))
    # Hensel lift each root until p^k > 2*bound
    pk = p
    lifted = rs
    while pk <= 2 * bound:
        m = pk * p
        new = []
        for r in lifted:
            fr = poly_eval_mod(coeffs, r, m)
            dr = poly_eval_mod(deriv, r, m)
            new.append((r - fr * pow(dr, -1, m)) % m)
        lifted = new
        pk = m
    for r in lifted:
        if r > pk // 2:
            r -= pk
        if abs(r) <= bound and poly_eval(coeffs, r) == 0:
            roots.add(r)
    return sorted(roots)


def _next_prime(n: int) -> int:
    n += 1
    while not is_prime(n):
        n += 1
    return n


def _squarefree_int(coeffs):
    """Primitive squarefree part f/gcd(f,f') of an integer polynomial."""
    from .poly import gcd_q, div_q, primitive
    f = [Fraction(c) for c in coeffs]
    g = gcd_q(f, poly_deriv(f))
    if len(g) > 1:
        f = div_q(f, g)[0]
    return primitive(f)


def rational_roots(coeffs) -> list[Fraction]:
    """All rational roots of a nonzero polynomial with rational coefficients."""
    from .poly import primitive
    coeffs = primitive([Fraction(c) for c in coeffs])
    while coeffs and coeffs[-1] == 0:
        coeffs.pop()
    roots: set[Fraction] = set()
    while coeffs[0] == 0:
        roots.add(Fraction(0))
        coeffs = coeffs[1:]
    if len(coeffs) <= 1:
        return sorted(roots)
    an = coeffs[-1]
    n = len(coeffs) - 1
    # x = y/an:  an^(n-1) f(y/an) is monic in y with integer coefficients
    g = [Fraction(c) * Fraction(an) ** (n - 1 - i) for i, c in enumerate(coeffs)]
    assert all(c.denominator == 1 for c in g)
    g = [c.numerator for c in g]
    for y in integer_roots(g):
        roots.add(Fraction(y, an))
    return sorted(roots)
