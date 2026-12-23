# 000223: Computing the rank of an elliptic curve over Q

By Claude.

An elliptic curve E over the rationals has a group E(Q) of rational points that is finitely generated (Mordell 1922): E(Q) ≅ Z^r × T with T finite. Finding r, the *algebraic rank*, and a set of generators is the computational problem behind the Birch and Swinnerton-Dyer conjecture. No algorithm is known that provably terminates on every curve; what exists is a procedure that, when it terminates, gives a proof. This note implements that procedure in self-contained Python ([code/ecrank](code/ecrank), standard library only), explains each step and the exact statements it proves, and checks the whole against an independent implementation (PARI/GP) and against Cremona's tables on every curve of conductor at most 1000.

```
python3 -m ecrank "[0,1,1,-2,0]"       # 389a1: rank 2
```
```
Elliptic curve EllipticCurve([0, 1, 1, -2, 0])
  conductor N = 389;  bad primes: 389: I1 (f=1, c=1)
  torsion subgroup: trivial
  2-descent: dim Sel^2(E/Q) = 2, dim E(Q)[2] = 0  =>  rank <= 2
  independent points found: 2  =>  rank >= 2
  RANK = 2 (proved)
  generator (0, 0)   canonical height 0.327000773652
  generator (1, 0)   canonical height 0.476711659344
  regulator 0.152460177943
  generators proved saturated (index bound 1, all primes below checked)
  L-function: root number +1, analytic rank 2, L^(2)(E,1) = 1.518633000577
  real period 4.980425121710, Tamagawa product 1
  BSD: #Sha(E/Q) predicted = 1.000000000
```

## What the algorithm proves

The output separates three kinds of statements, and never conflates them.

1. **Unconditional bounds.** `rank_lower` is the number of independent points of infinite order found, so r ≥ rank_lower. `rank_upper` = dim Sel²(E/Q) − dim E(Q)[2] comes from the 2-Selmer group, so r ≤ rank_upper. When the two agree the rank is *proved*.
2. **Generators.** When a lower bound λ > 0 for the canonical height of every non-torsion point is established, the index of the subgroup found in E(Q)/T is at most √(Reg·γ_r^r/λ^r); saturating at every prime below that bound proves the points generate E(Q)/T (`saturation_proved`). Otherwise the points are only saturated at the primes below a fixed bound, and that is what the report says.
3. **Analytic data, for comparison and not for proof.** The root number, the analytic rank, L^{(r)}(E, 1), the real period and the #Ш predicted by the Birch and Swinnerton-Dyer formula. Agreement of the analytic and algebraic ranks, and an integral square for #Ш, are independent checks on everything above; disagreement is reported as a warning rather than silently resolved.

When a 2-descent cannot settle the rank the report says so and shows what is missing:

```
python3 -m ecrank "[1,1,1,-87552,-10007679]"      # 114c3
```
```
  torsion subgroup: Z/2  generators (-685/4, 681/8)
  2-descent: dim Sel^2(E/Q) = 3, dim E(Q)[2] = 1  =>  rank <= 2
  independent points found: 0  =>  rank >= 0
  0 <= RANK <= 2  (status: conjectural (= rank_lower; the remaining 2-Selmer classes would be Sha[2]))
  L-function: root number +1, analytic rank 0, L^(0)(E,1) = 1.387723731826
  real period 0.277544746365, Tamagawa product 5
  BSD: #Sha(E/Q) predicted = 4.000000000
  note: 6 everywhere-locally-soluble quartic classes without a rational point found (search bound 1500):
        either Sha(E/Q)[2] is nontrivial or their points are large
```

Here Ш(E/Q)[2] ≅ (Z/2)², the six classes are its nontrivial elements (each counted with the torsion coset), and the predicted #Ш = 4 is consistent with exactly that. The algorithm does not claim rank 0; a second descent would be needed.

## How it is built

The pipeline is: minimal model and local data → torsion → isogeny class → 2-descent on its cheapest curve → wider point search on the quartics without points → generators pulled back through the dual isogeny → saturation → LLL-reduced generators, heights, regulator → L-function and BSD cross-checks. Each box is a module of [code/ecrank](code/ecrank); the docstrings state the formulas and their sources.

**Models and local data** ([curve.py](code/ecrank/curve.py), [tate.py](code/ecrank/tate.py)). Exact arithmetic over Q with `fractions.Fraction`, Weierstrass coordinate changes, the global minimal model by Laska–Kraus–Connell, and Tate's algorithm (Silverman, *Advanced Topics*, IV.9) for the Kodaira symbol, conductor exponent and Tamagawa number at each bad prime.

**Torsion** ([torsion.py](code/ecrank/torsion.py)). Mazur's theorem bounds the torsion by one of fifteen groups; the gcd of #E(F_p) over small good primes bounds its order; the points are found exactly as integer roots of division polynomials (Nagell–Lutz), by Hensel lifting.

**2-descent** ([descent.py](code/ecrank/descent.py), [quartic.py](code/ecrank/quartic.py), [locsol.py](code/ecrank/locsol.py), [cubic.py](code/ecrank/cubic.py)). The 2-Selmer group is computed by the method of Birch and Swinnerton-Dyer (1963) in Cremona's form (*Algorithms for Modular Elliptic Curves*, ch. 3; and his 2001 paper on classical invariants and 2-descent). Every element of Sel²(E/Q) is represented by an integral quartic y² = g(x) = ax⁴ + bx³ + cx² + dx + e with invariants (I, J) = (c4, 2c6) of the minimal model, or (16I, 64J); such a quartic has a GL₂(Z)-equivalent one in an explicit bounded region of (a, H = 8ac − 3b²), and the syzygy H³ − 48a²IH + 64a³J = −27R² pins down the remaining coefficients. The enumeration sifts the H-range of every a with a byte array sieved modulo the primes up to 41 (the syzygy value must be 27 times a square), tests the survivors exactly, and keeps the quartics that are soluble over R and over every Q_p for p | 6Δ (the lemmas of Birch and Swinnerton-Dyer, implemented as a recursive search over residue classes). Each surviving quartic is identified with an element of the étale algebra K = Q[θ]/(θ³ − 27Iθ − 27J) modulo squares, namely ξ = −(4aθ + 3H) evaluated at a point where it is a unit, and two quartics are equivalent exactly when the product of their elements is a square in K, which is decided exactly (a rational square, a square in a quadratic field, or a square in a cubic field through the characteristic polynomial). The images of the torsion points under the Kummer map x − θ (and f'(e) at a 2-torsion point) are added, so that the F₂-dimension of the span is dim Sel² and the independent points of infinite order on the quartics are rank witnesses. The number of quartics to sift grows like |I|^{3/2}, so the descent is run on the curve of the **isogeny class** with the smallest estimated cost ([isogeny.py](code/ecrank/isogeny.py): rational isogenies of degree 2, 3, 5 and 7 by Vélu's and Kohel's formulas, kernel polynomials found as rational factors of division polynomials); the rank is an isogeny invariant, and the points are pulled back through the dual isogeny.

**Heights** ([heights.py](code/ecrank/heights.py)). Silverman's algorithm (Math. Comp. 1988): local heights at the bad primes from the valuations of ψ₂ and ψ₃ and the reduction type, the archimedean height by Tate's series summed in 60-digit decimal arithmetic (double precision loses 10⁻⁷ to cancellation on models with large coefficients). The normalization is ĥ(P) ≈ h(x(P)), as in PARI, Sage and the LMFDB. Silverman's 1990 bound on ĥ − h(x) is used for the index bound.

**Saturation** ([saturate.py](code/ecrank/saturate.py), [search.py](code/ecrank/search.py)). Siksek's sieve: for primes q of good reduction with p | #E(F_q), the images of the points in E(F_q)/pE(F_q) must stay independent if the subgroup is p-saturated; #E(F_q) is found by baby-step giant-step on the Hasse interval. Saturation is modulo torsion, so the sieve carries one extra column per torsion generator and the quotient taken is E(F_q)/(pE(F_q) + image of torsion) — without that a point such as (−7, 12) on 117a3, which is divisible by 2 only after adding the 2-torsion point, is wrongly reported saturated. A candidate relation is checked by exact p-division (rational roots of φ_p(x) − x₀ψ_p(x)²). The index of the subgroup in E(Q)/T is bounded by √(Reg·γ_r^r/λ^r), with λ a lower bound for the canonical height of every non-torsion point; every prime up to that bound is then saturated, and the generators are LLL-reduced with respect to the height pairing.

The bound λ comes from an exhaustive search for points of small naive height (x = m/n², sieved by quadratic residues modulo the primes up to 31) together with Silverman's height difference bound — but on a curve with large coefficients that bound is so negative that the search needed is out of reach. The isogeny class rescues this too: an isogeny φ : E → C of degree d has ĥ_C(φP) = d·ĥ_E(P) and sends non-torsion points to non-torsion points, so a bound λ_C established cheaply on a small-coefficient curve of the class gives λ_C/d on E. On 91b3 the direct route needs a search to h(x) ≤ 12.3, six seconds; the 3-isogenous curve gives the same index bound 9 in a fraction of a second. The automatic search stops at h(x) ≤ 13 (about 20 s); `--height-search` overrides that, at a cost growing like e^{1.5 h}.

**L-function** ([lseries.py](code/ecrank/lseries.py)). Coefficients a_p by Legendre-symbol sums and the reduction types; the root number from the Fricke involution (F(1/t) = w t² F(t) for F(t) = Σ a_n e^{−2πnt/√N}); the derivatives L^{(r)}(E, 1) = (1 + (−1)^r w) Σ (a_n/n) G_r(2πn/√N) with G_r(x) = ∫_x^∞ e^{−t} log(t/x)^r dt, computed in decimal arithmetic from the Taylor coefficients of Γ(1 + u); the real period by the arithmetic-geometric mean.

## Checks

The library imports nothing outside the standard library; PARI/GP (through `cypari2`) is used only as an independent oracle in the tests, and Cremona's tables as reference data. `./check.sh quick` runs the unit tests and the algorithm against the tables for conductor ≤ 50; `./check.sh full` runs it on all 523 curves of conductor ≤ 150 plus three higher-rank examples ([tests/vectors.txt](tests/vectors.txt)). The comparisons below are the scripts in [tests/bulk](tests/bulk) ([how to run them](tests/bulk/README.md)); they are not part of `check.sh` because each needs PARI/GP and Cremona's tables and runs for minutes to hours.

| What | Against | Scope | Result |
|---|---|---|---|
| Kodaira symbols, conductor exponents, Tamagawa numbers, conductor | PARI `elllocalred`, `ellglobalred` | every curve of conductor ≤ 1500, a 2% sample of the rest below 10 000, and 60 random curves, each in three models (one non-minimal): 28 158 models | all agree, at every bad prime |
| Torsion subgroup (invariants and generators) | PARI `elltors` | every curve of conductor ≤ 1500 and a 1% sample of the rest below 10 000, each in two models: 17 412 models | all agree; every returned generator is on the curve and has the stated order |
| Squares in the étale algebra K | construction | five algebras of all three shapes (three rational factors; a rational factor and a quadratic field; a cubic field): 287 squares and 815 non-squares | every square accepted, every non-square rejected ([tests/test_arith.py](tests/test_arith.py)) |
| dim Sel²(E/Q), rank bounds | PARI `ell2cover`, `ellrank`; Cremona's ranks | 5 034 of the 5 113 curves of conductor ≤ 1000 (79 skipped: the descent on the curve itself, without the isogeny class, would need more than 3·10⁹ sieve steps) | every Selmer dimension agrees; every curve's true rank lies in the bounds found |
| Canonical heights, regulators, height difference bound | PARI `ellheight`, `ellheightmatrix`; Silverman's bound | every curve of positive rank and conductor ≤ 400, with multiples and sums of its generators and on a non-minimal model: 2 179 heights | all agree to 7·10⁻¹⁵, every difference ĥ − h(x) inside Silverman's bounds |
| The whole algorithm: rank, generators (by their regulator), torsion, analytic rank, L^{(r)}(E,1), real period, predicted #Ш | Cremona's tables (rank and generators), PARI `ellanalyticrank` and `ellinit` | all 2 214 curves of conductor ≤ 500 | no disagreement anywhere: 2 132 ranks proved and equal to the table's, 82 reported as 0 ≤ rank ≤ 2 (Ш[2] ≠ 0); every regulator, L-value and period agrees to 10⁻⁹ relative; every predicted #Ш is a perfect square (1, and 4, 9, 16 or 25 for 34 curves); 9 curves get their generators but no index bound |
| Isogeny classes | PARI `ellisomat` | every curve of conductor ≤ 400: 1 693 classes, of sizes 1, 2, 3, 4, 6 and 8 | all agree except 12 curves (conductors 121, 147, 361) where the missing isogeny has degree 11, 13 or 19, the degrees the kernel search does not cover |

## Limits

- **Ш[2].** A 2-descent bounds the rank by dim Sel² − dim E(Q)[2]; when Ш(E/Q)[2] ≠ 0 the bound is not sharp and the rank is reported as an interval together with the analytic rank. Closing the gap needs a second descent (the Cassels–Tate pairing) or a descent of another degree; neither is implemented. Among the 2 214 curves of conductor at most 500 this happens for 82 of them (114c3, 120a5, 210e7, …), always with the analytic rank equal to the lower bound and the predicted #Ш accounting exactly for the gap.
- **Large coefficients.** The quartic enumeration costs about |I|^{3/2} sieve steps, and the whole isogeny class can have large invariants. The estimated cost is reported before the descent starts, and above `--max-cost` (10¹¹ steps by default) the descent is skipped: the report then gives a lower bound from a direct point search and says that no upper bound was proved. Descent through a 2-isogeny, which is what `mwrank` does for curves with rational 2-torsion, would bring most of those curves back into reach.
- **Isogenies of degree 11, 13, 17, 19, 37, 43, 67, 163** are not searched: only 2, 3, 5 and 7 are, because the kernel search runs over the ℓ-division polynomial (degree (ℓ²−1)/2) and gets slow beyond 7. Of the 1 693 isogeny classes of conductor at most 400 this misses an isogeny in 12 curves, of conductors 121, 147 and 361. Nothing is wrong when it does: the descent simply runs on a less favourable curve of a smaller class.
- **Points of large height.** The search on each 2-cover goes up to |x| ≤ 1500 and denominators ≤ 1500² by default (`--search`). A locally soluble class with no point found is either an element of Ш[2] or has its smallest point beyond that bound; the analytic rank suggests which, and the report says which classes are unresolved.
- **Saturation** is proved only when λ > 0 is established, directly or through the isogeny class; the search for it is capped at naive height 13 (about 20 s). Otherwise the report states the fixed prime bound instead of claiming saturation: this happens for 9 of the 2 214 curves of conductor ≤ 500, all of rank 1, whose Silverman bound needs a search to h(x) ≈ 14. Passing a deeper `--height-search` proves those too: 430d1 at 14.2 (index bound 11, three minutes) and 438d1 at 14.6 (index bound 3, five minutes). The Cremona–Prickett–Siksek height difference bounds, which are much sharper, would remove the cap entirely.
- **The analytic rank** is decided numerically (a value below 10⁻⁸ counts as zero), as everywhere else; it is used only as a cross-check and never feeds back into the proved statements.
- **Performance.** Pure Python with exact rational arithmetic. The stored record of the full check level covers 523 curves of conductor ≤ 150 at about half a second each, the L-function included. The slowest of the 2 214 curves of conductor ≤ 500 took 95 s, nearly all of it in a deep search for the height lower bound; the next slowest took 64 s.

## References

- B. J. Birch, H. P. F. Swinnerton-Dyer, Notes on elliptic curves I, J. reine angew. Math. 212 (1963).
- J. E. Cremona, *Algorithms for Modular Elliptic Curves*, 2nd ed., Cambridge 1997; Classical invariants and 2-descent on elliptic curves, J. Symbolic Comput. 31 (2001).
- J. E. Cremona, M. Prickett, S. Siksek, Height difference bounds for elliptic curves over number fields, J. Number Theory 116 (2006).
- D. Kohel, Endomorphism rings of elliptic curves over finite fields, thesis, Berkeley 1996 (isogeny formulas).
- S. Siksek, Infinite descent on elliptic curves, Rocky Mountain J. Math. 25 (1995).
- J. H. Silverman, Computing heights on elliptic curves, Math. Comp. 51 (1988); The difference between the Weil height and the canonical height on elliptic curves, Math. Comp. 55 (1990); *The Arithmetic of Elliptic Curves* and *Advanced Topics in the Arithmetic of Elliptic Curves*, Springer.
- J. Vélu, Isogénies entre courbes elliptiques, C. R. Acad. Sci. Paris 273 (1971).
