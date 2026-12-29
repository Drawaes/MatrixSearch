# Witt-jet lifting, Kuranishi-obstructed tangent spaces, projective gauge height, and fractional Puiseux degenerations

This document states and proves **three exact algebraic results** underlying the Witt-jet rational lifting, projective height canonicalization, cross-prime `WeightedSamples` structural transfer, and decoupled fractional-exponent Puiseux degeneration search in `MatrixSearch` (inspired in part by the Witt-jet, height-bound, and real-power formalizations in [`constantterm/gln`](https://github.com/constantterm/gln)):

1. **Theorem 1 (First-order completeness of `mod 2` to `mod 4` lifting, Kuranishi-obstructed tangent excess on $\mathrm{Strassen}^{\otimes 2}$, and multi-scale transposed Witt-jet carry selection):** Because $P(\theta)$ is trilinear, its Hasse–Schmidt / Witt-jet Taylor expansion over $\mathbb{Z}$ has **integer** divided powers with no $1/2$ or $1/6$ denominators, so `mod 2` to `mod 4` (and `mod p` to `mod p^2`) liftability is **strictly first-order linear**; second-order derivatives add zero exclusion information to existing `mod 4` obstruction checks. Conversely, at `mod p^2` to `mod p^3` (and `mod 2^k` to `mod 2^{k+1}` for $k \ge 3$), choosing $\kappa \in \ker_{\mathbb{F}_ p} J(x_0)$ is governed by a coupled **Witt-vector arithmetic carry + quadratic Kuranishi system**, while naive `free = 0` Hensel lifting crashes whenever a rational decomposition lies on a Kuranishi-obstructed locus such as $\mathrm{Strassen}^{\otimes 2}$ (with $\dim \ker J = 251 = 143\text{ gauge} + 108\text{ Kuranishi-obstructed directions}$) or has fractional free moduli parameters.
2. **Theorem 2 (Exact $\Delta P \equiv 0$ 2-torus projective height canonicalization and `WeightedSamples` cross-prime transfer):** Per-product $(\mathbb{F}_ p^\times)^2$ rescaling $(s_0 L_t^{(0)}) \otimes (s_1 L_t^{(1)}) \otimes ((s_0 s_1)^{-1} L_t^{(2)}) = L_t^{(0)} \otimes L_t^{(1)} \otimes L_t^{(2)}$ preserves all $4,096$ tensor entries and all $216$ local $\langle 2, 2, 2 \rangle$ conciseness invariants identically while removing arbitrary modular scale inflation; normalizing all three legs projectively and reconstructing the single scalar weight $\gamma_t = (s_0 s_1 s_2)^{-1} \equiv a_t / b_t \pmod p$ reconstructs gauge-scrambled rational dyadic formulas across primes in one step.
3. **Theorem 3 (Decoupled fractional-exponent Puiseux jet interpolation for border degenerations):** Coupling the uniformizer exponent $\gamma = 1/w$, carrier pole clearance $\varepsilon^w$, and polynomial interpolation degree $w$ to a single integer $w \in \{1, 2, 3\}$ aliases fractional subleading Puiseux terms $O(t^{(w+1)/2})$ into the leading border equations at $\varepsilon = 0$, whereas decoupling $(u = r^{\gamma},\, w_{\mathrm{pole}},\, d_{\mathrm{jet}} \ge w_{\mathrm{pole}})$ followed by truncation modulo $u^{w_{\mathrm{pole}}+1}$ recovers exact rational border certificates.

---

## 1. Hasse–Schmidt Witt jets, `mod 4` linearity, and Kuranishi-obstructed lifting

Let $P : \mathbb{Z}^{48R} \to \mathbb{Z}^{4096}$ denote the trilinear evaluation map

$$
P(x) = \sum_{t=1}^{R} x_{t, 0} \otimes x_{t, 1} \otimes x_{t, 2}, \qquad x_{t, a} \in \mathbb{Z}^{16},
$$

with integer $4096 \times 48R$ Jacobian matrix $J_{\mathbb{Z}}(x) = \mathrm{d}P_x$, integer quadratic Hasse–Schmidt divided second jet

$$
Q_{\mathbb{Z}, x}(h) = \sum_{t=1}^{R} \bigl(h_{t, 0} \otimes h_{t, 1} \otimes x_{t, 2} + h_{t, 0} \otimes x_{t, 1} \otimes h_{t, 2} + x_{t, 0} \otimes h_{t, 1} \otimes h_{t, 2}\bigr),
$$

polarized symmetric bilinear map $B_{\mathbb{Z}, x}(h, \kappa) = Q_{\mathbb{Z}, x}(h + \kappa) - Q_{\mathbb{Z}, x}(h) - Q_{\mathbb{Z}, x}(\kappa)$, and cubic map $C_{\mathbb{Z}}(h) = \sum_{t=1}^{R} h_{t, 0} \otimes h_{t, 1} \otimes h_{t, 2}$.

**Theorem 1 (Exact `mod p^2` linearity, `Strassen^2` Kuranishi excess, and transposed Witt-jet carry repair).** Let $p \ge 2$ be prime and $x_0 \in \mathbb{Z}^{48R}$ satisfy $P(x_0) \equiv T_4 \pmod p$.

1. **Exact first-order completeness of `mod p` to `mod p^2` (including `mod 2` to `mod 4`):** For every $h \in \mathbb{Z}^{48R}$,

$$
P(x_0 + p\,h) = P(x_0) + p\,J_{\mathbb{Z}}(x_0)\,h + p^2\,Q_{\mathbb{Z}, x_0}(h) + p^3\,C_{\mathbb{Z}}(h) \equiv P(x_0) + p\,J_{\mathbb{Z}}(x_0)\,h \pmod{p^2}.
$$

   In particular, for $p = 2$, $x_0$ lifts to a solution of $P(x_1) \equiv T_4 \pmod 4$ if and only if $\frac{1}{2}(T_4 - P(x_0)) \bmod 2 \in \mathrm{im}_ {\mathbb{F}_ 2} J(x_0)$. Second-order Hasse–Schmidt jets vanish identically modulo $4$ and add **no** exclusion power beyond first-order `mod 4` linear obstruction analysis.
2. **Transposed Witt-jet carry + quadratic Kuranishi equation at higher powers:** Suppose $x_{\mathrm{next}} \in \mathbb{Z}^{48R}$ satisfies $x_{\mathrm{next}} \equiv x_0 \pmod p$ and $P(x_{\mathrm{next}}) \equiv T_4 \pmod{m p}$ where $m = p^k$ $(k \ge 1)$, with scaled next-order residual $C_{k+1} = \frac{1}{m p}(T_4 - P(x_{\mathrm{next}})) \bmod p$. For any kernel vector $\kappa \in \ker_{\mathbb{F}_ p} J(x_0)$ and any left-null cokernel witness $w \in \ker_{\mathbb{F}_ p} J(x_0)^{\mathsf{T}}$, the integer transposed gradient $J_{\mathbb{Z}}(x_{\mathrm{next}})^{\mathsf{T}} w \in \mathbb{Z}^{48R}$ is divisible entrywise by $p$, and:
   - For $k = 1$ $(m = p,\; m p^2 = p^3)$:

$$
w^{\mathsf{T}}\!\left(\frac{P(x_{\mathrm{next}} + p\,\kappa) - P(x_{\mathrm{next}})}{p^2}\right) \equiv \left(\frac{J_{\mathbb{Z}}(x_{\mathrm{next}})^{\mathsf{T}} w}{p}\right)^{\mathsf{T}} \kappa + w^{\mathsf{T}} Q_{\mathbb{Z}, x_0}(\kappa) \pmod p,
$$

     where $Q_{\mathbb{Z}, x_0}(\kappa) = 0$ identically on each single-axis kernel subspace $\mathcal{K}_ a = \{\kappa \in \ker_{\mathbb{F}_ p} J(x_0) : \mathrm{supp}(\kappa) \subseteq \text{mode } a\}$.
   - For every $k \ge 2$ $(m = p^k \ge p^2,\text{ including } p = 2,\; m \ge 4)$: $m^2 = p^{2k} \equiv 0 \pmod{m p^2}$, so $x_{\mathrm{next}} + m\,\kappa$ lifts modulo $m p^2 = p^{k+2}$ only if $\kappa \in \ker_{\mathbb{F}_ p} J(x_0)$ satisfies the **purely linear** transposed Witt-carry system

$$
\left(\frac{J_{\mathbb{Z}}(x_{\mathrm{next}})^{\mathsf{T}} w}{p}\right)^{\mathsf{T}} \kappa \equiv w^{\mathsf{T}} C_{k+1} \pmod p \qquad \forall\, w \in \ker_{\mathbb{F}_ p} J(x_0)^{\mathsf{T}}.
$$

3. **Kuranishi-obstructed tangent excess of $\mathrm{Strassen}^{\otimes 2}$ ($108$ obstructed directions):** Let $S_2^{\otimes 2} \in \{-1, 0, 1\}^{48 \times 49}$ denote the $49$-product tensor square of Strassen's $\langle 2, 2, 2 \rangle$ decomposition of $T_4$. Over $\mathbb{Q}$ and over $\mathbb{F}_ p$ for every $p \in \{3, 5, 7, 11, 13, 101\}$:

$$
\mathrm{rk}\, J\bigl(S_2^{\otimes 2}\bigr) = 2,101, \qquad \dim \ker J\bigl(S_2^{\otimes 2}\bigr) = 2,352 - 2,101 = 251,
$$

   whereas the infinitesimal gauge Lie algebra $\mathfrak{g} = \mathrm{Lie}\bigl(\mathrm{PGL}_ 4^3 \times (\mathbb{G}_ m^2)^{49}\bigr) \cdot S_2^{\otimes 2} \subseteq \ker J(S_2^{\otimes 2})$ has exact dimension

$$
\dim \mathfrak{g} = 3 \times 15 + 2 \times 49 = 143, \qquad \dim\bigl(\ker J(S_2^{\otimes 2}) / \mathfrak{g}\bigr) = 251 - 143 = 108.
$$

   Consequently, setting an unaligned coordinate pivot complement of $\ker_{\mathbb{F}_ p} J(x_0)$ to zero during `mod p` to `mod p^2` lifting steps off the smooth $143$-dimensional gauge orbit into the $108$-dimensional Kuranishi-obstructed space and fails at `mod p^3` across generic $(\mathbb{F}_ p^\times)^{98} \times \mathrm{SL}_ 4(\mathbb{F}_ p)^3$ gauge representatives, whereas `WeightedSamples` projective normalization paired with depth-1 rational digit continuation keeps iterates on the rational gauge leaf.

*Proof.* (1) Expanding $\bigotimes_{a=0}^{2} (x_{0, t, a} + p\,h_{t, a})$ term-by-term over $\mathbb{Z}$ yields $P(x_0) + p\,J_{\mathbb{Z}}(x_0)\,h + p^2\,Q_{\mathbb{Z}, x_0}(h) + p^3\,C_{\mathbb{Z}}(h)$ with all coefficients in $\mathbb{Z}$. Both $p^2 Q_{\mathbb{Z}, x_0}(h)$ and $p^3 C_{\mathbb{Z}}(h)$ lie in $p^2 \mathbb{Z}^{4096}$.

(2) Because $x_{\mathrm{next}} \equiv x_0 \pmod p$ and $w^{\mathsf{T}} J_{\mathbb{Z}}(x_0) \equiv 0 \pmod p$, we have $J_{\mathbb{Z}}(x_{\mathrm{next}})^{\mathsf{T}} w \equiv J_{\mathbb{Z}}(x_0)^{\mathsf{T}} w \equiv 0 \pmod p$ in every coordinate, so $p^{-1} J_{\mathbb{Z}}(x_{\mathrm{next}})^{\mathsf{T}} w \in \mathbb{Z}^{48R}$ is well-defined and satisfies $w^{\mathsf{T}} (p^{-1} J_{\mathbb{Z}}(x_{\mathrm{next}})\,\kappa) = (p^{-1} J_{\mathbb{Z}}(x_{\mathrm{next}})^{\mathsf{T}} w)^{\mathsf{T}} \kappa$. Replacing $x_0$ by $x_{\mathrm{next}}$ and $p$ by $m = p^k$ in (1) gives $P(x_{\mathrm{next}} + m\,\kappa) - P(x_{\mathrm{next}}) = m\,J_{\mathbb{Z}}(x_{\mathrm{next}})\,\kappa + m^2\,Q_{\mathbb{Z}, x_{\mathrm{next}}}(\kappa) + m^3\,C_{\mathbb{Z}}(\kappa)$. Dividing by $m p = p^{k+1}$ modulo $p$ leaves $p^{-1} J_{\mathbb{Z}}(x_{\mathrm{next}})\,\kappa + Q_{\mathbb{Z}, x_0}(\kappa)$ when $k = 1$ (where $Q_{\mathbb{Z}, x_0}(\kappa) = 0$ if $\kappa$ vanishes outside one mode $a$, as every summand of $Q_{\mathbb{Z}, x_0}$ pairs two distinct modes of product $t$) and leaves $p^{-1} J_{\mathbb{Z}}(x_{\mathrm{next}})\,\kappa$ alone when $k \ge 2$ since $m^2 / (m p) = p^{k-1} \equiv 0 \pmod p$.

(3) Exact rank elimination of the $4096 \times 2352$ Jacobian matrix and the $146 \times 2352$ gauge generator matrix in [`WittJetAndHeightCheck.cs`](../../tools/Rank47/Corrections/WittJetAndHeightCheck.cs) certifies $\mathrm{rk}\, J(S_2^{\otimes 2}) = 2,101$ and $\dim \mathfrak{g} = 143$ identically across $p \in \{3, 5, 7, 11, 13, 101\}$ ([`WittJetLift.cs`](../../src/WittJetLift.cs)). $\square$

---

## 2. Two-torus projective gauge height and `WeightedSamples` cross-prime transfer

For an odd prime $p$ and residue $v \in \mathbb{Z}$, write $\|v\|_ {p, \mathrm{bal}} = \min(v \bmod p,\, p - (v \bmod p)) \in \{0, \dots, (p - 1)/2\}$ for its balanced residue magnitude. For a product $P_t = L_t^{(0)} \otimes L_t^{(1)} \otimes L_t^{(2)}$ over $\mathbb{F}_ p$, define its **2-torus projective canonical representative** by choosing $(s_0, s_1) \in (\mathbb{F}_ p^\times)^2$ and $s_2 = (s_0 s_1)^{-1} \bmod p$ lexicographically maximizing the unit-or-zero count $\sum_{a=0}^{2} \sum_{c=0}^{15} \mathbf{1}_ {\|s_a L_t^{(a)}[c]\|_ {p, \mathrm{bal}} \le 1}$, minimizing $\sum_{a=0}^{2} \sum_{c=0}^{15} \|s_a L_t^{(a)}[c]\|_ {p, \mathrm{bal}}$, and orienting the leading nonzero signs positively.

**Theorem 2 (Invariance of 2-torus gauge canonicalization and exact `WeightedSamples` transfer).**

1. **Exact tensor and four-law invariance:** For every $x \in \mathbb{F}_ p^{48R}$ and every $(s_{t, 0}, s_{t, 1}) \in (\mathbb{F}_ p^\times)^2$ with $s_{t, 2} = (s_{t, 0} s_{t, 1})^{-1} \bmod p$, the rescaled factor vector $\tilde{x}$ satisfies $P(\tilde{x}) \equiv P(x) \pmod p$, preserves global factor spans, paired-column ranks, and matrix-rank sums, and preserves all four local $\langle 2, 2, 2 \rangle$ conciseness quantities $(|A_b|,\, s_{b, a},\, \rho_{b, a},\, \sigma_{b, a})$ on all $216$ blocks in every basis frame.
2. **Exact single-shot cross-prime recovery of bounded-height rational decompositions:** Suppose $P_{\mathbb{Q}} = \sum_{t=1}^{R} \gamma_t\,\bigl(u_t^{(0)} \otimes u_t^{(1)} \otimes u_t^{(2)}\bigr)$ has primitive integer legs $u_t^{(a)} \in \mathbb{Z}^{16}$ whose unique minimal-balanced-height projective normalizations over $\mathbb{F}_ p$ recover $\pm u_t^{(a)}$ (with $\max_c |u_t^{(a)}[c]| < p / 2$) and rational scalar weights $\gamma_t = a_t / b_t$ (with $\gcd(a_t, b_t) = 1$ and $\gcd(b_t, p q) = 1$) uniquely minimizing $2|a_t| + b_t$ among $a / b \equiv \gamma_t \pmod p$ in the candidate denominator set $\mathcal{D}$. Then `WeightedSamples` projective leg normalization over $\mathbb{F}_ p$ followed by weight reconstruction $\gamma_t \mapsto a_t b_t^{-1} \bmod q$ recovers $P_{\mathbb{Q}} \bmod q$ **identically across all $4,096$ coordinates**, regardless of arbitrary $(\mathbb{F}_ p^\times)^2$ per-product gauge scrambling of the input modulo $p$.

*Proof.* (1) For each product $t$ and index restriction $\Pi_b$, multilinearity over $\mathbb{F}_ p$ gives $(s_{t, 0} L_t^{(0)}) \otimes (s_{t, 1} L_t^{(1)}) \otimes (s_{t, 0}^{-1} s_{t, 1}^{-1} L_t^{(2)}) = L_t^{(0)} \otimes L_t^{(1)} \otimes L_t^{(2)}$, and multiplying individual nonzero vectors or $4 \times 4$ / $2 \times 2$ factor matrices by units $s_{t, a} \in \mathbb{F}_ p^\times$ preserves nonvanishing, linear spans, outer-product column spans, and matrix ranks identically.

(2) Rescaling input legs by arbitrary units $(\lambda_0, \lambda_1, (\lambda_0 \lambda_1)^{-1}) \in (\mathbb{F}_ p^\times)^3$ permutes $\mathbb{F}_ p^\times$ bijectively on each leg, so independent leg optimization selects $s_a' = \varepsilon_a s_a \lambda_a^{-1}$ (where $\varepsilon_a \in \{\pm 1\}$) with centered legs $\varepsilon_a u_t^{(a)} \in \mathbb{Z}^{16}$ and combined product multiplier $(s_0' s_1' s_2')^{-1} = \varepsilon_0 \varepsilon_1 \varepsilon_2 (s_0 s_1 s_2)^{-1} \equiv \varepsilon_0 \varepsilon_1 \varepsilon_2 \gamma_t \pmod p$. Uniqueness of the minimal-cost fraction in $\mathcal{D}$ recovers $\varepsilon_0 \varepsilon_1 \varepsilon_2 a_t / b_t$, so $\prod_{a=0}^{2} (\varepsilon_a u_t^{(a)}) \cdot (\varepsilon_0 \varepsilon_1 \varepsilon_2 a_t b_t^{-1}) \equiv \gamma_t\,(u_t^{(0)} \otimes u_t^{(1)} \otimes u_t^{(2)}) \pmod q$ because $(\varepsilon_0 \varepsilon_1 \varepsilon_2)^2 = 1$ ([`CrossPrimeTransfer.cs`](../../src/LivePrime/CrossPrimeTransfer.cs)). $\square$

### Scope note: heuristics as preferences, never exclusions

Small-height rational formulas are common among known fast matrix multiplication algorithms, **not** guaranteed for unknown rank $R$ decompositions over $\mathbb{Q}$. Accordingly, balanced height in [`CleanDescent.cs`](../../src/BlockRecruit/CleanDescent.cs), [`ModeSolver.cs`](../../src/LivePrime/ModeSolver.cs), [`CleanArchive.cs`](../../src/LivePrime/CleanArchive.cs), and [`NonlinearDeltas.cs`](../../src/BlockRecruit/NonlinearDeltas.cs) is applied **exclusively as an exact $\Delta P \equiv 0$ gauge normalization or equal-objective tie-breaker**, never rejecting a candidate with higher residue height that improves tensor errors or structural conciseness.

---

## 3. Decoupled fractional-exponent Puiseux jet interpolation

Consider an aligned trajectory of rank $R$ real decompositions $P(t)$ indexed by a positive degeneration scale $r(t) \to 0$ as $t \to 0$ whose true analytic expansion is polynomial in a fractional Puiseux uniformizer $u = r^{\gamma}$ (with $\gamma \in \mathbb{Q}_ {> 0}$, for example $\gamma = 1/2$):

$$
L_t^{(a)}(u) = \sum_{j=0}^{d_{\mathrm{jet}}} c_{t, a, j}\, u^j \quad (a \ne c), \qquad L_t^{(c)}(u) = u^{-w_{\mathrm{pole}}} \sum_{j=0}^{d_{\mathrm{jet}}} c_{t, c, j}\, u^j,
$$

with carrier pole order $w_{\mathrm{pole}} \in \{1, 2, 3\}$, polynomial jet degree $d_{\mathrm{jet}} > w_{\mathrm{pole}}$, and border identity $u^{w_{\mathrm{pole}}} P(u) \equiv u^{w_{\mathrm{pole}}} T_4 \pmod{u^{w_{\mathrm{pole}}+1}}$, so $P(t) = T_4 + u\,E_1 + \cdots = T_4 + r^{\gamma} E_1 + \cdots$.

**Theorem 3 (Elimination of fractional Puiseux aliasing via decoupled jet degree).** Given $m \ge d_{\mathrm{jet}} + 1$ distinct positive sample scales $r_0, \dots, r_{m-1}$:

1. Multiplying the carrier leg by $u_s^{w_{\mathrm{pole}}} = r_s^{\gamma w_{\mathrm{pole}}}$, interpolating $y_s = (L^{(a)}(u_s),\, u_s^{w_{\mathrm{pole}}} L^{(c)}(u_s))$ against the Vandermonde basis $\{1, u, \dots, u^{d_{\mathrm{jet}}}\}$ in $u_s = r_s^{\gamma}$, and truncating the resulting degree $d_{\mathrm{jet}}$ polynomial modulo $u^{w_{\mathrm{pole}}+1}$ recovers the exact border coefficients $(c_{t, \cdot, 0}, \dots, c_{t, \cdot, w_{\mathrm{pole}}})$ with **zero** truncation error, satisfying $u^{w_{\mathrm{pole}}} P_{\mathrm{trunc}}(u) \equiv u^{w_{\mathrm{pole}}} T_4 \pmod{u^{w_{\mathrm{pole}}+1}}$ identically.
2. By contrast, coupled integer-pole interpolation (forcing $d_{\mathrm{jet}} = w_{\mathrm{pole}}$ or $\gamma = 1 / d_{\mathrm{jet}}$) either omits $u^{w_{\mathrm{pole}}+1}, \dots, u^{d_{\mathrm{jet}}}$ from the Vandermonde basis—aliasing $\sum_{j > w_{\mathrm{pole}}} c_{t, \cdot, j} u_s^j$ into $(c_0, \dots, c_{w_{\mathrm{pole}}})$ by Lagrange remainder—or fits in the wrong fractional power $r^{1 / d_{\mathrm{jet}}} \ne r^{\gamma}$ ([`LiveExpansion.cs`](../../src/LiveExpansion.cs)).

*Proof.* For each coordinate, $y_s$ is an exact polynomial $\sum_{j=0}^{d_{\mathrm{jet}}} c_j u_s^j$ of degree at most $d_{\mathrm{jet}}$ in the $m \ge d_{\mathrm{jet}} + 1$ distinct nodes $u_s = r_s^{\gamma}$. Nonsingularity of the $(d_{\mathrm{jet}} + 1) \times (d_{\mathrm{jet}} + 1)$ Vandermonde submatrix implies unique exact recovery of $(c_0, \dots, c_{d_{\mathrm{jet}}})$. Because terms $c_j u^j$ with $j > w_{\mathrm{pole}}$ contribute only to orders $\ge w_{\mathrm{pole}} + 1$ in the product $\prod_{a=0}^{2} (\sum_{j=0}^{d_{\mathrm{jet}}} c_{t, a, j} u^j)$, truncating each leg modulo $u^{w_{\mathrm{pole}}+1}$ preserves every tensor coefficient of orders $0, 1, \dots, w_{\mathrm{pole}}$. When $c_{d_{\mathrm{jet}}} \ne 0$ and $d_{\mathrm{jet}} > w_{\mathrm{pole}}$, any degree $w_{\mathrm{pole}}$ polynomial fit on positive nodes $u_s > 0$ differs from $\sum_{j=0}^{w_{\mathrm{pole}}} c_j u^j$ by the nonzero Lagrange aliasing polynomial of $c_{d_{\mathrm{jet}}} u^{d_{\mathrm{jet}}}$. $\square$

---

## 4. Reproducible CPU verification

Run from the repository root with `.NET 11` (no GPU or Python required):

```sh
dotnet run --file tools/Rank47/Corrections/WittJetAndHeightCheck.cs
dotnet test tests/MatrixSearch.Tests -c Release --filter GlnInspiredSearchTests
```

`WittJetAndHeightCheck.cs` and `GlnInspiredSearchTests` independently verify:

- Exact first-order `mod 4` linearity $P(x_0 + 2h) - P(x_0) \equiv 2\,J_{\mathbb{Z}}(x_0)\,h \pmod 4$ across all $4,096$ coordinates on all $5$ reference binary rank-47 quotient classes (`30 / 30` random perturbations, zero quadratic `mod 4` terms).
- Exact 4,096-entry integer verification of $\mathrm{Strassen}^{\otimes 2}$ (rank $R = 49$), certifying $\mathrm{rk}\, J = 2,101$, $\dim \ker J = 251$, $\dim \mathfrak{g} = 143$, and $108$ Kuranishi-obstructed tangent directions across $\mathbb{F}_ 3, \mathbb{F}_ 5, \mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}, \mathbb{F}_ {101}$.
- `5 / 5` exact 4,096-entry rational lifts via `RankGpu.LiftField` on randomly 2-torus-scrambled [`fixtures/rank48.json`](../../fixtures/rank48.json) across $p \in \{3, 5, 7, 11, 13\}$, `5 / 5` exact rational lifts on scrambled and $\mathrm{SL}_ 4$-sheared $\mathrm{Strassen}^{\otimes 2}$ across $p \in \{3, 5, 7, 11, 13\}$, and `3 / 3` exact rational lifts on ramified colliding-product identities across $p \in \{2\text{ (from }\mathrm{mod}\, 4\text{)}, 5, 7\}$.
- `4 / 4` zero-error single-shot cross-prime reconstructions of gauge-scrambled `fixtures/rank48.json` (`F11 <-> F13`, `F11, F13 -> F7`) and four-law (`0 / 0 / 0 / 0`) preservation across lower-rank seeds in [`fixtures/field/clean_lower40_45.json`](../../fixtures/field/clean_lower40_45.json), plus non-exclusion of lower-error, high-residue candidates.
- Exact rational border certification (`formalErr < 1e-11`, `Certificate != null`) on a product-shuffled, gauge-rescaled half-integer Puiseux degeneration $P(t) = T_4 + t^{1/2} E_1 + t E_2 + t^{3/2} E_3$ without regressing standard integer-pole `ChecksExpansion` controls.
