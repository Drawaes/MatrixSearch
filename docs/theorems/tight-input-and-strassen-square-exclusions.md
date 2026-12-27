# Tight rank-one input bounds, $\mathrm{Strassen}^{\otimes 2}$ core exclusions, and saturated $\mathbb{F}_3$ compatibility graphs

This document summarizes the **universal rank-one contraction bounds, $\mathrm{Strassen}^{\otimes 2}$ deformed-input exclusions, and saturated $\mathbb{F}_3 / \mathbb{Z}_{(3)}$ compatibility-graph exclusions** established in MatrixSearch. See [`Matrix-search-eliminations.md`](../../Matrix-search-eliminations.md) for the full audit trail and local witness archive references.

---

## 1. Universal upper bounds on tight rank-one inputs and per-leg factor ranks

For any field $\mathbb{F}$ and any exact bilinear decomposition $T_4 = \sum_{r=1}^{R} U_r \otimes V_r \otimes W_r$, contracting one leg against a $4 \times 4$ matrix $Z \in \mathbb{F}^{4 \times 4}$ leaves a $16 \times 16$ bilinear form on the remaining two legs of rank $4 \operatorname{rk}(Z)$. Because each simple product contributes rank at most $1$, every exact formula satisfies

$$
\#\bigl\{r \in \{1, \dots, R\} : \langle U_r, Z \rangle \ne 0\bigr\} \ge 4 \operatorname{rk}(Z)
$$

and analogously on $V$ and $W$. In particular, any nonzero rank-one matrix $Z$ ($\operatorname{rk}(Z) = 1$) activates at least $4$ products. Call a projective rank-one input $[Z] \in \mathbb{P}(\mathbb{F}^{16})$ **tight** when it activates *exactly* $4$ products.

**Theorem 1 (Universal tight rank-one input bound and per-leg rank-$\ge 2$ floor).** *Over every field $\mathbb{F}$:*

1. *Every decomposition of $T_4$ of length $R$ admits at most*

$$
\text{tight projective rank-one inputs per leg} \le \begin{cases} 9 & \text{if } R \le 47, \\ 8 & \text{if } R \le 44, \\ 7 & \text{if } R \le 41. \end{cases}
$$

2. *For $R \le 47$, on each of the three legs, at least **$7$** factor matrices have $4 \times 4$ matrix rank $\ge 2$:*

$$
\#\bigl\{r \in \{1, \dots, R\} : \operatorname{rk}(U_r) \ge 2\bigr\} \ge 7
$$

*(and symmetrically for $V$ and $W$).*

*Proof sketch.*
(1) At $R \le 47$, ten distinct tight projective rank-one inputs on one leg would occupy $10 \times 4 = 40$ pairwise disjoint product slots (since four rank-one terms summing to a rank-four contraction $I_4 \otimes e$ are linearly independent and cannot overlap another minimal support without collapsing a difference combination below rank $4$), leaving at most $7$ products to represent a $6$-dimensional space of $4 \times 4$ matrices on the quotient. Taking $4 \times 4$ determinants yields a monic degree-$4$ polynomial evaluated at $7$ affinely independent linear forms: subtracting a constant over the rational function field would either produce $7 > 4$ roots of a quartic or factor the generic $4 \times 4$ determinant on that slice into at least $6 > 4$ distinct linear factors, both impossible over any field $\mathbb{F}$. The bounds $\le 8$ at $R \le 44$ ($36$ disjoint slots leaving $\le 8$ slots on a $7\text{D}$ quotient) and $\le 7$ at $R \le 41$ follow identically.
**Self-contained proof of (2).** Call the first factors of rank at least two exceptional. Five or fewer would give rank sum at most $47+3\cdot5=62$. With six exceptions, the other terms contribute at most 41. Hence the six have total rank at least 23, so at least five are invertible.

In the [cross-flattening](../known-bounds-and-foundations.md), write $U_r=L_rR_r^T$ using one column for each ordinary term and $L_r=U_r,\ R_r=I_4$ for the six exceptions. This gives $AB=I_{64}$ through width $N=R+18\le65$. The complementary projection $I_N-BA$ has rank $N-64\le1$. On the six exceptional indices its $(r,s)$ block is

$$
\delta_{rs}I_4 - V_s W_r U_s.
$$

The diagonal blocks force each exceptional $V_s$ and $W_s$ to have rank at least three. Choose an invertible $U_s$ and a different exceptional $r$. Then $\operatorname{rk}(V_s W_r U_s)\ge3+3-4=2$, contradicting the off-diagonal block bound. Cyclic rotation handles the other legs. The length hypothesis matters. The 64-term schoolbook formula has no exceptional factors.

---

## 2. Exclusion of simultaneous nine tight inputs across all three legs over $\mathbb{Q}$

In the $49$-product tensor square $\mathrm{Strassen}^{\otimes 2}$ of Strassen's $2 \times 2$ algorithm, each leg attains $9$ tight rank-one inputs spanning $9 \times 4 = 36$ non-trace products. Theorem 2 proves that no rational saving to $R \le 47$ can retain $9$ tight inputs on all three legs simultaneously—even when the tight directions and all coefficients vary arbitrarily.

**Theorem 2 (No rational rank-$\le 47$ formula has $9$ tight inputs on all three legs).** *Over $\mathbb{Q}$, any exact decomposition of $T_4$ of length $R \le 47$ has **at most $8$** tight projective rank-one inputs on at least one of its three legs.*

*Proof summary.* Suppose sets $S_U, S_V, S_W \subset \{1, \dots, R\}$ of $36$ products each realize $9$ tight rank-one inputs on $U, V, W$. On any union $S_U \cup S_V$, all third-leg factors $W_r$ have matrix rank $1$; by Theorem 1(2) at least $7$ products must lie outside $S_U \cup S_V$, so $|S_U \cup S_V| \le 47 - 7 = 40$. Hence every pairwise overlap satisfies $E_{ab} = |S_a \cap S_b| \ge 32$, and the triple overlap $H = |S_U \cap S_V \cap S_W|$ satisfies $28 \le H \le 36$ with $H \le E \le \lfloor(36 + H)/2\rfloor$:

- **$31 \le H \le 36$ (4-regular and partial bipartite matchings):** At $H = 36$, the tight labels define three $4$-regular $(9, 9)$ bipartite graphs each partitioned into $9$ size-$4$ matchings of rank $4$, reducing modulo symmetry to $20$ labeled incidence graphs. Solving the bilinear orthogonality equations fixes every line up to $\mathrm{GL}_4^{\times 3}$: $1$ case is the $\mathrm{Strassen}^{\otimes 2}$ $36$-product core (requiring $\ge 12$ remainder terms, total $\ge 48$) and the remaining $19$ fail $\Lambda^3$ exterior-rank and $p$-adic denominator bounds. For $31 \le H \le 35$, at least $H - 27$ matchings per graph have full size $4$, leaving zero surviving configurations (`Overlap.md`, `Sharp.cs`).
- **$28 \le H \le 30$ (annihilator subspace contractions):** Contracting $T_4$ onto the $7$-dimensional subspace annihilating one leg's $9$ tight inputs leaves $\le 11$ active slots further constrained by the tight inputs on the other two legs. All cases fail dimension bounds immediately except $(H, E) = (30, 33)$, where $34$ of $664$ combinatorial assignments survive initial rank checks; on each of the $34$, three additional linear constraints restrict to a $6$-dimensional subspace where $8$ rank-one maps with only $7$ independent coefficients cannot realize the identity by determinant degree (`NineTogether.md`, `VerifyNine.cs`). $\square$

---

## 3. The 36-product $\mathrm{Strassen}^{\otimes 2}$ core and 4,096 deformed tight-input pairs

**Theorem 3 (Minimum five-product release on $\mathrm{Strassen}^{\otimes 2}$ and deformed $9 \times 9$ input exclusion).**

1. *Let $\mathcal{C}_{36}$ denote the $36$ weighted products of $\mathrm{Strassen}^{\otimes 2}$ that avoid the trace-times-trace channel in both $2 \times 2$ levels. Retaining $\mathcal{C}_{36}$ leaves a $7$-dimensional remainder problem whose trace-zero / sign-twisted $6$-dimensional alternating subspace requires at least $12$ rank-one summands over $\mathbb{Q}$. Every rational decomposition of $T_4$ of length $R \le 47$ must modify **at least $5$** of the $36$ weighted products in $\mathcal{C}_{36}$ ($58,337,462$ released subsets through size $9$ excluded, including $100\%$ of subsets of size $\le 4$).*
2. *In the $64 \times 64$ family of deformed $9$-tight-input specifications on two legs (`Bends.md`, holding shared inner directions fixed and varying one outer vector per side across a $64$-element integer set while leaving all product weights unrestricted in $\mathbb{Q}$), **all $4,096$ pairs require rank $\ge 48$ over $\mathbb{Q}$**:*
   - *$3,629$ pairs fail ordinary unfolding and Koszul exterior-power rank bounds;*
   - *$336$ pairs fail paired coefficient-matrix equality constraints;*
   - *$1$ pair is the unaltered $\mathcal{C}_{36}$ alternating grid;*
   - *the remaining $130$ pairs ($6$ seven-dimensional and $124$ larger remainders) are excluded over $\mathbb{Q}$ via $\Lambda^3$ rank-$20$ summand bounds ($11 \times 20 = 220$ combined row/column budget) and $p$-adic valuation / divided-difference span tests modulo $3$ and $5$ across arbitrary cancelling rational denominators.*

---

## 4. Saturated $\mathbb{F}_3 / \mathbb{Z}_{(3)}$ compatibility-graph exclusions and normalized counts

Call a decomposition **saturated** when equality holds in all three cross-flattening sums:

$$
\sum_{r=1}^{R} \operatorname{rk}(U_r) = \sum_{r=1}^{R} \operatorname{rk}(V_r) = \sum_{r=1}^{R} \operatorname{rk}(W_r) = 64.
$$

Saturation forces the $R$ cross-flattening images to decompose $\mathbb{F}^{64}$ as a direct sum of mutually orthogonal idempotents, imposing the pairwise cyclic annihilation equations (indices $a \in \mathbb{Z}/3\mathbb{Z}$ with $(L^{(0)}, L^{(1)}, L^{(2)}) = (U, V, W)$):

$$
L_r^{(a)} L_s^{(a+1)} L_r^{(a+2)} L_s^{(a)} = \delta_{r,s} L_r^{(a)} \qquad (\forall\, 1 \le r, s \le R,\; a \in \{0, 1, 2\}).
$$

In particular, $\operatorname{rk}(U_r) = \operatorname{rk}(V_r) = \operatorname{rk}(W_r) = d_r \in \{1, 2, 3, 4\}$ for every product $r$.

**Theorem 4 (Saturated $\mathbb{F}_3$ and $\mathbb{Z}_{(3)}$ profile exclusions).** *Over $\mathbb{F}_3$—and by good reduction over $\mathbb{Z}_{(3)} \subset \mathbb{Q}$ (rational formulas whose denominators after per-product normalization are coprime to $3$, since any rank drop modulo $3$ would violate $\sum \operatorname{rk} \ge 64$):*

1. **No invertible factor at $R \le 48$:** *Normalizing a $d_1 = 4$ term to $(I_4, I_4, I_4)$ forces all remaining terms to satisfy $d_r \le 2$, requiring at least $13$ rank-two terms for $R \le 48$. Exhaustive compatibility-graph clique search across all $17$ normalized cases proves no such saturated decomposition exists ($R \ge 49$ required).*
2. **At most one rank-three factor at $R = 47$:** *Kernel/image orthogonality permits at most $4$ terms with $d_r = 3$ over any field, and a saturated $47$-product formula without $d_r = 4$ terms having $q$ rank-three terms requires $17 - 2q$ rank-two and $30 + q$ rank-one terms. Over $\mathbb{F}_3$, all profiles with $q \ge 2$ are excluded: at $q = 2$, the $356,608$ normalized rank-three pairs reduce under symmetry to $162$ compatibility graphs ($19,211,319,096$ total edges), none of which contains the required $13$-clique of mutually compatible rank-two products.*
3. **Certified lower bounds on excluded normalized coefficient assignments:** *Counting disjoint excluded saturated $\mathbb{F}_3$-profiles lifted to the normalized dyadic alphabet $\{0, \pm 1, \pm \tfrac{1}{2}, \pm \tfrac{1}{4}, \pm \tfrac{1}{8}\}$ (with maximum entry magnitude $1$ per factor up to sign) rules out at least*

$$
\mathbf{7.17708 \times 10^{1679}} \quad \text{normalized dyadic } 47\text{-product formulas}
$$

*(including at least $\mathbf{4.63467 \times 10^{536}}$ normalized ternary formulas over $\{-1, 0, +1\}$), verified to all $1,680$ and $537$ decimal digits by two independent row-space and direct matrix enumerations.*

> [!NOTE]
> Saturated profiles with $q \in \{0, 1\}$ rank-three terms (in particular $(q = 0)$: $17$ rank-two and $30$ rank-one products) and non-saturated formulas ($\sum \operatorname{rk} \ge 65$) remain open under Theorem 4.

---

## Verification and proof references

**Archived computational exclusions.** Theorem 1(1) and Theorems 2–4 use local proof material. Theorem 1(2) is proved above. The public loop check below verifies the saturation identities on one reference. It does not enumerate tight inputs, deformations or compatibility graphs.

- Local witness archive instructions and full exclusion tables: [`Matrix-search-eliminations.md`](../../Matrix-search-eliminations.md) (`Matrix-4x4-grid-proof.zip` for Theorems 1–3).
- Saturated cross-flattening identity $L_r^{(a)} L_s^{(a+1)} L_r^{(a+2)} L_s^{(a)} = \delta_{r,s} L_r^{(a)}$ on the rational rank-$48$ reference ($2,304$ pairs $\times 3$ cyclic orientations):

```sh
dotnet run --file tools/Rank47/Corrections/Loops.cs
```
