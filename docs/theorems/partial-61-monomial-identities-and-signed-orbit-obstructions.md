# Four 47-product 61-monomial integer identities, orbit-decoupled loop equations, and replacement lower bounds

This document states and proves the **exact partial multiplication identities, cross-flattening matrix-rank error floor, orbit-decoupled loop-equation structure, exhaustive 10- and 11-product replacement bounds, and arithmetic stabilizer obstructions** established during the finite-field and signed-orbit campaigns.

---

## 1. Four exact 47-product integer partial multiplication algorithms

Let $T_4 = \sum_{i,j,k=0}^{3} E_{ij} \otimes E_{jk} \otimes E_{ki}$ be the $4 \times 4$ matrix multiplication tensor ($64$ unit monomials and $4,032$ zero entries).

**Theorem 1 (Exact 47-product 61-monomial integer decompositions and universal idempotent trace law).** *The four integer factorizations stored in [`fixtures/partial.json`](../../fixtures/partial.json) (lifted from the three-error finite-field leaders `Protected F7 Split`, `Protected F7 Skew`, `Prime lane F7 Skew`, and `Prime lane F11 Split`) each use **$47$ bilinear products over $\mathbb{Z}$**—with the first three using **exclusively ternary entries in $\{-1, 0, +1\}$**—to compute **$61$ of the $64$ multiplication monomials of $T_4$ with zero off-target terms**:*

$$
\sum_{r=1}^{47} A_r \otimes B_r \otimes C_r = T_4 - \sum_{m=1}^{3} E_{i_m, j_m} \otimes E_{j_m, k_m} \otimes E_{k_m, i_m} \in \mathbb{Z}^{16 \times 16 \times 16}.
$$

*Furthermore:*

1. *Every one of the $4 \times 3 \times 47 = \mathbf{564}$ cyclic $4 \times 4$ matrix products $M_r \in \{A_r B_r C_r,\, B_r C_r A_r,\, C_r A_r B_r\}$ is strictly **idempotent** over $\mathbb{Q}$ ($M_r^2 = M_r$).*
2. *Across all four decompositions, the $47$ scalar traces $\operatorname{tr}(A_r B_r C_r)$ follow the identical partition of $61$:*

$$
\bigl\{\operatorname{tr}(A_r B_r C_r)\bigr\}_{r=1}^{47} = \{1^{35},\; 2^{11},\; 4^{1}\}, \qquad 35 \cdot 1 + 11 \cdot 2 + 1 \cdot 4 = 61 = 64 - 3.
$$

| Partial identity in `fixtures/partial.json` | Coefficient alphabet | Missing trace triples $(4i+j,\, 4j+k,\, 4k+i)$ | Per-leg rank sums $(\sum \operatorname{rk} A,\, \sum \operatorname{rk} B,\, \sum \operatorname{rk} C)$ |
|---|---|---|---|
| `Protected F7 Split` | $\{-1, 0, +1\}$ | $(0, 1, 4),\; (0, 3, 12),\; (10, 11, 14)$ | $(61, 61, 61)$ |
| `Protected F7 Skew` | $\{-1, 0, +1\}$ | $(0, 1, 4),\; (2, 11, 12),\; (8, 1, 6)$ | $(62, 62, 61)$ |
| `Prime lane F7 Skew` | $\{-1, 0, +1\}$ | $(0, 1, 4),\; (2, 9, 4),\; (2, 11, 12)$ | $(61, 62, 61)$ |
| `Prime lane F11 Split` | $\{-2, -1, 0, +1, +2\}$ | $(2, 9, 4),\; (8, 1, 6),\; (10, 9, 6)$ | $(62, 61, 61)$ |

---

## 2. Cross-flattening matrix-rank residual error floor and quotient window feasibility

**Theorem 2 (Cross-flattening and matrix-rank residual support bounds).** *Over every field $\mathbb{F}$, for any $R$-product candidate $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$ with residual tensor $\mathcal{R} = T_4 - P$, define the three cyclic $64 \times 64$ cross-flattenings $\Psi_a : \mathbb{F}^{16 \times 16 \times 16} \to \mathbb{F}^{64 \times 64}$ ($a \in \{0, 1, 2\}$, $b = (a+1) \bmod 3$, $c = (a+2) \bmod 3$) by indexing rows via $(\lfloor i_a / 4 \rfloor,\, i_b)$ and columns via $(i_c \bmod 4,\, i_a \bmod 4,\, \lfloor i_c / 4 \rfloor)$. Then $\Psi_a(T_4) = I_{64}$, every single nonzero product satisfies $\operatorname{rk}_{64 \times 64}\bigl(\Psi_a(L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)})\bigr) = \operatorname{rk}_{4 \times 4}\bigl(L_r^{(a)}\bigr)$, and the Hamming support $\|\mathcal{R}\|_0 = \#\{(u,v,w) : \mathcal{R}_{u,v,w} \ne 0\}$ satisfies the two-tier inequality*

$$
\|\mathcal{R}\|_0 \ge \max_{a \in \{0, 1, 2\}}\!\bigl(64 - \operatorname{rk}_{64 \times 64}\bigl(\Psi_a(P)\bigr)\bigr) \ge \max\!\left(0,\; 64 - \min_{a \in \{0, 1, 2\}} \sum_{r=1}^{R} \operatorname{rk}_{4 \times 4}\bigl(L_r^{(a)}\bigr)\right).
$$

*Proof.* Decomposing $L_r^{(a)} = \sum_{s=1}^{k_{r,a}} \ell_{r,s} r_{r,s}^T$ with $k_{r,a} = \operatorname{rk}_{4 \times 4}(L_r^{(a)})$ expresses $\Psi_a(L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)})$ as $\sum_{s=1}^{k_{r,a}} (\ell_{r,s} \otimes \operatorname{vec}(L_r^{(b)}))(r_{r,s} \otimes \operatorname{vec}((L_r^{(c)})^T))^T$, which has rank $k_{r,a}$ whenever $L_r^{(b)}, L_r^{(c)} \ne 0$; subadditivity gives $\operatorname{rk}_{64 \times 64}(\Psi_a(P)) \le \sum_{r=1}^R \operatorname{rk}_{4 \times 4}(L_r^{(a)})$. Because $\Psi_a$ is a coordinate bijection, each nonzero entry of $\mathcal{R}$ occupies one cell of $\Psi_a(\mathcal{R}) = I_{64} - \Psi_a(P)$ and contributes rank at most $1$, so $\|\mathcal{R}\|_0 \ge \operatorname{rk}_{64 \times 64}(\Psi_a(\mathcal{R})) \ge 64 - \operatorname{rk}_{64 \times 64}(\Psi_a(P))$ for every $a \in \{0, 1, 2\}$. $\square$

Every one of the four partial identities in Theorem 1 has $\operatorname{rk}_{64 \times 64}(\Psi_a(P)) = 61$, $\min_a \sum_{r=1}^{47} \operatorname{rk}(L_r^{(a)}) = 61$, and $\|\mathcal{R}\|_0 = 3$, attaining both tiers of Theorem 2 with equality (as do $62$ of $240$ lower-rank symmetry leaders in [`fixtures/orbits/lower.json`](../../fixtures/orbits/lower.json) and $8$ of $18$ signed subgroup leaders in [`fixtures/orbits/signed.json`](../../fixtures/orbits/signed.json)). Even when $\min_a \sum_{r=1}^{R} \operatorname{rk}_{4 \times 4}(L_r^{(a)}) \ge 64$, inter-product subspace overlap can leave $\operatorname{rk}_{64 \times 64}(\Psi_a(P)) < 64$ (for example, `allgpu R46 F11` at $22$ errors with matrix-rank sums $(77, 68, 67)$ has cross-flattening ranks $(43, 43, 43)$ and residual floor $64 - 43 = 21$).

**Corollary 2.1 (Non-pivot rank-$1 \to 2$ restoration without span loss for $R \ge 40$, and paired-span quotient window feasibility).**

1. *Suppose $R \ge 40$, $\operatorname{rk}(L^{(a)}) = 16$ ($L^{(a)} \in \mathbb{F}_p^{R \times 16}$ with nonzero rows), and $\sum_{r=1}^{R} \operatorname{rk}_{4 \times 4}(L_r^{(a)}) = 64 - \delta < 64$. Fix a $16$-row basis of $L^{(a)}$ prioritizing rows with $\operatorname{rk}_{4 \times 4}(L_r^{(a)}) \ge 2$ ($n_{\ge 2}$ rows). At least $n_1 - 16 = (R - n_{\ge 2}) - 16$ rank-one rows lie outside the $16$ basis rows, whereas $\delta \le 64 - (R + n_{\ge 2})$. Because $(R - n_{\ge 2} - 16) - (64 - R - n_{\ge 2}) = 2R - 80 \ge 0$ for all $R \ge 40$, lifting $\delta$ non-pivot rank-one factors via $L_r^{(a)} \leftarrow L_r^{(a)} + \alpha E_{i_1, j_1}$ ($i_1 \ne i_0$, $j_1 \ne j_0$, $\alpha \in \mathbb{F}_p^\times$, whose $2 \times 2$ minor equals $\alpha (L_r^{(a)})_{i_0, j_0} \ne 0$) restores $\sum_{r=1}^{R} \operatorname{rk}_{4 \times 4}(L_r^{(a)}) \ge 64$ in a single pass while keeping $\operatorname{rk}(L^{(a)}) = 16$ invariant.*
2. *For any replacement subset $S \subseteq \{1, \dots, R\}$ holding untouched products $S^c$ fixed over $\mathbb{F}_p$ ($p$ odd), let $M_a \in \mathbb{F}_p^{256 \times R}$ be the paired-product matrix on mode $a$, $\mathcal{T}_a \subset \mathbb{F}_p^{256}$ the $16$-dimensional target slice subspace, and $\bar{M}_a = M_a \bmod \mathcal{T}_a$ the orthogonal quotient projection. An exact single-step replacement on $S$ requires on every mode $a \in \{0, 1, 2\}$ both the paired-span quotient bound and the residual flattening bound:*

$$
|S| + \operatorname{rk}\bigl(M_a[:, S^c]\bigr) - \operatorname{rk}\bigl(\bar{M}_a[:, S^c]\bigr) \ge 16, \qquad \operatorname{rk}_{16 \times 256}\!\Bigl(\mathcal{R}_{(a)} + \sum_{r \in S} L_r^{(a)} \bigl(m_r^{(a)}\bigr)^T\Bigr) \le |S|.
$$

   *Moreover, when $\operatorname{rk}(M_a) = R$ on all three modes (`FullPairedRanks`), Gauss-Jordan elimination $[M_a \mid \mathcal{R}_{(a)}^T] \to \begin{pmatrix} I_R & C_a \\ 0 & H_a \end{pmatrix}$ yields a sharper three-orientation flat and rank-cut criterion for every candidate budget $k \in \{1, \dots, R\}$: given any exact single-step repair on $S \subseteq \{1, \dots, R\}$ with $|S| \le k$, if $|S| < k$ first adjoin $k - |S|$ arbitrary unchanged products from $\{1, \dots, R\} \setminus S$ (retaining their original factor triples) to form a $k$-element superset $S' \supseteq S$ with $|S'| = k$. Because $T_4 - \sum_{r \notin S'} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$ has tensor rank at most $|S'| = k$, on every mode $a \in \{0, 1, 2\}$ the subspace $V_a = \operatorname{span}(\operatorname{rows}(H_a) \cup \{C_a[r, :] + L_r^{(a)} : r \in S'\}) \subseteq \mathbb{F}_p^{16}$ satisfies $\dim V_a \le k$, so $S \subseteq S'$ must be contained in a **three-orientation flat intersection** $F_0 \cap F_1 \cap F_2$ ($F_a = \{r \in \{1, \dots, R\} : C_a[r, :] + L_r^{(a)} \in V_a\}$) of cardinality at least $|S'| = k$ ([`RankLivePrime.cs`](../../src/RankLivePrime.cs), [`LiveRepair.cs`](../../tools/LiveSat/LiveRepair.cs)). By the same $k$-element padding $S \subseteq S'$, $S'$ must also survive every rank-$k$ tensor lower bound on $T_4 - \sum_{r \notin S'} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$ (indispensable decomposition peeling, modulo-complement flattenings, $3$- and $5$-slice Koszul exterior flattenings, and rank-one slice substitution in [`LiveDefectCuts.cs`](../../src/LiveDefectCuts.cs)); whenever every $k$-element subset $S' \subseteq F_0 \cap F_1 \cap F_2$ across all surviving three-orientation flats is excluded, no exact single-step repair of size $|S| \le k$ exists over $\mathbb{F}_p$.*

---

## 3. Orbit-block decoupling of factored saturated loop equations

Suppose $\sum_{r=1}^{R} d_r = 64$ with $d_r \in \{1, 2\}$ under a signed projective group action $G$ partitioning $\{1, \dots, R\}$ into orbits $O_1, \dots, O_m$ ($\sum_{b=1}^{m} |O_b| d_b = 64$). Factor each $4 \times 4$ matrix on leg $U$ as $U_r = L_r R_r^T$ with $L_r, R_r \in \mathbb{F}_p^{4 \times d_r}$ of rank $d_r$ (and analogously $V_r, W_r$ from representative four-vectors via symmetry). Then the cross-flattening $\Psi_U(P) = A B \in \mathbb{F}_p^{64 \times 64}$ factors through $\mathbb{F}_p^{64}$ with $A, B \in \mathbb{F}_p^{64 \times 64}$, and because $A$ and $B$ are square:

$$
A B = I_{64} \iff B A = I_{64}, \qquad (B A)_{r, s} = R_r^T V_s W_r L_s \in \mathbb{F}_p^{d_r \times d_s} \quad (1 \le r, s \le R).
$$

**Theorem 3 (Orbit-block decoupling and rank protection on $B A = I_{64}$).**

1. **Diagonal rank invariant:** *With all three factor ranks capped at $d_b$ by the parametrization, enforcing the $d_b \times d_b$ representative diagonal block $(B A)_{r_b, r_b} = R_{r_b}^T V_{r_b} W_{r_b} L_{r_b} = I_{d_b}$ guarantees $\operatorname{rk}(U_r) = \operatorname{rk}(V_r) = \operatorname{rk}(W_r) = d_b$ across every product $r \in O_b$, preventing rank collapse below $\sum_r d_r = 64$.*
2. **Exact single-layer orbit decoupling:** *Each of the six representative vector layers*
   - *row layers ($R$, left factor of $W$, right factor of $W$) enters only the $|O_b| d_b$ rows of $B A$ owned by orbit $O_b$, and*
   - *column layers ($L$, left factor of $V$, right factor of $V$) enters only the $|O_b| d_b$ columns of $B A$ owned by orbit $O_b$.*

   *Therefore, holding the other five layers fixed, optimizing one layer across all $m$ orbits simultaneously **decouples completely into $m$ independent linear affine subspaces** $\mathcal{K}_b = \{x \in \mathbb{F}_p^4 : C_b x = e_b\}$ (preserving $(BA)_{r_b, r_b} = I_{d_b}$, where $\dim \mathcal{K}_b \le 3$), allowing exact exhaustive evaluation over $p^{\dim \mathcal{K}_b}$ points per orbit in [`Loop.cs`](../../src/LiveModularOrbit/Loop.cs). Free rank-one orbits have $\dim \mathcal{K}_b = 3$ and mixed-eigenspace rank-two orbits have $\dim \mathcal{K}_b = 2$ (conjugation by the stabilizer involution halves the $2 \times 2$ block to $2$ equations), whereas **pure-eigenspace rank-two orbits** ([`LoopEigen.cs`](../../src/LiveModularOrbit/LoopEigen.cs), fixing $2\text{D}$ stabilizer eigenspaces on both sides so $\bar{U}_r = (\bar{V}_r \bar{W}_r)^{-1}$) impose $4$ independent equations on $4$ layer parameters and therefore have **$\dim \mathcal{K}_b = 0$ on all six single-layer solves**.*
3. **Coupled Grassmannian escape, isolated orbit-cloning block rank drop vs. $2 \times 2$ minor heuristic, and $AB$ vs. $BA$ rank inequality:** *Simultaneously varying a row layer on orbit $O_b$ and a column layer on orbit $O_{b'}$ couples only through the bilinear intersection blocks $(B A)_{r, s}$ with $(r, s) \in O_b \times O_{b'}$, governed by the two-stage CP-SAT solver in [`LoopRepair.cs`](../../tools/LiveSat/LoopRepair.cs) and paired `(L, R)` dualization tunnels. For the square $64 \times 64$ factorization $\Psi_U(P) = A B$, full-rank invertibility satisfies $\operatorname{rk}(AB) = 64 \iff \operatorname{rk}(A) = \operatorname{rk}(B) = 64 \iff \operatorname{rk}(BA) = 64$, whereas away from full rank ($\min(\operatorname{rk} A, \operatorname{rk} B) < 64$), $\operatorname{rk}(AB)$ and $\operatorname{rk}(BA)$ need **not** be equal (witnessed on `H4` rank `46` over $\mathbb{F}_7$ at seed `1`, where $\operatorname{rk}(AB) = 58 \ne 56 = \operatorname{rk}(BA)$). When an orbit $O_b$ duplicates an existing projector block $O_g$ as an **isolated direct summand** $(BA)_{O_b \cup O_g,\, O_b \cup O_g} = \begin{pmatrix} I_k & E \\ E^{-1} & I_k \end{pmatrix}$ with all remaining off-diagonal couplings on rows and columns $O_b \cup O_g$ equal to zero, $\operatorname{rk}(BA) \le 64 - k < 64$; by Sylvester's rank inequality ($\operatorname{rk}(BA) \ge \operatorname{rk}(A) + \operatorname{rk}(B) - 64$), this unconditionally forces $\min(\operatorname{rk} A, \operatorname{rk} B) \le 64 - \lceil k / 2 \rceil$ and $\operatorname{rk}(AB) \le 64 - \lceil k / 2 \rceil < 64$ (sharp at $k = 2$, witnessed by a $44$-product $\mathbb{F}_7$ candidate with isolated $\begin{pmatrix} I_2 & I_2 \\ I_2 & I_2 \end{pmatrix}$ where $\operatorname{rk}(A) = \operatorname{rk}(B) = \operatorname{rk}(AB) = 63$ and $\operatorname{rk}(BA) = 62$, whereas the stronger bound $\operatorname{rk}(AB) \le 64 - k$ holds when the orbit duplication identifies factor columns of $A$ or factor rows of $B$ directly, $A_{:, O_b} = A_{:, O_g} E$ or $B_{O_b, :} = E^{-1} B_{O_g, :}$). By contrast, a vanishing $2 \times 2$ principal minor $1 - (BA)_{i,j}(BA)_{j,i} \equiv 0 \pmod p$ in the presence of nonzero couplings to other blocks does **not** imply $\operatorname{rk}(BA) < 64$ (witnessed on `H8` rank `44` over $\mathbb{F}_7$ at seed `107`, which contains the singular principal minor $\begin{pmatrix} 1 & 2 \\ 4 & 1 \end{pmatrix} \pmod 7$ while $\operatorname{rk}(AB) = \operatorname{rk}(BA) = 64$); penalizing $(BA)_{i,j}(BA)_{j,i} \equiv 1 \pmod p$ in [`Loop.cs`](../../src/LiveModularOrbit/Loop.cs) and re-dualizing all three vertices on cloned blocks is therefore an anti-cloning heuristic rather than a characterization of rank deficiency. Even when $\det A \ne 0$, $\Psi_U(P) - I_{64} = AB - I_{64} = A(BA - I_{64})A^{-1}$ preserves rank and spectrum rather than Hamming sparsity $\|\cdot\|_0$, motivating independent `FullFeasible` (`(16, 16, 16)` spans, `(R, R, R)` paired ranks, and `(64, 64, 64)` matrix-rank sums) tensor records (`FeasibleMinTensor`) and discounted loop-only rewards. During subsequent mode refinement ([`RankLivePrime.cs`](../../src/RankLivePrime.cs)), whenever paired columns drop rank to $\operatorname{rk}(L^{(b)} \odot L^{(c)}) = R' < R$ on pivot set $S$, absorbing dependent third legs preserves $P$ and $\mathcal{R} = T_4 - P$ entrywise while freeing $R - R'$ slots: either $\mathcal{R} \in \operatorname{span}\{L_s^{(b)} \otimes L_s^{(c)}\}_{s \in S} \otimes \mathbb{F}_p^{16}$ (yielding an immediate linear solution of $T_4$ at rank $\le R'$) or refilling freed slots and non-pivot rank-one rows restores paired rank $R$ and matrix-rank sums $\ge 64$.*

---

## 4. Exhaustive replacement lower bounds and arithmetic stabilizer obstructions

**Theorem 4 (Exhaustive 10- and 11-product local replacement bounds).** *Fixing the complementary products of a $47$-product candidate and permitting arbitrary replacements on any $k$ chosen product slots over $\mathbb{F}_p$ (and therefore over $\mathbb{Z}_{(p)} \subset \mathbb{Q}$ for good-reduction lifts):*

1. *The archived $1$-error $\mathbb{F}_7$ defect leader (residual $E_{0,0} \otimes E_{0,2} \otimes E_{2,0}$) and both late prime-lane $3$-error leaders (`Prime lane F7 Skew` over $\mathbb{F}_7$ and `Prime lane F11 Split` over $\mathbb{F}_{11}$) require **at least $10$ changed products**: all $\binom{47}{9} = \mathbf{1,362,649,145}$ nine-product subsets per candidate are excluded via modulo-residual flattenings and projected three-slice skew matrices.*
2. *Both protected $\mathbb{F}_7$ three-error partial algorithms (`Protected F7 Split` and `Protected F7 Skew`) require **at least $11$ changed products** over $\mathbb{F}_7$: across all $\binom{47}{10} = \mathbf{5,178,066,751}$ ten-product subsets per candidate, projected flattening and three-slice skew bounds eliminate all but $47$ (`Split`) and $48$ (`Skew`) subsets, and every remaining subset is eliminated over all $7^3 = 343$ projected rank-one slice substitutions.*

**Theorem 5 (Arithmetic denominator and parity obstructions on symmetric lower-rank layouts).** *The trace argument applies to any finite symmetry group preserving the trace functional, including the cyclic layouts. Parts 2 and 3 use the signed maps of [`src/RankOrbitSeeds.json`](../../src/RankOrbitSeeds.json).*

1. **3-adic denominator requirement (`Cycle 45`, `A4 45`, `SkewS3 42`):** *Whenever $3 \mid |O_b|$ for every orbit $O_b$ in a $G$-invariant rational decomposition of $T_4$, invariance of $\operatorname{tr}(U_r V_r W_r)$ on each orbit implies $\sum_{b} |O_b| \operatorname{tr}_b = \operatorname{tr}(T_4) = 64$. Because $64 \equiv 1 \not\equiv 0 \pmod 3$, **no integral or $\mathbb{Z}_{(3)}$-rational solution exists**; at least one orbit has a product trace with denominator divisible by $3$ (motivating the $\tfrac{1}{3} \bmod p$ seed weights over $p \in \{7, 11, 13\}$).*
2. **2-adic $H_8$ stabilizer obstruction:** *In the projective order-$8$ group $H_8 = \langle g_{17}, g_{18}, g_{16} \rangle$, a nonidentity diagonal sign element stabilizes every one of the $64$ unit coordinates of $T_4$ with sign $+1$, pairing equal contributions inside every free $H_8$-orbit and ruling out a termwise $\mathbb Z_{(2)}$-integral formula **consisting entirely of free orbits**. Stabilized orbits need not give this pairing.*
3. **Anticommuting projective involutions exclude odd ranks:** *Among the $19$ nonidentity projective involutions in the order-$32$ seed group ($128$ signed lifts), $6$ square to $-I_{16}$ on two coefficient spaces (admitting no fixed rank-one line over $\mathbb{Q}$, $\mathbb{F}_7$, or $\mathbb{F}_{11}$), and **$60$ unordered pairs anticommute on at least one leg** ($g h = -h g$ on $\mathbb{F}^{16}$). Because anticommuting operators in $\operatorname{char}(\mathbb{F}) \ne 2$ share no common eigenline, every orbit of such a $2$-group has even size, ruling out odd total ranks (such as $R = 47$ or $45$) for decompositions invariant under those $2$-groups.*

> [!NOTE]
> Theorems 4 and 5 apply to the specified archived parents and $G$-invariant orbit layouts, respectively; they impose no lower bound on unrestricted asymmetric rational decompositions at rank $47$ or lower.

---

## Verification

**Reproducible computational certificates.** The profile and loop checks cover the partial identities and reference structures. The drop controls check the solver on constructed examples. **Archived computational exclusions.** Theorem 4 requires the saved parents and exhaustive subset tests in the [campaign record](../../tools/Rank47/README.md). The controls below do not repeat those traversals.

**Separate group enumeration for Theorem 5(3).** Form the signed permutations on the three 16-dimensional coefficient spaces using maps 2 through 18 inclusive, indexed from zero, in [the seed file](../../src/RankOrbitSeeds.json). Close under composition to obtain 128 lifts. Identify lifts up to three leg signs with product one. In the 32 classes, take the 19 nonidentity elements whose square is projectively trivial. Six have signed square different from the identity. For each unordered pair, compare the two compositions on all 16 coordinates of each leg. Count the pair once if the two compositions are negatives on any entire leg. This gives 60 pairs. The commands below check the subgroup layouts separately.

Run from the repository root with the `.NET 11` SDK:

```sh
dotnet run --file tools/Rank47/Corrections/Profiles.cs
dotnet run --file tools/Rank47/Corrections/Loops.cs
dotnet run --project tools/ChecksOrbits -- --drops
dotnet run --project tools/ChecksDefect -- --loops
```
