# Local $\langle 2, 2, 2 \rangle$ factor conciseness, paired-column Winograd rank, co-loop replacement covers, and $27$-partition residual floors

This document states and proves a **three-level hierarchy of local necessary conditions, single-step replacement-window matroid covers, and global disjoint-partition residual error floors** across the $216$ coordinate-pair restrictions $T_4 \twoheadrightarrow \langle 2, 2, 2 \rangle$, valid over **every field $\mathbb{F}$**.

These results strictly strengthen the scalar active-product cardinality bound $|A_b(P)| \ge 7$ in [`subtensor-2x2x2-deficits-and-frozen-core-obstruction.md`](subtensor-2x2x2-deficits-and-frozen-core-obstruction.md) and explain why all $20$ activity-passing (`0 / 216` active-deficit) lower-rank candidates from the four-hour `--skip-47` campaign remained algebraically obstructed from computing $T_4$.

For Winograd's external rank-$7$ theorem on $2 \times 2$ matrix multiplication ($R_{\mathbb{F}}(\langle 2, 2, 2 \rangle) = 7$ over every field $\mathbb{F}$), see [`docs/known-bounds-and-foundations.md`](../known-bounds-and-foundations.md#4-rectangular-bounds-koszul-flattenings-and-shifted-chain-extraction).

---

## 1. Local $4$-dimensional conciseness, double-$I_4$ block floors, and $27$-partition global error floors

Let $T_4 = \sum_{i,j,k \in \{0,1,2,3\}} E_{ij} \otimes E_{jk} \otimes E_{ki} \in \mathbb{F}^{16} \otimes \mathbb{F}^{16} \otimes \mathbb{F}^{16}$ over an arbitrary field $\mathbb{F}$. For each of the $6^3 = 216$ triples of $2$-element index subsets $b = (I, J, K) \in \binom{\{0, 1, 2, 3\}}{2}^3$, write

$$
u_{b,r}^{(0)} = \pi_{I \times J}(L_r^{(0)}) \in \mathbb{F}^4, \qquad u_{b,r}^{(1)} = \pi_{J \times K}(L_r^{(1)}) \in \mathbb{F}^4, \qquad u_{b,r}^{(2)} = \pi_{K \times I}(L_r^{(2)}) \in \mathbb{F}^4
$$

for the vectorized $2 \times 2$ projections of product $r \in \{1, \dots, R\}$ of a candidate $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$, and let $A_b(P) = \{r : u_{b,r}^{(0)} \ne 0 \wedge u_{b,r}^{(1)} \ne 0 \wedge u_{b,r}^{(2)} \ne 0\}$ be the active product set on block $b$, so that $\Pi_b(P) = \sum_{r \in A_b(P)} u_{b,r}^{(0)} \otimes u_{b,r}^{(1)} \otimes u_{b,r}^{(2)} \in \mathbb{F}^4 \otimes \mathbb{F}^4 \otimes \mathbb{F}^4$.

For each mode $a \in \{0, 1, 2\}$, define the **local $4$-dimensional leg span** and **local $4 \times 16$ flattening rank**:

$$
s_{b,a}(P) = \dim_{\mathbb{F}} \operatorname{span}\bigl\{u_{b,r}^{(a)} : r \in A_b(P)\bigr\} \in \{0, 1, 2, 3, 4\}, \qquad r_{b,a}(P) = \operatorname{rk}_{4 \times 16}\bigl((\Pi_b(P))_{(a)}\bigr) \le s_{b,a}(P).
$$

**Theorem 1 (Local $4$-dimensional conciseness, double-$I_4$ single-block floor, and $27$-partition global error floor).** *Over every field $\mathbb{F}$, for every candidate $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$:*

1. **Dual-frame local conciseness:** *If $P = T_4$, then $r_{b,a}(P^{(H)}) = s_{b,a}(P^{(H)}) = 4$ for every block $b \in \{1, \dots, 216\}$, every mode $a \in \{0, 1, 2\}$, and every gauge triple $H = (H_0, H_1, H_2) \in \operatorname{GL}_4(\mathbb{F})^{\times 3}$ acting via $\widetilde{L}_r^{(a)} = H_a L_r^{(a)} H_{(a+1)\bmod 3}^{-1}$.*
2. **Tight double-$I_4$ single-block residual sparsity floor:** *On every block $b \in \{1, \dots, 216\}$,*

$$
\|\Pi_b(T_4 - P)\|_0 \;\ge\; 2\Bigl(4 - \min_{a \in \{0, 1, 2\}} r_{b,a}(P)\Bigr) \;\ge\; 2\Bigl(4 - \min_{a \in \{0, 1, 2\}} s_{b,a}(P)\Bigr),
$$

   *and this bound is sharp for every value $\min_a s_{b,a}(P) \in \{0, 1, 2, 3, 4\}$.*
3. **$27$-partition global disjoint-subtensor error floor:** *Each of the $3$ partitions of $\{0, 1, 2, 3\}$ into two complementary $2$-element subsets ($\{0,1\} \sqcup \{2,3\}$, $\{0,2\} \sqcup \{1,3\}$, $\{0,3\} \sqcup \{1,2\}$) on the three matrix indices $(i, j, k)$ yields $3^3 = 27$ partitions $\pi = (I_0 \sqcup I_1,\, J_0 \sqcup J_1,\, K_0 \sqcup K_1)$. For each $\pi$, the $8$ blocks $\{b_{\epsilon} = I_{\epsilon_0} \times J_{\epsilon_1} \times K_{\epsilon_2} : \epsilon = (\epsilon_0, \epsilon_1, \epsilon_2) \in \{0, 1\}^3\}$ occupy $8 \times 64 = 512$ pairwise disjoint entries of $\mathbb{F}^{4096}$. Consequently,*

$$
\|T_4 - P\|_0 \;\ge\; \max_{1 \le \pi \le 27} \;\sum_{\epsilon \in \{0, 1\}^3} \max\!\Bigl(\mathbf{1}_{\Pi_{b_{\epsilon}}(P) \ne T_2},\; 2\bigl(4 - \min_{a \in \{0, 1, 2\}} s_{b_{\epsilon}, a}(P)\bigr)\Bigr).
$$

*Proof.* (1) By cyclic symmetry of $\operatorname{tr}(XYZ)$, it suffices to take $a = 0$ on $b = I \times J \times K$ with $K = \{k_0, k_1\}$ ($k_0 \ne k_1$). In the mode-$0$ flattening $F = (\Pi_b(P))_{(0)} \in \mathbb{F}^{4 \times 16}$, rows are indexed by $(i, j) \in I \times J$ and columns by $((j', k'), (k'', i')) \in (J \times K) \times (K \times I)$. Because $F = \sum_{r \in A_b(P)} u_{b,r}^{(0)} (u_{b,r}^{(1)} \otimes u_{b,r}^{(2)})^{\mathsf{T}}$, every column of $F$ lies in $\operatorname{span}\{u_{b,r}^{(0)} : r \in A_b(P)\}$, so $r_{b,0}(P) = \operatorname{rk}(F) \le s_{b,0}(P) \le 4$. For each $m \in \{0, 1\}$, define the $4$-element column subset

$$
C_m = \bigl\{\bigl((j, k_m),\, (k_m, i)\bigr) : (i, j) \in I \times J\bigr\}.
$$

Because the second index of the first factor is $k_0$ on $C_0$ and $k_1 \ne k_0$ on $C_1$, $C_0 \cap C_1 = \varnothing$. Ordering rows and $C_m$ in the same $(i, j) \in I \times J$ order, $(\Pi_b(T_4))_{(0)}|_{C_m}$ has $(i, j), (i', j')$ entry $\delta_{j, j'} \delta_{i, i'}$, which is the $4 \times 4$ identity matrix $I_4$. In particular, when $P = T_4$ (hence $P^{(H)} = T_4$), $4 = \operatorname{rk}(I_4) \le r_{b,0}(P^{(H)}) \le s_{b,0}(P^{(H)}) \le 4$.

(2) For each $m \in \{0, 1\}$, $F|_{C_m} \in \mathbb{F}^{4 \times 4}$ is a submatrix of $F$, so $\operatorname{rk}(F|_{C_m}) \le \operatorname{rk}(F) = r_{b,0}(P) \le s_{b,0}(P)$. Since every nonzero entry of $I_4 - F|_{C_m}$ lies in a single row and column, $\operatorname{rk}(I_4 - F|_{C_m}) \le \|I_4 - F|_{C_m}\|_0$, and rank subadditivity gives

$$
4 = \operatorname{rk}(I_4) \le \operatorname{rk}(F|_{C_m}) + \operatorname{rk}(I_4 - F|_{C_m}) \le r_{b,0}(P) + \|I_4 - F|_{C_m}\|_0 \implies \|I_4 - F|_{C_m}\|_0 \ge 4 - r_{b,0}(P).
$$

Because $C_0$ and $C_1$ are disjoint column sets of $(\Pi_b(T_4 - P))_{(0)}$,

$$
\|\Pi_b(T_4 - P)\|_0 \;\ge\; \|I_4 - F|_{C_0}\|_0 + \|I_4 - F|_{C_1}\|_0 \;\ge\; 2\bigl(4 - r_{b,0}(P)\bigr) \;\ge\; 2\bigl(4 - s_{b,0}(P)\bigr).
$$

Maximizing over $a \in \{0, 1, 2\}$ proves the inequality. Sharpness for every $d \in \{0, 1, 2, 3, 4\}$ is witnessed by keeping only the $2d$ schoolbook unit products $E_{ij} \otimes E_{jk} \otimes E_{ki}$ on $b$ for $d$ chosen pairs $(i, j) \in I \times J$ and both $k \in K$: then $s_{b,0} = r_{b,0} = d$ and $\|\Pi_b(T_4 - P)\|_0 = 2(4 - d)$.

(3) Fix $\pi = (I_0 \sqcup I_1,\, J_0 \sqcup J_1,\, K_0 \sqcup K_1)$. Any tensor coordinate $((i, j), (j', k), (k', i'))$ appearing in $\Pi_{b_{\epsilon}}$ satisfies $(i, j) \in I_{\epsilon_0} \times J_{\epsilon_1}$, $(j', k) \in J_{\epsilon_1} \times K_{\epsilon_2}$, and $(k', i') \in K_{\epsilon_2} \times I_{\epsilon_0}$, which uniquely determines $(\epsilon_0, \epsilon_1, \epsilon_2) \in \{0, 1\}^3$ because $I_0 \cap I_1 = J_0 \cap J_1 = K_0 \cap K_1 = \varnothing$. Thus the $8$ blocks $\{b_{\epsilon}\}_{\epsilon \in \{0,1\}^3}$ are coordinate-disjoint in $\mathbb{F}^{4096}$, so $\|T_4 - P\|_0 \ge \sum_{\epsilon \in \{0,1\}^3} \|\Pi_{b_{\epsilon}}(T_4 - P)\|_0$, and each summand is bounded below by $\max(\mathbf{1}_{\Pi_{b_{\epsilon}}(P) \ne T_2},\, 2(4 - \min_a s_{b_{\epsilon}, a}(P)))$ by (2). $\square$

---

## 2. Local $16$-dimensional paired-column Winograd rank and monotone co-loop matroid replacement covers

Even when $|A_b(P)| \ge 7$ and $s_{b,0}(P) = s_{b,1}(P) = s_{b,2}(P) = 4$ hold on block $b$, active products whose restricted outer products $u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} \in \mathbb{F}^{16}$ are linearly dependent collapse to fewer than $7$ effective products on block $b$.

For each block $b \in \{1, \dots, 216\}$ and mode $a \in \{0, 1, 2\}$ (with $b' = (a + 1) \bmod 3$ and $c' = (a + 2) \bmod 3$), define the **local $16$-dimensional paired-column rank**:

$$
\rho_{b,a}(P) = \operatorname{rk}_{\mathbb{F}}\Bigl\{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} \in \mathbb{F}^{16} : r \in A_b(P)\Bigr\} \;\le\; \min\bigl(|A_b(P)|,\, 16\bigr).
$$

Let $C_{b,a}(P) \subseteq A_b(P)$ denote the set of **co-loops (bridges)** of the linear matroid $\mathcal{M}_{b,a}(P) = \{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} : r \in A_b(P)\}$—namely those $r \in A_b(P)$ such that $\operatorname{rk}_{\mathcal{M}_{b,a}(P)}(A_b(P) \setminus \{r\}) = \rho_{b,a}(P) - 1$—and let $L_{b,a}(P) \subseteq A_b(P)$ denote the set of co-loops of the $4$-dimensional leg matroid $\mathcal{N}_{b,a}(P) = \{u_{b,r}^{(a)} \in \mathbb{F}^4 : r \in A_b(P)\}$.

**Theorem 2 (Local paired-column Winograd bound, strict hierarchy, and monotone co-loop replacement-window covers).** *Over every field $\mathbb{F}$:*

1. **Local paired-column Winograd bound and strict separation:** *For every block $b \in \{1, \dots, 216\}$, $R_{\mathbb{F}}(\Pi_b(P)) \le \min_{a \in \{0, 1, 2\}} \rho_{b,a}(P)$. Consequently, if $P = T_4$, then $\rho_{b,a}(P^{(H)}) \ge 7$ for all $b \in \{1, \dots, 216\}$, $a \in \{0, 1, 2\}$, and $H \in \operatorname{GL}_4(\mathbb{F})^{\times 3}$. In particular, $\rho_{b,a}(P) < 7$ forces $\Pi_b(P) \ne T_2$ (contributing $\mathbf{1}_{\min_a \rho_{b_{\epsilon}, a}(P) < 7}$ to Theorem 1(3)), and this condition is **strictly stronger** than the conjunction of $|A_b(P)| \ge 7$ and $s_{b,0}(P) = s_{b,1}(P) = s_{b,2}(P) = 4$.*
2. **Monotone co-loop matroid replacement-window covers:** *Suppose $P$ is modified on a product subset $S \subseteq \{1, \dots, R\}$ (holding untouched products $S^c$ fixed) to yield an exact decomposition $P^{\star} = T_4$ over $\mathbb{F}$. Then for every block $b \in \{1, \dots, 216\}$, every mode $a \in \{0, 1, 2\}$, and every frame $H \in \operatorname{GL}_4(\mathbb{F})^{\times 3}$:*

$$
\bigl|S \setminus C_{b,a}(P^{(H)})\bigr| \;\ge\; 7 - \rho_{b,a}(P^{(H)}) \qquad\text{and}\qquad \bigl|S \setminus L_{b,a}(P^{(H)})\bigr| \;\ge\; 4 - s_{b,a}(P^{(H)}).
$$

   *Both inequalities are monotone under supersets ($S \subseteq S' \implies |S' \setminus C| \ge |S \setminus C|$), remain non-vacuous whenever $\rho_{b,a} < 7$ or $s_{b,a} < 4$ even if $|A_b| \ge 7$, and specialize to Proposition 1(2) of [`subtensor-2x2x2-deficits-and-frozen-core-obstruction.md`](subtensor-2x2x2-deficits-and-frozen-core-obstruction.md) ($|S \setminus A_b| \ge 7 - |A_b|$) whenever $\rho_{b,a}(P) = |A_b(P)|$.*

*Proof.* (1) Choose a $\rho$-element column basis $B \subseteq A_b(P)$ ($\rho = \rho_{b,a}(P)$) for $\operatorname{span}\{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} : r \in A_b(P)\}$. Writing each remaining vector $u_{b,s}^{(b')} \otimes u_{b,s}^{(c')}$ ($s \in A_b(P) \setminus B$) as $\sum_{r \in B} \alpha_{r,s}\, (u_{b,r}^{(b')} \otimes u_{b,r}^{(c')})$ and collecting coefficients on leg $a$ expresses

$$
\Pi_b(P) = \sum_{r \in B} \Biggl(u_{b,r}^{(a)} + \sum_{s \in A_b(P) \setminus B} \alpha_{r,s}\, u_{b,s}^{(a)}\Biggr) \otimes u_{b,r}^{(b')} \otimes u_{b,r}^{(c')}
$$

as a sum of at most $|B| = \rho_{b,a}(P)$ simple tensors (noting only that $u_{b,r}^{(b')} \otimes u_{b,r}^{(c')}$ is already a simple tensor in $\mathbb{F}^4 \otimes \mathbb{F}^4$). Hence $R_{\mathbb{F}}(\Pi_b(P)) \le \rho_{b,a}(P)$. When $P = T_4$, $R_{\mathbb{F}}(\Pi_b(P^{(H)})) = R_{\mathbb{F}}(\langle 2, 2, 2 \rangle) = 7$ by [Winograd (1971)](https://doi.org/10.1016/0024-3795(71)90009-7), forcing $\rho_{b,a}(P^{(H)}) \ge 7$.

For strict separation over any field $\mathbb{F}$, let $\{e_0, e_1, e_2, e_3\}$ be the standard basis of $\mathbb{F}^4$ on block $b_0$ and take $8$ active products:

$$
\begin{aligned}
P_r &= e_r \otimes e_r \otimes e_r \quad (r = 0, 1, 2, 3), \\
P_{4+m} &= (e_0 + (m+1) e_1) \otimes e_0 \otimes e_1 \quad (m = 0, 1, 2, 3 \text{ with distinct scalars, or } e_{m} \otimes e_0 \otimes e_1).
\end{aligned}
$$

Using $P_{4+m} = e_m \otimes e_0 \otimes e_1$ ($m = 0, 1, 2, 3$), all $8$ products have three nonzero legs ($|A_{b_0}| = 8 \ge 7$) and $s_{b_0, 0} = s_{b_0, 1} = s_{b_0, 2} = 4$ (since $P_0, P_1, P_2, P_3$ already span $\mathbb{F}^4$ on all three modes), yet $\{u_{b_0, r}^{(1)} \otimes u_{b_0, r}^{(2)} : r = 0, \dots, 7\} = \{e_0 \otimes e_0,\, e_1 \otimes e_1,\, e_2 \otimes e_2,\, e_3 \otimes e_3,\, e_0 \otimes e_1\}$ spans only dimension $\rho_{b_0, 0} = 5 < 7$ (verified in [`Subproblems216.cs`](../../tools/Rank47/Corrections/Subproblems216.cs)).

(2) In any vector matroid $\mathcal{M}$ of rank $\rho$ on ground set $A$ with co-loop set $C \subseteq A$, $\mathcal{M} = \mathcal{M}|_C \oplus \mathcal{M}|_{A \setminus C}$ where $\operatorname{rk}_{\mathcal{M}}(C) = |C|$ and $\operatorname{rk}_{\mathcal{M}}(A \setminus C) = \rho - |C|$. Hence for every $S \subseteq \{1, \dots, R\}$,

$$
\operatorname{rk}_{\mathcal{M}}(A \setminus S) = |C \setminus S| + \operatorname{rk}_{\mathcal{M}}\bigl((A \setminus C) \setminus S\bigr) \le (|C| - |C \cap S|) + (\rho - |C|) = \rho - |C \cap S|.
$$

If $P^{\star} = T_4$ agrees with $P$ on $S^c$ (and therefore $P^{\star (H)} = T_4$ agrees with $P^{(H)}$ on $S^c$), then $\Pi_b(P^{\star (H)}) = \sum_{r \in A_b(P^{(H)}) \setminus S} \Pi_b(P_r^{(H)}) + \sum_{r \in S} \Pi_b(P_r^{\star (H)})$. By the absorption argument of (1) applied to $A_b(P^{(H)}) \setminus S$, the first sum has tensor rank at most $\operatorname{rk}_{\mathcal{M}_{b,a}(P^{(H)})}(A_b(P^{(H)}) \setminus S) \le \rho_{b,a}(P^{(H)}) - |C_{b,a}(P^{(H)}) \cap S|$, while the second sum has tensor rank at most $|S|$. Subadditivity of tensor rank gives

$$
7 = R_{\mathbb{F}}(T_2) \le \bigl(\rho_{b,a}(P^{(H)}) - |C_{b,a}(P^{(H)}) \cap S|\bigr) + |S| = \rho_{b,a}(P^{(H)}) + \bigl|S \setminus C_{b,a}(P^{(H)})\bigr|.
$$

Similarly, $\mathbb{F}^4 = \operatorname{span}\{u_{b,r}^{(a)}(P^{\star (H)}) : r \in A_b(P^{\star (H)})\} \subseteq \operatorname{span}\{u_{b,r}^{(a)}(P^{(H)}) : r \in A_b(P^{(H)}) \setminus S\} + \operatorname{span}\{u_{b,r}^{(a)}(P^{\star (H)}) : r \in S\}$ gives

$$
4 \le \bigl(s_{b,a}(P^{(H)}) - |L_{b,a}(P^{(H)}) \cap S|\bigr) + |S| = s_{b,a}(P^{(H)}) + \bigl|S \setminus L_{b,a}(P^{(H)})\bigr|. \qquad \square
$$

---

## 3. Empirical audit on `rank48.json` and the four-hour lower-rank leaders

Exact evaluation across all $216$ $\langle 2, 2, 2 \rangle$ restrictions confirms that [`fixtures/rank48.json`](../../fixtures/rank48.json) passes all three levels over $\mathbb{Q}$, $\mathbb{F}_7$, $\mathbb{F}_{11}$, and $\mathbb{F}_{13}$ (`0` activity-deficient, `0` span-deficient, `0` paired-deficient, `216 / 216` exact blocks, attaining $\min_{b,a} \rho_{b,a} = 7$ with equality), whereas every `0 / 216` activity-passing leader from the four-hour lower-rank campaign fails Theorems 1 and 2:

| Candidate | Errors | Activity-deficient ($|A_b| < 7$) | $4\text{D}$ span-deficient ($\min_a s_{b,a} < 4$) | $16\text{D}$ paired-deficient ($\min_a \rho_{b,a} < 7$) | Exact $\langle 2, 2, 2 \rangle$ blocks | $27$-partition error floor |
|---|---:|---:|---:|---:|---:|---:|
| `fixtures/rank48.json` ($\mathbb{Q}, \mathbb{F}_7, \mathbb{F}_{11}, \mathbb{F}_{13}$) | $0$ | $0 / 216$ | $0 / 216$ ($\min = 4$) | $0 / 216$ ($\min = 7$) | $216 / 216$ | $0$ |
| R46 $\mathbb{F}_{11}$ `orbit/Skew` (`BlockBest`) | $28$ | $0 / 216$ | $10 / 216$ ($\min = 3$) | $15 / 216$ ($\min = 6$) | $89 / 216$ | $2$ |
| R45 $\mathbb{F}_7$ `orbit/SkewS3` (`BlockBest`) | $69$ | $0 / 216$ | $70 / 216$ ($\min = 2$) | $106 / 216$ ($\min = 4$) | $4 / 216$ | $10$ |
| R44 $\mathbb{F}_7$ `loop/H8` (`BlockBest`, $\min |A_b| = 8$) | $44$ | $0 / 216$ | $76 / 216$ ($\min = 1$) | $120 / 216$ ($\min = 2$) | $28 / 216$ | $16$ |
| R43 $\mathbb{F}_{13}$ `orbit/Skew` (`BlockBest`) | $67$ | $0 / 216$ | $70 / 216$ ($\min = 2$) | $119 / 216$ ($\min = 3$) | $1 / 216$ | $8$ |

Notice that on all four `0 / 216` activity-passing lower-rank leaders, **between $5$ and $49$ additional blocks pass both $|A_b| \ge 7$ and $s_{b,0} = s_{b,1} = s_{b,2} = 4$ while failing Theorem 2(1)'s local paired-column Winograd test $\rho_{b,a} \ge 7$**.

> [!IMPORTANT]
> **Scope limitation.** Like Proposition 1 of [`subtensor-2x2x2-deficits-and-frozen-core-obstruction.md`](subtensor-2x2x2-deficits-and-frozen-core-obstruction.md), the block projections $\Pi_b$ are coordinate-dependent per frame (evaluated across both the active working frame and the unsheared pre-`SparseOrbit` frame `BasisInv` in [`RankSubproblems.cs`](../../src/RankSubproblems.cs)), and Theorem 2(2) constrains single-step modifications on $S$ holding $S^c$ fixed. Neither theorem establishes any unrestricted lower bound on $R_{\mathbb{Q}}(T_4)$ or $R_{\mathbb{F}_p}(T_4)$.

---

## Verification

Run on CPU from a fresh checkout with the `.NET 11` SDK:

```sh
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --project tools/ChecksDefect -- --lower
dotnet run --project tools/ChecksDefect -- --prime
```
