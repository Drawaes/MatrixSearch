# Local $\langle 2, 2, 2 \rangle$ factor conciseness, paired-column Winograd rank, single-pass editable-leg cuts, and 27-partition residual floors

This document states and proves **complementary local necessary conditions, strengthened single-block and 27-partition disjoint-subtensor residual error floors, monotone co-loop matroid replacement covers, and editable-leg/lock-aware single-pass reachability cuts** across the $216$ coordinate-pair restrictions $T_4 \twoheadrightarrow \langle 2, 2, 2 \rangle$, valid over **every field** $\mathbb{F}$.

These results strengthen the scalar active-product cardinality bound $|A_b(P)| \ge 7$ in [`subtensor-2x2x2-deficits-and-frozen-core-obstruction.md`](subtensor-2x2x2-deficits-and-frozen-core-obstruction.md) in two mutually independent directions and explain why all $20$ activity-passing (`0 / 216` active-deficit) lower-rank candidates from the four-hour `--skip-47` campaign remained algebraically obstructed from computing $T_4$.

For Winograd's external rank-7 theorem on $2 \times 2$ matrix multiplication ($R_{\mathbb{F}}(\langle 2, 2, 2 \rangle) = 7$ over every field $\mathbb{F}$), see [`docs/known-bounds-and-foundations.md`](../known-bounds-and-foundations.md#4-rectangular-bounds-two-by-two-subproblems-koszul-flattenings-and-shifted-chain-extraction).

---

## 1. Local 4-dimensional conciseness and double $I_4$ single-block sparsity floors

Let $T_4 = \sum_{i,j,k \in \{0,1,2,3\}} E_{ij} \otimes E_{jk} \otimes E_{ki} \in \mathbb{F}^{16} \otimes \mathbb{F}^{16} \otimes \mathbb{F}^{16}$ over an arbitrary field $\mathbb{F}$. For each of the $6^3 = 216$ triples of 2-element index subsets $b = (I, J, K) \in \binom{\{0, 1, 2, 3\}}{2}^3$, write

$$
u_{b,r}^{(0)} = \pi_{I \times J}(L_r^{(0)}) \in \mathbb{F}^4, \qquad u_{b,r}^{(1)} = \pi_{J \times K}(L_r^{(1)}) \in \mathbb{F}^4, \qquad u_{b,r}^{(2)} = \pi_{K \times I}(L_r^{(2)}) \in \mathbb{F}^4
$$

for the vectorized $2 \times 2$ projections of product $r \in \{1, \dots, R\}$ of a candidate $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$, and let $A_b(P) = \{r : u_{b,r}^{(0)} \ne 0 \wedge u_{b,r}^{(1)} \ne 0 \wedge u_{b,r}^{(2)} \ne 0\}$ be the active product set on block $b$, so that $\Pi_b(P) = \sum_{r \in A_b(P)} u_{b,r}^{(0)} \otimes u_{b,r}^{(1)} \otimes u_{b,r}^{(2)} \in \mathbb{F}^4 \otimes \mathbb{F}^4 \otimes \mathbb{F}^4$.

For each mode $a \in \{0, 1, 2\}$, define the **local 4-dimensional leg span** and **local $4 \times 16$ flattening rank**:

$$
s_{b,a}(P) = \dim_{\mathbb{F}} \mathrm{span}\bigl\{u_{b,r}^{(a)} : r \in A_b(P)\bigr\} \in \{0, 1, 2, 3, 4\}, \qquad r_{b,a}(P) = \mathrm{rk}_ {4 \times 16}\bigl((\Pi_b(P))_ {(a)}\bigr) \le s_{b,a}(P).
$$

**Theorem 1 (Local 4-dimensional conciseness and tight double $I_4$ single-block floor).** Over every field $\mathbb{F}$, for every candidate $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$:

1. **Dual-frame local conciseness:** If $P = T_4$, then $r_{b,a}(P^{(H)}) = s_{b,a}(P^{(H)}) = 4$ for every block $b \in \{1, \dots, 216\}$, every mode $a \in \{0, 1, 2\}$, and every gauge triple $H = (H_0, H_1, H_2) \in \mathrm{GL}_ 4(\mathbb{F})^{\times 3}$ acting via $\widetilde{L}_ r^{(a)} = H_a L_r^{(a)} H_{(a+1)\bmod 3}^{-1}$.
2. **Tight double $I_4$ single-block residual sparsity floor:** On every block $b \in \{1, \dots, 216\}$,

$$
\|\Pi_b(T_4 - P)\|_ 0 \;\ge\; 2\Bigl(4 - \min_{a \in \{0, 1, 2\}} r_{b,a}(P)\Bigr) \;\ge\; 2\Bigl(4 - \min_{a \in \{0, 1, 2\}} s_{b,a}(P)\Bigr),
$$

and this bound is sharp for every value $\min_a s_{b,a}(P) \in \{0, 1, 2, 3, 4\}$.

*Proof.* (1) By cyclic symmetry of $\mathrm{tr}(XYZ)$, it suffices to take $a = 0$ on $b = I \times J \times K$ with $K = \{k_0, k_1\}$ $(k_0 \ne k_1)$. In the mode-0 flattening $F = (\Pi_b(P))_ {(0)} \in \mathbb{F}^{4 \times 16}$, rows are indexed by $(i, j) \in I \times J$ and columns by $((j', k'), (k'', i')) \in (J \times K) \times (K \times I)$. Because $F = \sum_{r \in A_b(P)} u_{b,r}^{(0)} (u_{b,r}^{(1)} \otimes u_{b,r}^{(2)})^{\mathsf{T}}$, every column of $F$ lies in $\mathrm{span}\{u_{b,r}^{(0)} : r \in A_b(P)\}$, so $r_{b,0}(P) = \mathrm{rk}(F) \le s_{b,0}(P) \le 4$. For each $m \in \{0, 1\}$, define the 4-element column subset

$$
C_m = \bigl\{\bigl((j, k_m),\, (k_m, i)\bigr) : (i, j) \in I \times J\bigr\}.
$$

Because the second index of the first factor is $k_0$ on $C_0$ and $k_1 \ne k_0$ on $C_1$, $C_0 \cap C_1 = \varnothing$. Ordering rows and $C_m$ in the same $(i, j) \in I \times J$ order, $(\Pi_b(T_4))_ {(0)}|_ {C_m}$ has $(i, j), (i', j')$ entry $\delta_{j, j'} \delta_{i, i'}$, which is the $4 \times 4$ identity matrix $I_4$. In particular, when $P = T_4$ (hence $P^{(H)} = T_4$), $4 = \mathrm{rk}(I_4) \le r_{b,0}(P^{(H)}) \le s_{b,0}(P^{(H)}) \le 4$.

(2) For each $m \in \{0, 1\}$, $F|_ {C_m} \in \mathbb{F}^{4 \times 4}$ is a submatrix of $F$, so $\mathrm{rk}(F|_ {C_m}) \le \mathrm{rk}(F) = r_{b,0}(P) \le s_{b,0}(P)$. Since every nonzero entry of $I_4 - F|_ {C_m}$ lies in a single row and column, $\mathrm{rk}(I_4 - F|_ {C_m}) \le \|I_4 - F|_ {C_m}\|_ 0$, and rank subadditivity gives

$$
4 = \mathrm{rk}(I_4) \le \mathrm{rk}(F|_ {C_m}) + \mathrm{rk}(I_4 - F|_ {C_m}) \le r_{b,0}(P) + \|I_4 - F|_ {C_m}\|_ 0 \implies \|I_4 - F|_ {C_m}\|_ 0 \ge 4 - r_{b,0}(P).
$$

Because $C_0$ and $C_1$ are disjoint column sets of $(\Pi_b(T_4 - P))_ {(0)}$,

$$
\|\Pi_b(T_4 - P)\|_ 0 \;\ge\; \|I_4 - F|_ {C_0}\|_ 0 + \|I_4 - F|_ {C_1}\|_ 0 \;\ge\; 2\bigl(4 - r_{b,0}(P)\bigr) \;\ge\; 2\bigl(4 - s_{b,0}(P)\bigr).
$$

Maximizing over $a \in \{0, 1, 2\}$ proves the inequality. Sharpness for every $d \in \{0, 1, 2, 3, 4\}$ is witnessed by keeping only the $2d$ schoolbook unit products $E_{ij} \otimes E_{jk} \otimes E_{ki}$ on $b$ for $d$ chosen pairs $(i, j) \in I \times J$ and both $k \in K$: then $s_{b,0} = r_{b,0} = d$ and $\|\Pi_b(T_4 - P)\|_ 0 = 2(4 - d)$. $\square$

---

## 2. Complementary 16-dimensional paired-column Winograd rank, strengthened 27-partition error floors, and single-pass editable-leg cuts

For each block $b \in \{1, \dots, 216\}$ and mode $a \in \{0, 1, 2\}$ (with $b' = (a + 1) \bmod 3$ and $c' = (a + 2) \bmod 3$), define the **local 16-dimensional paired-column rank**:

$$
\rho_{b,a}(P) = \mathrm{rk}_ {\mathbb{F}}\Bigl\{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} \in \mathbb{F}^{16} : r \in A_b(P)\Bigr\} \;\le\; \min\bigl(|A_b(P)|,\, 16\bigr).
$$

Let $C_{b,a}(P) \subseteq A_b(P)$ denote the set of **co-loops (bridges)** of the linear matroid $\mathcal{M}_ {b,a}(P) = \{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} : r \in A_b(P)\}$, namely those $r \in A_b(P)$ such that $\mathrm{rk}_ {\mathcal{M}_ {b,a}(P)}(A_b(P) \setminus \{r\}) = \rho_{b,a}(P) - 1$, and let $L_{b,a}(P) \subseteq A_b(P)$ denote the set of co-loops of the 4-dimensional leg matroid $\mathcal{N}_ {b,a}(P) = \{u_{b,r}^{(a)} \in \mathbb{F}^4 : r \in A_b(P)\}$.

**Theorem 2 (Complementary paired-column Winograd bound, strengthened 27-partition residual floor, and monotone co-loop covers).** Over every field $\mathbb{F}$:

1. **Local paired-column Winograd bound and complementary independence from local leg spans:** For every block $b \in \{1, \dots, 216\}$, $R_{\mathbb{F}}(\Pi_b(P)) \le \min_{a \in \{0, 1, 2\}} \rho_{b,a}(P)$. Consequently, if $P = T_4$, then $\rho_{b,a}(P^{(H)}) \ge 7$ for all $b \in \{1, \dots, 216\}$, $a \in \{0, 1, 2\}$, and $H \in \mathrm{GL}_ 4(\mathbb{F})^{\times 3}$. Moreover, on active sets satisfying $|A_b(P)| \ge 7$, the conditions $\min_a s_{b,a}(P) = 4$ and $\min_a \rho_{b,a}(P) \ge 7$ are **mutually independent (strictly complementary)** over every field $\mathbb{F}$: neither implies the other.
2. **Strengthened single-block and per-frame 27-partition global residual error floors:** On every block $b \in \{1, \dots, 216\}$, the restricted residual Hamming weight $h_b = \|\Pi_b(T_4 - P)\|_ 0$ satisfies $h_b \ge 7 - \min_{a \in \{0, 1, 2\}} \rho_{b,a}(P)$, and therefore

$$
\|\Pi_b(T_4 - P)\|_ 0 \;\ge\; \max\!\Bigl(\mathbf{1}_ {\Pi_b(P) \ne T_2},\; 2\bigl(4 - \min_{a \in \{0, 1, 2\}} s_{b,a}(P)\bigr),\; 7 - \min_{a \in \{0, 1, 2\}} \rho_{b,a}(P)\Bigr).
$$

   Each of the $3$ partitions of $\{0, 1, 2, 3\}$ into two complementary 2-element subsets ($\{0,1\} \sqcup \{2,3\}$, $\{0,2\} \sqcup \{1,3\}$, $\{0,3\} \sqcup \{1,2\}$) on $(i, j, k)$ yields $3^3 = 27$ partitions $\pi = (I_0 \sqcup I_1,\, J_0 \sqcup J_1,\, K_0 \sqcup K_1)$ whose $8$ blocks $\{b_{\epsilon} = I_{\epsilon_0} \times J_{\epsilon_1} \times K_{\epsilon_2} : \epsilon \in \{0, 1\}^3\}$ occupy $8 \times 64 = 512$ pairwise disjoint entries of $\mathbb{F}^{4096}$. Consequently, in the given coordinate frame,

$$
\|T_4 - P\|_ 0 \;\ge\; \max_{1 \le \pi \le 27} \;\sum_{\epsilon \in \{0, 1\}^3} \max\!\Bigl(\mathbf{1}_ {\Pi_{b_{\epsilon}}(P) \ne T_2},\; 2\bigl(4 - \min_a s_{b_{\epsilon}, a}(P)\bigr),\; 7 - \min_a \rho_{b_{\epsilon}, a}(P)\Bigr) \;\ge\; \max_{1 \le \pi \le 27} \;\sum_{\epsilon \in \{0, 1\}^3} \max\!\Bigl(2\bigl(4 - \min_a s_{b_{\epsilon}, a}(P)\bigr),\; 7 - \min_a \rho_{b_{\epsilon}, a}(P)\Bigr),
$$

   where the right-hand sum is the **structural-only partition floor** (computable from the factor matrices without evaluating the residual) and the middle sum is the **residual-aware partition floor** (note that basis changes $P \mapsto P^{(H)}$ need not preserve Hamming weight $\|T_4 - P\|_ 0$, so each frame's partition floor bounds the residual Hamming weight in that frame).
3. **Monotone co-loop matroid replacement-window covers:** Suppose $P$ is modified on a product subset $S \subseteq \{1, \dots, R\}$ (holding untouched products $S^c$ fixed and allowing all three legs on $S$ to vary) to yield an exact decomposition $P^{\star} = T_4$ over $\mathbb{F}$. Then for every block $b \in \{1, \dots, 216\}$, every mode $a \in \{0, 1, 2\}$, and every frame $H \in \mathrm{GL}_ 4(\mathbb{F})^{\times 3}$:

$$
\bigl|S \setminus C_{b,a}(P^{(H)})\bigr| \;\ge\; 7 - \rho_{b,a}(P^{(H)}) \qquad\text{and}\qquad \bigl|S \setminus L_{b,a}(P^{(H)})\bigr| \;\ge\; 4 - s_{b,a}(P^{(H)}).
$$

   Both inequalities are monotone under supersets $(S \subseteq S' \implies |S' \setminus C| \ge |S \setminus C|)$ and specialize to Proposition 1(2) of [`subtensor-2x2x2-deficits-and-frozen-core-obstruction.md`](subtensor-2x2x2-deficits-and-frozen-core-obstruction.md) $(|S \setminus A_b| \ge 7 - |A_b|)$ when $\rho_{b,a} = |A_b|$. Because $|C_{b,a}| \le \rho_{b,a}$ and $|L_{b,a}| \le s_{b,a}$, these unrestricted covers tighten replacement-bound searches at widths $|S| < 7$ (and $|S| < 4$ for $L_{b,a}$) while holding automatically for unrestricted windows of size $|S| \ge 7$; single-leg passes of arbitrary width $|S| \ge 7$ are constrained instead by Corollary 2.1 below.

*Proof.* (1) Choose a $\rho$-element column basis $B \subseteq A_b(P)$ (where $\rho = \rho_{b,a}(P)$) for $\mathrm{span}\{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} : r \in A_b(P)\}$. Writing each remaining vector $u_{b,s}^{(b')} \otimes u_{b,s}^{(c')}$ for $s \in A_b(P) \setminus B$ as $\sum_{r \in B} \alpha_{r,s}\, (u_{b,r}^{(b')} \otimes u_{b,r}^{(c')})$ and collecting coefficients on leg $a$ expresses

$$
\Pi_b(P) = \sum_{r \in B} \Biggl(u_{b,r}^{(a)} + \sum_{s \in A_b(P) \setminus B} \alpha_{r,s}\, u_{b,s}^{(a)}\Biggr) \otimes u_{b,r}^{(b')} \otimes u_{b,r}^{(c')}
$$

as a sum of at most $|B| = \rho_{b,a}(P)$ simple tensors. Hence $R_{\mathbb{F}}(\Pi_b(P)) \le \rho_{b,a}(P)$, and $P = T_4$ forces $\rho_{b,a}(P^{(H)}) \ge R_{\mathbb{F}}(\langle 2, 2, 2 \rangle) = 7$ by [Winograd (1971)](https://doi.org/10.1016/0024-3795(71)90009-7).

For bidirectional independence over any field $\mathbb{F}$, let $\{e_0, e_1, e_2, e_3\}$ be the standard basis of $\mathbb{F}^4$ on block $b_0$:

- **Full leg spans with deficient paired rank:** Take the $8$ active products $P_r = e_r \otimes e_r \otimes e_r$ $(r = 0, 1, 2, 3)$ and $P_{4+m} = e_m \otimes e_0 \otimes e_1$ $(m = 0, 1, 2, 3)$. Then $|A_{b_0}| = 8 \ge 7$ and $s_{b_0, 0} = s_{b_0, 1} = s_{b_0, 2} = 4$, yet $\{u_{b_0, r}^{(1)} \otimes u_{b_0, r}^{(2)}\}_ {r=0}^{7} = \{e_0 \otimes e_0,\, e_1 \otimes e_1,\, e_2 \otimes e_2,\, e_3 \otimes e_3,\, e_0 \otimes e_1\}$ has rank $\rho_{b_0, 0} = 5 < 7$.
- **Full paired ranks with deficient leg spans:** Take any $7$ of the $9$ unit products $e_i \otimes e_j \otimes e_{(i+j)\bmod 3}$ for $0 \le i, j < 3$. Because $(i, j) \mapsto (j, (i+j)\bmod 3)$ and $(i, j) \mapsto ((i+j)\bmod 3, i)$ are bijections on $\{0, 1, 2\}^2$, the $7$ products yield $7$ distinct standard basis pairs $e_u \otimes e_v \in \mathbb{F}^{16}$ in every projection, so $|A_{b_0}| = 7$ and $\rho_{b_0, 0} = \rho_{b_0, 1} = \rho_{b_0, 2} = 7 \ge 7$ over every field $\mathbb{F}$, whereas $e_3$ never appears on any leg, leaving $s_{b_0, 0} = s_{b_0, 1} = s_{b_0, 2} = 3 < 4$ (both witnesses verified in [`Subproblems216.cs`](../../tools/Rank47/Corrections/Subproblems216.cs)).

(2) Writing $\Pi_b(T_4) = \Pi_b(P) + \Pi_b(T_4 - P)$, each of the $h_b = \|\Pi_b(T_4 - P)\|_ 0$ nonzero entries of $\Pi_b(T_4 - P)$ is a scalar multiple of a standard basis tensor $e_{i_0} \otimes e_{i_1} \otimes e_{i_2}$ of rank $1$. Subadditivity of tensor rank together with (1) and Winograd's bound gives

$$
7 = R_{\mathbb{F}}\bigl(\Pi_b(T_4)\bigr) \le R_{\mathbb{F}}\bigl(\Pi_b(P)\bigr) + h_b \le \min_{a \in \{0, 1, 2\}} \rho_{b,a}(P) + h_b \implies h_b \ge 7 - \min_{a \in \{0, 1, 2\}} \rho_{b,a}(P).
$$

Combining this lower bound with Theorem 1(2) and the tautology $h_b \ge \mathbf{1}_ {\Pi_b(P) \ne T_2}$ establishes the single-block inequality. For any fixed partition $\pi = (I_0 \sqcup I_1,\, J_0 \sqcup J_1,\, K_0 \sqcup K_1)$, any coordinate $((i, j), (j', k), (k', i'))$ of $\Pi_{b_{\epsilon}}$ uniquely determines $(\epsilon_0, \epsilon_1, \epsilon_2) \in \{0, 1\}^3$ because $I_0 \cap I_1 = J_0 \cap J_1 = K_0 \cap K_1 = \varnothing$; summing over the $8$ coordinate-disjoint blocks $\{b_{\epsilon}\}_ {\epsilon \in \{0,1\}^3}$ and maximizing over $\pi \in \{1, \dots, 27\}$ yields the global floor.

(3) In any vector matroid $\mathcal{M}$ of rank $\rho$ on ground set $A$ with co-loop set $C \subseteq A$, $\mathcal{M} = \mathcal{M}|_ C \oplus \mathcal{M}|_ {A \setminus C}$ where $\mathrm{rk}_ {\mathcal{M}}(C) = |C|$ and $\mathrm{rk}_ {\mathcal{M}}(A \setminus C) = \rho - |C|$, so $\mathrm{rk}_ {\mathcal{M}}(A \setminus S) \le (|C| - |C \cap S|) + (\rho - |C|) = \rho - |C \cap S|$. If $P^{\star} = T_4$ agrees with $P$ on $S^c$, applying (1) to the untouched sum on $A_b(P^{(H)}) \setminus S$ and subadditivity against the $|S|$ modified terms gives $7 \le (\rho_{b,a}(P^{(H)}) - |C_{b,a}(P^{(H)}) \cap S|) + |S| = \rho_{b,a}(P^{(H)}) + |S \setminus C_{b,a}(P^{(H)})|$, and similarly $4 \le s_{b,a}(P^{(H)}) + |S \setminus L_{b,a}(P^{(H)})|$ on $\mathbb{F}^4$. $\square$

**Corollary 2.1 (Editable-leg and coordinate-lock reachability cuts for single-pass linear GPU windows).** Consider a single linear repair pass on window $S = \{t_1, \dots, t_w\} \subseteq \{1, \dots, R\}$ (such as a width $12\text{--}24$ `PrepareJoint` pass in [`RankLiveJoint.cs`](../../src/RankLiveJoint.cs)) in which each product $r = t_k \in S$ varies **only one leg** $e_k \in \{0, 1, 2\}$ (holding its other two legs $e'_ k, e''_ k$ fixed) on a subset $f_{b,k} \subseteq \{0, 1, 2, 3\}$ of unlocked coordinates on block $b$, while products $r \notin S$ remain completely fixed. Let

$$
A_b^{\max} = \bigl\{r \notin S : r \in A_b(P)\bigr\} \;\cup\; \bigl\{t_k \in S : u_{b, t_k}^{(e'_ k)} \ne 0 \;\wedge\; u_{b, t_k}^{(e''_ k)} \ne 0 \;\wedge\; (f_{b,k} \ne \varnothing \;\vee\; u_{b, t_k}^{(e_k)} \ne 0)\bigr\},
$$

and write $E_{b,a} = \{t_k \in A_b^{\max} \cap S : e_k = a \;\wedge\; f_{b,k} \ne \varnothing\}$ for the products that can move their restricted vector on leg $a$ of block $b$. Notice that on mode $a$ (pairing $b' = (a+1)\bmod 3$ and $c' = (a+2)\bmod 3$), **every product in $E_{b,a}$ still has both paired legs $b'$ and $c'$ frozen**, so the paired-frozen subset is $F_{b,a} = A_b^{\max} \setminus (E_{b,b'} \cup E_{b,c'})$. That single pass can produce an exact decomposition of $T_4$ **only if** on every block $b \in \{1, \dots, 216\}$ and every mode $a \in \{0, 1, 2\}$:

1. **One-pass activity reachability:** $|A_b^{\max}| \ge 7$.
2. **One-pass 4D leg-span reachability:** $\dim \mathrm{span}\{u_{b,r}^{(a)} : r \in A_b^{\max} \setminus E_{b,a}\} + |E_{b,a}| \ge 4$ and $\dim\bigl(\mathrm{span}\{u_{b,r}^{(a)} : r \in A_b^{\max}\} + \sum_{t_k \in E_{b,a}} \mathrm{span}\{e_h : h \in f_{b,k}\}\bigr) = 4$.
3. **One-pass 16D paired-column Winograd reachability:**

$$
\mathrm{rk}\bigl\{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} : r \in F_{b,a}\bigr\} + |E_{b,b'}| + |E_{b,c'}| \ge 7,
$$

   and the sum of $\mathrm{span}\{u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} : r \in F_{b,a}\}$ with the editable paired subspaces $\{e_h \otimes u_{b, t_k}^{(c')} : h \in f_{b,k}\}$ $(t_k \in E_{b,b'})$ and $\{u_{b, t_k}^{(b')} \otimes e_h : h \in f_{b,k}\}$ $(t_k \in E_{b,c'})$ has dimension at least $7$.

*Proof.* Any product $t_k \in S$ with $u_{b, t_k}^{(e'_ k)} = 0$ or $u_{b, t_k}^{(e''_ k)} = 0$ has $\Pi_b(P'_ {t_k}) = 0$ for every assignment to leg $e_k$, so every post-pass active product belongs to $A_b^{\max}$, giving (1) by Proposition 1(1). On mode $a$, post-pass vectors outside $E_{b,a}$ equal $u_{b,r}^{(a)}$ while each $t_k \in E_{b,a}$ adds at most one vector inside $u_{b, t_k}^{(a)} + \mathrm{span}\{e_h : h \in f_{b,k}\}$, giving (2) by Theorem 1(1). On the paired space $\mathbb{F}^4 \otimes \mathbb{F}^4 \cong \mathbb{F}^{16}$ of mode $a$, every $r \in F_{b,a}$ retains its fixed outer product $u_{b,r}^{(b')} \otimes u_{b,r}^{(c')}$ (including $r \in E_{b,a}$, whose edited leg $a$ does not enter $u_{b,r}^{(b')} \otimes u_{b,r}^{(c')}$), while each $t_k \in E_{b,b'} \cup E_{b,c'}$ contributes one vector inside its respective 1-leg-varied subspace, giving (3) by Theorem 2(1). (Corollary 2.1 constrains a single fixed-axis pass; subsequent passes that rotate $e_k$ may unlock additional legs, motivating `CanCloseAll216InOnePass` and `SelectBlockAwareJointAxes` in [`RankSubproblems.cs`](../../src/RankSubproblems.cs).) $\square$

---

## 3. Empirical audit on `rank48.json` and the four-hour lower-rank leaders

Exact evaluation across all $216$ $\langle 2, 2, 2 \rangle$ restrictions confirms that [`fixtures/rank48.json`](../../fixtures/rank48.json) passes every local condition over $\mathbb{Q}$, $\mathbb{F}_ 7$, $\mathbb{F}_ {11}$, and $\mathbb{F}_ {13}$ (`0` activity-deficient, `0` span-deficient, `0` paired-deficient, `216 / 216` exact blocks, attaining $\min_{b,a} \rho_{b,a} = 7$ with equality), whereas every `0 / 216` activity-passing leader from the four-hour lower-rank campaign exhibits **both** complementary defect types (`Paired-only` blocks with $\min_a s_{b,a} = 4$ and $\min_a \rho_{b,a} < 7$, alongside `Span-only` blocks with $\min_a s_{b,a} < 4$ and $\min_a \rho_{b,a} \ge 7$) in its working basis:

| Working-frame candidate | Errors | Activity-deficient $(|A_b| < 7)$ | $4\text{D}$ span-deficient $(\min_a s_{b,a} < 4)$ | $16\text{D}$ paired-deficient $(\min_a \rho_{b,a} < 7)$ | Paired-only / Span-only | Exact $\langle 2, 2, 2 \rangle$ blocks | Structural / Residual 27-partition floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixtures/rank48.json` (over $\mathbb{Q}, \mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}$) | $0$ | $0 / 216$ | $0 / 216$ $(\min = 4)$ | $0 / 216$ $(\min = 7)$ | $0 / 0$ | $216 / 216$ | $0 / 0$ |
| R46 $\mathbb{F}_ {11}$ `orbit/Skew` (`BlockBest`) | $28$ | $0 / 216$ | $10 / 216$ $(\min = 3)$ | $15 / 216$ $(\min = 6)$ | $9 / 4$ | $89 / 216$ | $4 / 7$ |
| R45 $\mathbb{F}_ 7$ `orbit/SkewS3` (`BlockBest`) | $69$ | $0 / 216$ | $70 / 216$ $(\min = 2)$ | $106 / 216$ $(\min = 4)$ | $46 / 10$ | $4 / 216$ | $11 / 14$ |
| R44 $\mathbb{F}_ 7$ `loop/H8` (`BlockBest`, $\min |A_b| = 8$) | $44$ | $0 / 216$ | $76 / 216$ $(\min = 1)$ | $120 / 216$ $(\min = 2)$ | $52 / 8$ | $28 / 216$ | $18 / 18$ |
| R43 $\mathbb{F}_ {13}$ `orbit/Skew` (`BlockBest`) | $67$ | $0 / 216$ | $70 / 216$ $(\min = 2)$ | $119 / 216$ $(\min = 3)$ | $54 / 5$ | $1 / 216$ | $11 / 14$ |

> [!IMPORTANT]
> **Scope limitation.** Like Proposition 1 of [`subtensor-2x2x2-deficits-and-frozen-core-obstruction.md`](subtensor-2x2x2-deficits-and-frozen-core-obstruction.md), the block projections $\Pi_b$ are coordinate-dependent per frame (evaluated across both the active working frame and the unsheared pre-`SparseOrbit` frame `BasisInv` in [`RankSubproblems.cs`](../../src/RankSubproblems.cs)), Theorem 2(3) constrains single-step modifications on $S$ holding $S^c$ fixed, and Corollary 2.1 constrains a single fixed-axis pass. None of these results establishes any unrestricted lower bound on $R_{\mathbb{Q}}(T_4)$ or $R_{\mathbb{F}_ p}(T_4)$.

---

## Verification

Run on CPU from a fresh checkout with the `.NET 11` SDK:

```sh
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --project tools/ChecksDefect -- --lower
dotnet run --project tools/ChecksDefect -- --prime
```
