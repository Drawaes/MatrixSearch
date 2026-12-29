# Exact re-decomposition of a drop set: repair is a rank question, settled by Kruskal uniqueness and a spectral pencil

This document states and proves the results behind `RankGpu.LiveState.DecideExactFlat` in [`src/LivePrime/ExactFlat.cs`](../../src/LivePrime/ExactFlat.cs), which settles the drop sets that survive the replacement-bound screens of [`ReplacementBounds.cs`](../../src/LivePrime/ReplacementBounds.cs): a drop set is either rebuilt into an exact endpoint, or proven to admit no repair.

---

## 1. Repair is a rank question

Let $\mathbb{F}$ be a field, $T \in \mathbb{F}^{n \times n \times n}$ the target ($n = 16$, $T = T_4$), $x = (u_t, v_t, w_t)_{t < N}$ a candidate of $N$ products with residual $R = T - \sum_{t} u_t \otimes v_t \otimes w_t$, and $S \subset \{0, \dots, N-1\}$ a drop set of size $k$. Put

$$
G_S \;=\; R + \sum_{t \in S} u_t \otimes v_t \otimes w_t \;=\; T - \sum_{t \notin S} u_t \otimes v_t \otimes w_t .
$$

**Proposition 1 (repair iff rank).** There exist $k$ rank-one tensors with

$$
T \;=\; \sum_{t \notin S} u_t \otimes v_t \otimes w_t \;+\; \sum_{s < k} x_s \otimes y_s \otimes z_s
$$

if and only if $\operatorname{rank}(G_S) \le k$.

*Proof.* Both statements are $G_S = \sum_{s<k} x_s \otimes y_s \otimes z_s$. $\blacksquare$

So replacing the products of $S$ is the tensor rank of one $16 \times 16 \times 16$ tensor, and that tensor arrives with a decomposition into $k + \|R\|_0$ terms: the dropped products and the residual entries.

---

## 2. The identifiable regime

Write $\mathrm{rk}_a(G)$ for the rank of the mode-$a$ unfolding of $G$ (an $n \times n^2$ matrix, rows indexed by the coordinate of mode $a$) and $k^* = \max_a \mathrm{rk}_a(G_S)$.

**Theorem 1 (exact decision by Kruskal uniqueness and a spectral pencil).** Suppose $\operatorname{rank}(G_S) = k^*$ and two modes, say $1$ and $2$, have $\mathrm{rk}_1(G_S) = \mathrm{rk}_2(G_S) = k^*$, and let $G_S = \sum_{r < k^*} \alpha_r \otimes \beta_r \otimes \gamma_r$ be a decomposition.

1. **(Uniqueness.)** $\beta_1, \dots, \beta_{k^*}$ is a basis of the mode-1 span of $G_S$ and $\gamma_1, \dots, \gamma_{k^*}$ a basis of its mode-2 span. The decomposition is unique up to permuting the terms and rescaling them by triples $(c_r, c_r', c_r'')$ with $c_r c_r' c_r'' = 1$.
2. **(Core.)** Let $U_a$ be the mode-$a$ span. In the reduced row basis of $U_a$ a vector of $U_a$ has as coordinates its entries at the pivot columns $\pi^a_1, \dots, \pi^a_{\dim U_a}$. Hence the core $G$ with $G[i, j, l] = G_S[\pi^0_i, \pi^1_j, \pi^2_l]$ (for modes $0, 1, 2$) is $G = \sum_r \alpha_r \otimes \beta_r \otimes \gamma_r$ with every leg written in the coordinates of its mode, and $\operatorname{rank}(G) = \operatorname{rank}(G_S)$.
3. **(Pencil.)** For $v \in \mathbb{F}^{\dim U_0}$ let $\mathcal{T}(v) = \sum_i v_i\, G[i, \cdot, :]$, a $k^* \times k^*$ matrix. If $\mathcal{T}(x)$ is invertible, then for every $y$,

$$
\mathcal{M}(y) \;=\; \mathcal{T}(y)\,\mathcal{T}(x)^{-1} \;=\; B \,\operatorname{diag}\!\left(\frac{y \cdot \alpha_r}{x \cdot \alpha_r}\right) B^{-1}, \qquad B = [\,\beta_1 \ \cdots\ \beta_{k^*}\,].
$$

So $\mathcal{M}(y)$ is diagonalizable over $\mathbb{F}$ with all its eigenvalues in $\mathbb{F}$, and for distinct eigenvalues $\lambda$ the spectral projectors $\Pi_\lambda$ cut $G$ into the blocks

$$
\Pi_\lambda \times_1 G \;=\; \sum_{r \,:\, y \cdot \alpha_r = \lambda \, x \cdot \alpha_r} \alpha_r \otimes \beta_r \otimes \gamma_r .
$$

4. **(Decision.)** If, for some $x$ with $\mathcal{T}(x)$ invertible, $\mathcal{M}(y)$ is not diagonalizable over $\mathbb{F}$ — equivalently, its minimal polynomial has a repeated root or a factor of degree $\ge 2$ without roots — or if the products read off from the blocks do not reproduce $G_S$, then $\operatorname{rank}(G_S) > k^*$.
5. **(Construction.)** Otherwise the products read off from the blocks form a $k^*$-term decomposition of $G_S$. A block whose $\alpha_r$ span a single direction $\alpha$ equals $\alpha \otimes H_\lambda$ with $H_\lambda = \sum_r c_r\, \beta_r \gamma_r^{\mathsf{T}}$ of rank $t = |\{\text{block}\}|$, and every rank factorization $H_\lambda = \sum_{s < t} x_s y_s^{\mathsf{T}}$ gives its $t$ products. A block of size $t$ with $2 \le \dim \mathrm{span}\{\alpha_r\}$ and $t < k^*$, written in the reduced basis of its mode-1 span, is an instance of the same form with $t$ terms.

*Proof.*

**(1)** Let $A = [\alpha_r]$, $B = [\beta_r]$, $C = [\gamma_r]$ ($k^*$ columns each). Minimality of the decomposition makes the paired matrices $A \odot C$, $B \odot C$ and $A \odot B$ full rank: if $\sum_r \lambda_r\, \alpha_r \otimes \gamma_r = 0$ with $\lambda_{r_0} \ne 0$, then

$$
G_S = \sum_r \beta_r \otimes (\alpha_r \otimes \gamma_r) = \sum_{r \ne r_0} \bigl(\beta_r - \lambda_{r_0}^{-1} \lambda_r\, \beta_{r_0}\bigr) \otimes (\alpha_r \otimes \gamma_r),
$$

a decomposition with $k^* - 1$ terms. The mode-1 unfolding is $B\,(A \odot C)^{\mathsf{T}}$, so $\mathrm{rk}_1(G_S) = \mathrm{rk}\, B = k^*$: the $k^*$ vectors $\beta_r$ are independent in a space of dimension $k^*$, a basis; likewise the $\gamma_r$. Kruskal's theorem ($k_B + k_C + k_A \ge k^* + 2$ for the Kruskal ranks, here $k_B = k_C = k^*$ and $k_A \ge 1$) gives uniqueness, over any field.

**(2)** The mode-$a$ unfolding is $\sum_r a_r\, (b_r \otimes c_r)^{\mathsf{T}}$ for the legs $a_r, b_r, c_r$ of mode $a$ and the other two modes, and its column space is $U_a$ because the vectors $b_r \otimes c_r$ are independent. Row-reducing its transpose gives a basis $e_1, \dots, e_d$ of $U_a$ with $e_s[\pi_{s'}] = \delta_{s s'}$ at the pivot columns, so for $v = \sum_s c_s e_s$ in $U_a$ the coordinates are $c_s = v[\pi_s]$. The core is $G_S$ with each leg replaced by its coordinates, which is the stated decomposition; its lift by the bases is $G_S$, so the ranks agree.

**(3)** With the coordinates of (2), $\mathcal{T}(v) = \sum_r (v \cdot \alpha_r)\, \beta_r \gamma_r^{\mathsf{T}} = B \operatorname{diag}(v \cdot \alpha)\, C^{\mathsf{T}}$. By (1), $B$ is invertible and $C$ has full column rank, so $\mathcal{T}(x)$ is invertible exactly when $x \cdot \alpha_r \ne 0$ for all $r$; then $\operatorname{diag}(x \cdot \alpha)\, C^{\mathsf{T}} = B^{-1} \mathcal{T}(x)$, and substituting into $\mathcal{T}(y)\,\mathcal{T}(x)^{-1}$ gives the displayed identity. A matrix of the form $B \operatorname{diag}(\cdot)\, B^{-1}$ is diagonalizable with the stated eigenvalues, its eigenspace for $\lambda$ is spanned by the $\beta_r$ with $y \cdot \alpha_r = \lambda\, x \cdot \alpha_r$, and the spectral projector $\Pi_\lambda = \prod_{\mu \ne \lambda} (\mathcal{M} - \mu I)/(\lambda - \mu)$ fixes exactly those $\beta_r$ and kills the others; applying it to mode 1 of $G$ gives the block.

**(4)** If $\operatorname{rank}(G_S) = k^*$ then (1)–(3) hold for every admissible $x, y$: the pencil is diagonalizable, and the blocks are the groups of products. The products read off in (5) reproduce every block, hence $G_S$; by the uniqueness of (1) no other reconstruction is possible. Both failures therefore force $\operatorname{rank}(G_S) > k^*$.

**(5)** For a block with $\alpha_r = c_r\, \alpha$, the block is $\alpha \otimes H_\lambda$ with $H_\lambda = \sum_r c_r\, \beta_r \gamma_r^{\mathsf{T}}$, whose rank is $t$ because the $\beta_r$ and the $\gamma_r$ of the block are independent; a rank factorization gives $t$ products summing to $\alpha \otimes H_\lambda$. For a block of size $t < k^*$ with $t$ independent $\beta_r$, its mode-1 span has dimension $t$ and the $\beta_r$ are its basis; the coordinate tensor of (2) is $\sum_r \alpha_r \otimes \beta_r' \otimes \gamma_r$ with $\beta_r'$ a basis, so the hypotheses hold with $t$ terms (statement 3 with $\mathcal{T}(x)^{-1}$ replaced by any right inverse of $\mathcal{T}(x)$, which exists when $x \cdot \alpha_r \ne 0$ for all $r$). Each recursive block is strictly smaller, so the recursion terminates. $\blacksquare$

**Corollary 1 (what the solver returns for a drop set of size $k$).** If $k^* > k$ the set is dead, by Proposition 1 and $\operatorname{rank}(G_S) \ge k^*$. If $k^* \le k$ and two modes have dimension $k^*$, the solver returns the repair when $\operatorname{rank}(G_S) = k^*$ and *dead* otherwise, by Theorem 1. If fewer than two modes reach $k^*$, or if $k^* < k$ and no $k^*$-term decomposition exists (the tensor may still have rank $k^* + 1, \dots, k$ with dependent legs), it returns *undecided*. A repair may use fewer than $k$ products.

**Remark (the random draws).** The solver draws $x$ until $\mathcal{T}(x)$ is invertible and $y$ until every block splits. If $\operatorname{rank}(G_S) = k^*$, a random $x$ fails only on the union of the $k^*$ hyperplanes $x \cdot \alpha_r = 0$, and a random $y$ fails on a block of size $\ge 2$ with independent $\alpha_r$ only when all its products share one eigenvalue, $t - 1$ independent linear conditions on $y$ (probability at most $1/p$ per draw). With the retry counts of the implementation the solver returns the decomposition except with probability at most $\bigl(1 - (1 - 1/p)^{k^*}\bigr)^{400} + p^{-24}$, under $10^{-13}$ for $p = 7$; every negative verdict is a proof whatever the draws were, by Theorem 1(4).

---

## 3. Use in the search

The replacement bound of [`rank-search.md`](../rank-search.md) keeps the drop sets of size $k$ that pass its necessary conditions and enumerates at most $256$ of them for the Koszul screen. `ResolveExactFlats` applies the cached verdicts to those subsets: a dead subset leaves the list, an unknown one is settled inline within a small time budget or queued for a background worker, and a candidate whose subsets are all dead moves on to $k + 1$. The scheduler thread only performs cache lookups and the budgeted inline decisions. A live verdict carries the kept products followed by the replacement products and is delivered through `QueueWorkerHit`, so it is lifted like any other field endpoint.

The joint engine prepares its windows on the thread pool, and [`CheckJointWindow`](../../src/LivePrime/ExactFlat.cs) settles each window's products the same way. There a dead or undecided verdict only counts (`live.scheduler.FlatWindowDead`, `FlatWindowUndecided`): a window that cannot be closed still serves the single-leg passes, which descend without closing (in the eight-minute run of the [research log](../research-log.md#exact-verdicts-on-drop-sets-and-joint-windows) they produced 26 retained gains on proven-dead windows). Only a live verdict changes anything, by delivering the exact endpoint. Passes on proven-dead windows are counted separately (`JointDeadFlatSolves`, `JointDeadFlatMs`, `JointDeadFlatGains`), and `JointDeadFlatClosed` must stay zero: a closed window would contradict Theorem 1.

---

## 4. Reproducible verification

Run from the repository root with `.NET 11` (no GPU required):

```sh
dotnet test tests/MatrixSearch.Tests -c Release --filter ExactFlatTests
```

`ExactFlatTests` verifies:

- Drop sets of sizes $2, 5, 9$ from [`fixtures/rank48.json`](../../fixtures/rank48.json) over $\mathbb{F}_ 7$, of size $6$ over $\mathbb{F}_ {11}$ and of size $8$ over $\mathbb{F}_ {13}$ are rebuilt into exact formulas of at most $48 - k + k^*$ products with zero residual.
- The same drop sets on a formula with one perturbed kept product are dead, and a single drop from a perturbed formula is dead.
