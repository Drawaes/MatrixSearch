# Exact re-decomposition of a drop set: repair is a rank question, settled by a spectral pencil

This document states and proves the results behind `RankGpu.LiveState.DecideExactFlat` in [`src/LivePrime/ExactFlat.cs`](../../src/LivePrime/ExactFlat.cs), which settles the drop sets that survive the replacement-bound screens of [`ReplacementBounds.cs`](../../src/LivePrime/ReplacementBounds.cs): a drop set is rebuilt into an exact endpoint, proven to admit no repair, or left undecided.

---

## 1. Repair is a rank question

Let $\mathbb{F}$ be a field, $T \in \mathbb{F}^{n \times n \times n}$ the target (with $n = 16$ and $T = T_4$), $x = (u_t, v_t, w_t)_ {t < N}$ a candidate of $N$ products with residual $R = T - \sum_{t} u_t \otimes v_t \otimes w_t$, and $S \subset \{0, \dots, N-1\}$ a drop set of size $k$. Put

$$
G_S \;=\; R + \sum_{t \in S} u_t \otimes v_t \otimes w_t \;=\; T - \sum_{t \notin S} u_t \otimes v_t \otimes w_t .
$$

**Proposition 1 (repair iff rank).** There exist $k$ rank-one tensors with

$$
T \;=\; \sum_{t \notin S} u_t \otimes v_t \otimes w_t \;+\; \sum_{s < k} x_s \otimes y_s \otimes z_s
$$

if and only if $\mathrm{rk}(G_S) \le k$.

*Proof.* Both statements are $G_S = \sum_{s<k} x_s \otimes y_s \otimes z_s$. $\blacksquare$

So replacing the products of $S$ is the tensor rank of one $16 \times 16 \times 16$ tensor, and that tensor arrives with a decomposition into $k + \|R\|_ 0$ terms: the dropped products and the residual entries.

---

## 2. The regime with two full mode spans

Write $\mathrm{rk}_ a(G)$ for the rank of the mode $a$ unfolding of $G$, an $n \times n^2$ matrix with rows indexed by the coordinate of mode $a$, and $k^{\ast} = \max_a \mathrm{rk}_ a(G_S)$.

**Theorem 1 (decision and construction by a spectral pencil).** Suppose $\mathrm{rk}(G_S) = k^{\ast}$, that two modes, say $1$ and $2$, have $\mathrm{rk}_ 1(G_S) = \mathrm{rk}_ 2(G_S) = k^{\ast}$, and let $G_S = \sum_{r < k^{\ast}} \alpha_r \otimes \beta_r \otimes \gamma_r$ be a decomposition.

1. **(Bases and blocks.)** $\beta_1, \dots, \beta_{k^{\ast}}$ is a basis of the mode-1 span of $G_S$ and $\gamma_1, \dots, \gamma_{k^{\ast}}$ a basis of its mode-2 span. Grouping the terms by the direction of their mode-0 leg gives

$$
G_S \;=\; \sum_{[\alpha]} \alpha \otimes H_{[\alpha]} ,
$$

with $\mathrm{rk}\, H_{[\alpha]}$ equal to the number of terms of the group, and this decomposition into direction blocks is unique. The rank-one terms are unique, up to permuting them and rescaling them by triples with product $1$, if no two $\alpha_r$ are proportional; inside a group of several terms every factorization of $H_{[\alpha]}$ gives its terms.

2. **(Core.)** Let $U_a$ be the mode $a$ span. In the reduced row basis of $U_a$ a vector of $U_a$ has as coordinates its entries at the pivot columns $\pi^a_1, \dots, \pi^a_{\dim U_a}$. Hence the core $G$ with $G[i, j, l] = G_S[\pi^0_i, \pi^1_j, \pi^2_l]$ is $G = \sum_r \alpha_r \otimes \beta_r \otimes \gamma_r$ with every leg written in the coordinates of its mode, and $\mathrm{rk}(G) = \mathrm{rk}(G_S)$.

3. **(Pencil.)** For $v \in \mathbb{F}^{\dim U_0}$ let $\mathcal{T}(v) = \sum_i v_i\, G[i, \cdot, :]$, a $k^{\ast} \times k^{\ast}$ matrix. If $\mathcal{T}(x)$ is invertible, then for every $y$,

$$
\mathcal{M}(y) \;=\; \mathcal{T}(y)\,\mathcal{T}(x)^{-1} \;=\; B \,\mathrm{diag}\!\left(\frac{y \cdot \alpha_r}{x \cdot \alpha_r}\right) B^{-1}, \qquad B = [\,\beta_1 \ \cdots\ \beta_{k^{\ast}}\,].
$$

4. **(Decision.)** For every $x$ with $\mathcal{T}(x)$ invertible and every $y$, the pencil $\mathcal{M}(y)$ is diagonalizable over $\mathbb{F}$ with eigenvalues $\lambda_r = (y \cdot \alpha_r)\,/\,(x \cdot \alpha_r)$, its spectral projectors $\Pi_\lambda$ sum to $I$, and the block $\Pi_\lambda \times_1 G$ is the sum of the terms with eigenvalue $\lambda$. Such a block has $t_\lambda = \dim \ker(\mathcal{M}(y) - \lambda I)$ terms, it is one mode-0 direction times a matrix of rank $t_\lambda$ when its terms share a direction, and it is an instance of the same form with $t_\lambda$ terms otherwise. For $y = e_i$ the eigenvalue of a term is coordinate $i$ of its normalized leg $(x \cdot \alpha_r)^{-1} \alpha_r$. So once $\mathcal{T}(x)$ has full rank, any failure of the construction proves $\mathrm{rk}(G_S) > k^{\ast}$: a pencil that is not diagonalizable over $\mathbb{F}$, a block of another shape, no $y$ separating terms that share no single direction, or products that do not reproduce $G_S$.

5. **(Construction.)** Otherwise the products read off from the blocks form a decomposition of $G_S$ into $k^{\ast}$ terms. A block with one direction $\alpha$ equals $\alpha \otimes H_{[\alpha]}$, and every rank factorization $H_{[\alpha]} = \sum_{s < t} x_s y_s^{\mathsf{T}}$ gives its $t$ products. A block of $t_\lambda < k^{\ast}$ terms in several directions, written in the reduced basis of its mode-1 span, is an instance of the same form with $t_\lambda$ terms.

*Proof.*

**(1)** Let $A = [\alpha_r]$, $B = [\beta_r]$ and $C = [\gamma_r]$, each with $k^{\ast}$ columns. Minimality of the decomposition makes the paired matrices $A \odot C$, $B \odot C$ and $A \odot B$ full rank: if $\sum_r \lambda_r\, \alpha_r \otimes \gamma_r = 0$ with $\lambda_{r_0} \ne 0$, then

$$
G_S = \sum_r \beta_r \otimes (\alpha_r \otimes \gamma_r) = \sum_{r \ne r_0} \bigl(\beta_r - \lambda_{r_0}^{-1} \lambda_r\, \beta_{r_0}\bigr) \otimes (\alpha_r \otimes \gamma_r),
$$

a decomposition with $k^{\ast} - 1$ terms. The mode-1 unfolding is $B\,(A \odot C)^{\mathsf{T}}$, so $\mathrm{rk}_ 1(G_S) = \mathrm{rk}\, B = k^{\ast}$: the $k^{\ast}$ vectors $\beta_r$ are independent in a space of dimension $k^{\ast}$, a basis; likewise the $\gamma_r$. For the blocks, (3) holds for every decomposition under the hypotheses, and the invertibility of $\mathcal{T}(x)$ depends on $G_S$ and $x$ alone. For such $x$ and for every $y$, the tensor $\Pi_\lambda \times_1 G$ depends on $G_S$ alone and is, by (3), a sum of the terms of one decomposition whose normalized legs take the value $\lambda$ at $y$, and equally a sum of such terms of a second decomposition. Two terms are separated by some $y$ unless their normalized legs coincide, that is, unless their mode-0 legs are proportional. The blocks of the finest common refinement are therefore the direction groups of both decompositions, so the groups coincide and so do their matrices. When no two $\alpha_r$ are proportional, Kruskal's theorem gives uniqueness of the rank-one terms, because $k_A + k_B + k_C \ge 2 k^{\ast} + 2$ holds with $k_B = k_C = k^{\ast}$ and $k_A \ge 2$ there. When two of them are proportional, their group has a matrix of rank at least two, with more than one factorization.

**(2)** The mode $a$ unfolding is $\sum_r a_r\, (b_r \otimes c_r)^{\mathsf{T}}$ for the legs $a_r, b_r, c_r$ of mode $a$ and the other two modes, and its column space is $U_a$ because the vectors $b_r \otimes c_r$ are independent. Row-reducing its transpose gives a basis $e_1, \dots, e_d$ of $U_a$ with $e_s[\pi_{s'}] = \delta_{s s'}$ at the pivot columns, so for $v = \sum_s c_s e_s$ in $U_a$ the coordinates are $c_s = v[\pi_s]$. The core is $G_S$ with each leg replaced by its coordinates, which is the stated decomposition; its lift by the bases is $G_S$, so the ranks agree.

**(3)** With the coordinates of (2), $\mathcal{T}(v) = \sum_r (v \cdot \alpha_r)\, \beta_r \gamma_r^{\mathsf{T}} = B \,\mathrm{diag}(v \cdot \alpha)\, C^{\mathsf{T}}$. By (1), $B$ is invertible and $C$ has full column rank, so $\mathcal{T}(x)$ is invertible exactly when $x \cdot \alpha_r \ne 0$ for all $r$; then $\mathrm{diag}(x \cdot \alpha)\, C^{\mathsf{T}} = B^{-1} \mathcal{T}(x)$, and substituting into $\mathcal{T}(y)\,\mathcal{T}(x)^{-1}$ gives the displayed identity.

**(4)** A matrix of the form $B \,\mathrm{diag}(\cdot)\, B^{-1}$ is diagonalizable with the stated eigenvalues, its eigenspace for $\lambda$ is spanned by the $\beta_r$ with $\lambda_r = \lambda$, and the spectral projector $\Pi_\lambda = \prod_{\mu \ne \lambda} (\mathcal{M} - \mu I)\,/\,(\lambda - \mu)$ fixes exactly those $\beta_r$ and kills the others; applying it to mode 1 of $G$ gives their sum. The projectors sum to $I$ on every $\beta_r$. In a block the mode-1 and mode-2 legs are independent, being subsets of bases, so the block has rank $t_\lambda$ and satisfies the hypotheses with $t_\lambda$ terms; when its mode-0 legs are proportional the block is $\alpha \otimes H_{[\alpha]}$ with $\mathrm{rk}\, H_{[\alpha]} = t_\lambda$. For $y = e_i$ the eigenvalue $\lambda_r$ is coordinate $i$ of $(x \cdot \alpha_r)^{-1} \alpha_r$. Under $\mathrm{rk}(G_S) = k^{\ast}$ none of the listed failures can occur: terms that share no single direction have normalized legs that differ in some coordinate, and $y = e_i$ for that coordinate separates them. Each failure therefore forces $\mathrm{rk}(G_S) > k^{\ast}$.

**(5)** A rank factorization of $H_{[\alpha]}$ gives $t$ products summing to $\alpha \otimes H_{[\alpha]}$. For a block of $t_\lambda < k^{\ast}$ terms in several directions, its mode-1 span has dimension $t_\lambda$ and the $\beta_r$ of the block are its basis; the coordinate tensor of (2) is $\sum_r \alpha_r \otimes \beta_r' \otimes \gamma_r$ with $\beta_r'$ a basis, so the hypotheses hold with $t_\lambda$ terms, with $\mathcal{T}(x)^{-1}$ replaced by any right inverse of $\mathcal{T}(x)$, which exists when $x \cdot \alpha_r \ne 0$ for all $r$ of the block. Each recursive block is strictly smaller, so the recursion terminates. $\blacksquare$

**Corollary 1 (what the solver returns for a drop set of size $k$).** If $k^{\ast} > k$ the set is dead, by Proposition 1. If $k^{\ast} \le k$ and two modes have dimension $k^{\ast}$, the solver returns a repair, checked by its residual, when a run with a contraction of full rank finds a decomposition into $k^{\ast}$ terms whose products lie in $\mathbb{F}$. A failed run with a contraction of full rank returns *dead* when $k^{\ast} = k$, and *undecided* when $k^{\ast} < k$, since the tensor may then still have rank $k^{\ast} + 1, \dots, k$ with dependent legs. The solver also returns *undecided* when it finds no contraction of full rank, and when fewer than two modes reach $k^{\ast}$. A repair may use fewer than $k$ products.

Over a small field the last case is common, and it is resolved by computing the same blocks over a larger field.

**Lemma 1 (a form of small degree does not vanish everywhere).** Let $\mathbb{F}$ have $q$ elements and let $d \ge 2$. A form of degree $D \le q$ in $d$ variables that vanishes at every point of $\mathbb{F}^ d$ is zero, and some form of degree $q + 1$ vanishes at every point. A nonzero form of degree $D$ is zero at a uniformly drawn point of $\mathbb{F}^ d$ with probability at most $D / q$.

*Proof.* In two variables write $F = \sum_{i \le D} a_i x^i y^{D - i}$. Vanishing on the two axes gives $a_0 = a_D = 0$. On the line $y = m x$ with $x \ne 0$ the form reads $x^D g(m)$ with $g(m) = \sum_{i=1}^{D-1} a_i m^i$, a polynomial of degree at most $D - 1 \le q - 1$ with $q$ roots, so $g$ is zero and so is $F$. In more variables the restriction to each plane spanned by two coordinate vectors is a form of the same degree vanishing everywhere, so every monomial of $F$ is zero. For the second statement, let $U$ be a subspace of codimension two: every point off $U$ lies on exactly one of the $q + 1$ hyperplanes through $U$, and the product of their defining forms is a form of degree $q + 1$ that vanishes everywhere. The bound is the Schwartz–Zippel lemma. $\blacksquare$

**Proposition 2 (passing to an extension).** Let $\mathbb{F}$ be a finite field, $E$ an extension of $\mathbb{F}$, and $G \in \mathbb{F}^{d_0 \times t \times t}$ with $d_0 \ge 2$ and mode-1 and mode-2 spans of dimension $t$.

1. $\mathrm{rk}(G) \ge \mathrm{rk}_ E(G)$, the rank over $E$.
2. If $G = \sum_{r < t} \alpha_r \otimes \beta_r \otimes \gamma_r$ over $E$, then $\mathrm{rk}(G) = t$ if every $\alpha_r$ is proportional to a vector of $\mathbb{F}^{d_0}$, and $\mathrm{rk}(G) > t$ otherwise.
3. Let $x$ be such that $\mathcal{T}(x)$ is invertible. Every block $\Pi_\lambda \times_1 G$ of Theorem 1(4) is a sum of direction blocks; if every direction is proportional to a vector of $\mathbb{F}^{d_0}$, all blocks are tensors of $\mathbb{F}$ and the products of Theorem 1(5) lie in $\mathbb{F}$.

*Proof.* (1) A decomposition over $\mathbb{F}$ is a decomposition over $E$. (2) A decomposition over $\mathbb{F}$ into $t$ terms is one over $E$, and by Theorem 1(1) it has the same direction blocks as the given one, hence the same directions; this is the second statement. For the first, group the terms by direction, scaling each mode-0 leg into $\mathbb{F}^{d_0}$: $G = \sum_{s} u_s \otimes H_s$ with $u_s \in \mathbb{F}^{d_0}$ and $H_s \in E^{t \times t}$. An automorphism $\sigma$ of $E$ over $\mathbb{F}$ fixes $G$ and the $u_s$, so $\sum_s u_s \otimes \sigma(H_s)$ is a second block decomposition of $G$; by Theorem 1(1) it is the same one, $\sigma(H_s) = H_s$, and the entries of $H_s$ lie in the fixed field $\mathbb{F}$. A rank factorization of $H_s$ over $\mathbb{F}$ gives $\mathrm{rk}\, H_s$ products with all legs in $\mathbb{F}$, $t$ in total. (3) The eigenvalue of a term with mode-0 leg $c\,u$ is $(y \cdot cu)\,/\,(x \cdot cu) = (y \cdot u)\,/\,(x \cdot u)$, independent of $c$, so the terms of one direction share their eigenvalue and every block is a union of direction blocks, the rank of the matrix of a direction being the number of its terms. By the argument of (2) each block is then a tensor of $\mathbb{F}$. The direction read from a rank-one block is scaled to first nonzero entry $1$, so it is a $u_s$, and its matrix is $H_s$ times an element of $\mathbb{F}$. The reduced row basis of a matrix over $\mathbb{F}$ has its entries in $\mathbb{F}$, and so do the coordinates read at its pivot columns; hence the factorization of a rank-one block, and the coordinates of the mode-1 legs of a block of several directions, lie in $\mathbb{F}$. The ratios of the single-term case lie in $\mathbb{F}$ as well. $\blacksquare$

**Corollary 2 (verdicts over an extension).** Let $E$ be an extension of $\mathbb{F}$ with more than $16$ elements. A run over $E$ that finds no contraction of full rank proves nothing on its own: by Lemma 1 the determinant of $\mathcal{T}(x)$ is then identically zero with probability at least $1 - (16 / 25)^{200}$, and by Theorem 1(3) a zero determinant forces $\mathrm{rk}(G_S) > k^{\ast}$. The solver reports such a set as *singular*, a verdict apart from *dead*. A run over $E$ with a contraction of full rank that fails proves $\mathrm{rk}_ E(G_S) > k^{\ast}$ by Theorem 1(4), hence $\mathrm{rk}(G_S) > k^{\ast}$ by Proposition 2(1): *dead* when $k^{\ast} = k$ and *undecided* otherwise, as in Corollary 1. A run over $E$ that finds $k^{\ast}$ products returns *live* when they lie in $\mathbb{F}$, and *dead* when $k^{\ast} = k$ and one of them does not, by Proposition 2(2).

**Remark (what is drawn).** Over $\mathbb{F}_ p$ the hyperplanes $x \cdot \alpha_r = 0$ can cover the whole of $\mathbb{F}_ p^{\dim U_0}$: by Lemma 1, $p + 1$ of them suffice in every dimension of at least two, passing through a common subspace of codimension two, and fewer never do. So once $k^{\ast} \ge p + 1$ the determinant of $\mathcal{T}(x)$, a form of degree $k^{\ast}$, can vanish at every point without being zero; then no contraction has full rank although $\mathrm{rk}(G_S) = k^{\ast}$. A plane whose directions are the $p + 1$ points of $\mathbb{P}^1(\mathbb{F}_ p)$ is the smallest example. By Lemma 1 this cannot happen over a field with at least $k^{\ast}$ elements. The solver therefore runs over $\mathbb{F}_ p$ first and, when $p \le 16$, repeats a run that found no contraction over the smallest extension of $\mathbb{F}_ p$ with more than $16$ elements: $\mathbb{F}_ {32}$, $\mathbb{F}_ {27}$, $\mathbb{F}_ {25}$, $\mathbb{F}_ {49}$, $\mathbb{F}_ {121}$ and $\mathbb{F}_ {169}$ for $p = 2, 3, 5, 7, 11$ and $13$. Both runs draw $x$ from a sequence seeded by the drop set, so that a verdict replays: $64$ draws over $\mathbb{F}_ p$, which only spare the extension when they succeed, and $200$ over the extension, where by Lemma 1 a nonzero determinant of degree at most $16$ is missed with probability at most $(16 / 25)^{200} < 10^{-39}$. When no contraction is found over the extension, in every contraction of the drop set, and $k^{\ast} = k$, the set is reported *singular*: its determinant is zero with probability at least $1 - (16 / 25)^{200}$, and a zero determinant proves a rank above $k^{\ast}$ by Theorem 1(3). As that is not a proof, the verdict is kept apart from *dead*. Every negative verdict rests on Theorem 1(4) for a contraction that was found, or on Proposition 2(2) for products that were checked against the core. The rest is deterministic: the eigenvalues of $\mathcal{M}(y)$ are read from the nullities of $\mathcal{M}(y) - \lambda I$ for $\lambda$ in the field, which finds all of them, and the splitting vectors are the coordinate vectors $e_0, e_1, \dots$, of which one separates any terms that share no single direction.

---

## 3. Use in the search

The replacement bound of [`rank-search.md`](../rank-search.md) keeps the drop sets of size $k$ that pass its necessary conditions and enumerates at most $256$ of them for the Koszul screen. `ResolveExactFlats` applies the cached verdicts to those subsets: a dead subset leaves the list, an unknown one is settled inline within a small time budget or queued for a background worker, and a candidate whose subsets are all dead moves on to $k + 1$. The scheduler thread only performs cache lookups and the budgeted inline decisions. A live verdict carries the kept products followed by the replacement products and is delivered through `QueueWorkerHit`, so it is lifted like any other field endpoint. Drop sets of more than $16$ products are not checked: a mode span has at most $16$ dimensions, so such a set is never dead, and a repair of at most $16$ products for $17$ or more would lower the rank of the formula by several. A drop set on which the run over $\mathbb{F}_ p$ finds no contraction is run again over the extension; runs decided there are counted in `live.scheduler.FlatExactExtended` and runs without a contraction in `FlatExactSingular`. A drop set reported singular leaves the enumerated subsets like a dead one, in `FlatExactSingularPruned` rather than `FlatExactPruned`, and is counted in `FlatExactSingularVerdicts`; windows with that verdict are counted in `FlatWindowSingular` and are not part of the passes on proven-dead windows.

The joint engine prepares its windows on the thread pool, and [`CheckJointWindow`](../../src/LivePrime/ExactFlat.cs) settles each window's products the same way. There a dead or undecided verdict only counts, in `live.scheduler.FlatWindowDead` and `FlatWindowUndecided`: a window that cannot be closed still serves the single-leg passes, which descend without closing, as in the runs of the [research log](../research-log.md#exact-verdicts-on-drop-sets-and-joint-windows). Only a live verdict changes anything, by delivering the exact endpoint. Passes on proven-dead windows are counted separately, in `JointDeadFlatSolves`, `JointDeadFlatMs` and `JointDeadFlatGains`, and `JointDeadFlatClosed` must stay zero: a closed window would contradict Theorem 1.

Verdicts are a function of the candidate, the drop set and the prime, and the cache is keyed by all three. The cache and the worker belong to the process, and each search delivers a found repair once, when its results are collected; a worker still busy is awaited before the state freezes.

---

## 4. Reproducible verification

Run from the repository root with `.NET 11`; no GPU is required:

```sh
dotnet test tests/MatrixSearch.Tests -c Release --filter ExactFlatTests
```

`ExactFlatTests` verifies:

- Drop sets of sizes $2$, $5$ and $9$ from [`fixtures/rank48.json`](../../fixtures/rank48.json) over $\mathbb{F}_ 7$, of size $6$ over $\mathbb{F}_ {11}$ and of size $8$ over $\mathbb{F}_ {13}$ are rebuilt into exact formulas of at most $48 - k + k^{\ast}$ products with zero residual.
- The same drop sets on a formula with one perturbed kept product are dead, and a single drop from a perturbed formula is dead.
- A remainder with mode-0 legs in a plane is rebuilt from seven directions over $\mathbb{F}_ 7$ and from the eight directions of $\mathbb{P}^1(\mathbb{F}_ 7)$ over $\mathbb{F}_ {49}$: those cover every contraction over $\mathbb{F}_ 7$, although the remainder has a repair.
- A remainder over $\mathbb{F}_ 3$ of rank $7$ over $\mathbb{F}_ {27}$ and rank $8$ over $\mathbb{F}_ 3$, four products in the directions of $\mathbb{P}^1(\mathbb{F}_ 3)$ around a $2 \times 3 \times 3$ tensor whose pencil has an irreducible determinant, is dead as a drop set of seven, since the three directions over $\mathbb{F}_ {27}$ lie outside $\mathbb{F}_ 3$; as a drop set of eight it has a repair over $\mathbb{F}_ 3$ and is left undecided.
- A pencil without a contraction of full rank over any field, the $2 \times 3 \times 3$ tensor of contractions $x_0\, (e_0 \otimes e_1 - e_1 \otimes e_0) + x_1\, (e_0 \otimes e_2 - e_2 \otimes e_0)$, is reported singular as a drop set of three and undecided as a drop set of four.
- A pencil with repeated eigenvalues, four products in one direction and two in another, is factored block by block.
- The window check returns the verdict it settled when the verdict cache starts over on that entry.
