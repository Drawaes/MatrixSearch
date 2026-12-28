# $216$ $\langle 2, 2, 2 \rangle$ subtensor active-product deficits and the zero-Jacobian frozen-core obstruction

This document states and proves the **$216$-subproblem $\langle 2, 2, 2 \rangle$ active-product necessary conditions, replacement-window cover inequality, and zero first-order restricted Jacobian obstruction** explaining why global matrix-rank and cross-flattening feasibility still admit local $\langle 2, 2, 2 \rangle$ traps in characteristic $p$ and $0$.

For Winograd's external rank-$7$ theorem on $2 \times 2$ matrix multiplication ($R_{\mathbb{F}}(\langle 2, 2, 2 \rangle) = 7$ over every field $\mathbb{F}$), see [`docs/known-bounds-and-foundations.md`](../known-bounds-and-foundations.md#4-rectangular-bounds-koszul-flattenings-and-shifted-chain-extraction). For the strictly stronger local $4$-dimensional conciseness, $16$-dimensional paired-column Winograd rank $\rho_{b,a}(P) \ge 7$, co-loop matroid replacement covers, and $27$-partition disjoint subtensor error floors, see [`local-2x2x2-conciseness-paired-rank-and-partition-floors.md`](local-2x2x2-conciseness-paired-rank-and-partition-floors.md).

---

## 1. The $216$ coordinate-pair restrictions $T_4 \twoheadrightarrow \langle 2, 2, 2 \rangle$

Let $T_4 = \sum_{i,j,k \in \{0,1,2,3\}} E_{ij} \otimes E_{jk} \otimes E_{ki} \in \mathbb{F}^{16} \otimes \mathbb{F}^{16} \otimes \mathbb{F}^{16}$ be the $4 \times 4$ matrix multiplication tensor over an arbitrary field $\mathbb{F}$. For each triple of $2$-element index subsets

$$
I, J, K \in \binom{\{0, 1, 2, 3\}}{2}, \qquad \left|\binom{\{0, 1, 2, 3\}}{2}\right|^3 = 6^3 = 216,
$$

let $\pi_{I \times J}, \pi_{J \times K}, \pi_{K \times I} : \mathbb{F}^{4 \times 4} \twoheadrightarrow \mathbb{F}^{2 \times 2}$ denote the coordinate projections onto the $2 \times 2$ submatrices $I \times J$, $J \times K$, and $K \times I$ respectively, and write $\Pi_b = \pi_{I \times J} \otimes \pi_{J \times K} \otimes \pi_{K \times I}$ for $b = (I, J, K)$. Then

$$
\Pi_b(T_4) = \sum_{i \in I,\, j \in J,\, k \in K} E_{ij} \otimes E_{jk} \otimes E_{ki} \cong T_2 = \langle 2, 2, 2 \rangle.
$$

For any $R$-product candidate $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$, define the **active product set** on restriction $b = (I, J, K)$ by

$$
A_b(P) = \bigl\{r \in \{1, \dots, R\} : \pi_{I \times J}(L_r^{(0)}) \ne 0 \;\wedge\; \pi_{J \times K}(L_r^{(1)}) \ne 0 \;\wedge\; \pi_{K \times I}(L_r^{(2)}) \ne 0\bigr\},
$$

so that $\Pi_b(P) = \sum_{r \in A_b(P)} \pi_{I \times J}(L_r^{(0)}) \otimes \pi_{J \times K}(L_r^{(1)}) \otimes \pi_{K \times I}(L_r^{(2)})$ has tensor rank at most $|A_b(P)|$.

**Proposition 1 (Universal $216$-subproblem active-product bound, dual-frame invariance, and replacement-window cover inequality).** *Over every field $\mathbb{F}$:*

1. **Necessary condition across all $216$ blocks and $\operatorname{GL}_4(\mathbb{F})^{\times 3}$ frames:** *If $P = T_4$, then $|A_b(P)| \ge 7$ for every $b \in \{1, \dots, 216\}$. More generally, for every gauge triple $(H_0, H_1, H_2) \in \operatorname{GL}_4(\mathbb{F})^{\times 3}$ and transformed candidate $P^{(H)}$ with legs $\widetilde{L}_r^{(a)} = H_a L_r^{(a)} H_{(a+1)\bmod 3}^{-1}$, $P = T_4$ implies $|A_b(P^{(H)})| \ge 7$ for all $216$ blocks $b$ simultaneously in both $P$ and $P^{(H)}$.*
2. **Exact single-step replacement cover and padding monotonicity:** *Suppose $P$ is modified on a product subset $S \subseteq \{1, \dots, R\}$ (holding untouched products $S^c$ fixed) to yield an exact decomposition $P^{\star} = T_4$ over $\mathbb{F}$. Then for every block $b$ (in any $\operatorname{GL}_4(\mathbb{F})^{\times 3}$ frame $H$) with deficit $\delta_b = \max(0,\, 7 - |A_b|) > 0$, $S$ must recruit at least $\delta_b$ products from outside $A_b$:*

$$
|S \setminus A_b| \ge 7 - |A_b|, \qquad \text{and in particular} \qquad |S| \ge \max_{1 \le b \le 216}\bigl(7 - |A_b|\bigr).
$$

   *Moreover, this cover condition is monotone under supersets: if $S \subseteq S'$ for a $k$-element padded superset $S'$ ($|S'| = k$), then $|S' \setminus A_b| \ge |S \setminus A_b| \ge 7 - |A_b|$, so filtering three-orientation flats $F_0 \cap F_1 \cap F_2$ and their $k$-element subsets by $|F \setminus A_b| \ge 7 - |A_b|$ in [`RankLivePrime.cs`](../../src/RankLivePrime.cs) is exact for all repairs of size $|S| \le k$.*

*Proof.* (1) If $P = T_4$, then $P^{(H)} = T_4$ by $\operatorname{GL}_4(\mathbb{F})^{\times 3}$-invariance of $\operatorname{tr}(XYZ)$, so $\Pi_b(P^{(H)}) = \Pi_b(T_4) \cong \langle 2, 2, 2 \rangle$. Because $R_{\mathbb{F}}(\langle 2, 2, 2 \rangle) = 7$ over every field $\mathbb{F}$ ([Winograd 1971](https://doi.org/10.1016/0024-3795(71)90009-7)), $|A_b(P^{(H)})| \ge R_{\mathbb{F}}(\Pi_b(P^{(H)})) = 7$.

(2) Since $P^{\star}$ agrees with $P$ on $S^c$, every product active on block $b$ in $P^{\star}$ belongs either to $A_b(P) \setminus S$ or to $S$, so $A_b(P^{\star}) \subseteq (A_b(P) \setminus S) \cup S = A_b(P) \cup S$. Applying (1) to $P^{\star} = T_4$ yields

$$
7 \le |A_b(P^{\star})| \le |A_b(P) \cup S| = |A_b(P)| + |S \setminus A_b(P)| \implies |S \setminus A_b(P)| \ge 7 - |A_b(P)|.
$$

If $S \subseteq S'$, then $S \setminus A_b(P) \subseteq S' \setminus A_b(P)$, preserving $|S' \setminus A_b(P)| \ge 7 - |A_b(P)|$. $\square$

For the verified rational rank-$48$ reference decomposition [`fixtures/rank48.json`](../../fixtures/rank48.json), exact evaluation across all $216$ blocks over $\mathbb{Q}$, $\mathbb{F}_7$, $\mathbb{F}_{11}$, and $\mathbb{F}_{13}$ gives $\min_{1 \le b \le 216} |A_b| = 7 \ge 7$ ($0 / 216$ deficient blocks, attaining Winograd's lower bound with equality). By contrast, all four $47$-product $61$-monomial integer partial identities in [`fixtures/partial.json`](../../fixtures/partial.json) violate Proposition 1(1):

| Partial identity in `fixtures/partial.json` | Field | Deficient $\langle 2, 2, 2 \rangle$ blocks | Worst block $b_{\star} = I \times J \times K$ | Active products $|A_{b_{\star}}|$ (deficit) | Outside leg-activity split ($2$-leg / $1$-leg / $0$-leg) | $\operatorname{rk}(J|_{b_{\star}}) / \operatorname{rk}[J|_{b_{\star}} \mid \mathcal{R}|_{b_{\star}}]$ |
|---|---|---:|---|---|---|---|
| `Protected F7 Split` | $\mathbb{Q},\, \mathbb{F}_7$ | $10 / 216$ | $\{0, 2\} \times \{0, 2\} \times \{1, 3\}$ | $5 / 7$ ($\delta = 2$) | $0 \;/\; 21 \;/\; 21$ | $44 / 45$ ($0$ outside cols) |
| `Protected F7 Skew` | $\mathbb{Q},\, \mathbb{F}_7$ | $12 / 216$ | $\{0, 2\} \times \{0, 2\} \times \{1, 3\}$ | $5 / 7$ ($\delta = 2$) | $0 \;/\; 21 \;/\; 21$ | $44 / 45$ ($0$ outside cols) |
| `Prime lane F7 Skew` | $\mathbb{Q},\, \mathbb{F}_7$ | $15 / 216$ | $\{0, 1\} \times \{0, 2\} \times \{1, 3\}$ | $5 / 7$ ($\delta = 2$) | $6 \;/\; 27 \;/\; 9$ | $42 / 43$ ($24$ outside cols) |
| `Prime lane F11 Split` | $\mathbb{Q},\, \mathbb{F}_{11}$ | $16 / 216$ | $\{0, 2\} \times \{0, 2\} \times \{0, 1\}$ | $5 / 7$ ($\delta = 2$) | $6 \;/\; 27 \;/\; 9$ | $42 / 43$ ($24$ outside cols) |

---

## 2. Zero first-order restricted Jacobian on the $42$-product frozen core

Proposition 1 combines with multi-leg vanishing order to explain why single-mode and mixed single-leg linear repair solvers stall on descendants of `Protected F7 Split` and `Protected F7 Skew`, and why global structural checks (`FullFeasible` and full $(64, 64, 64)$ cross-flattening ranks) do not suffice by themselves.

**Theorem 1 (First-order decoupling of multi-leg-vanishing outside products and independence from global cross-flattening rank).** *Let $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$ be a candidate over a field $\mathbb{F}$ and let $b = (I, J, K)$ be one of the $216$ $\langle 2, 2, 2 \rangle$ restrictions.*

1. **Higher-order recruitment threshold:** *Partition the outside products $\{1, \dots, R\} \setminus A_b(P)$ according to the number $m_r \in \{1, 2, 3\}$ of restricted $2 \times 2$ legs among $\bigl(\pi_{I \times J}(L_r^{(0)}),\, \pi_{J \times K}(L_r^{(1)}),\, \pi_{K \times I}(L_r^{(2)})\bigr)$ that vanish identically. Whenever $m_r \ge 2$, every partial derivative of $\Pi_b(P)$ with respect to all $48$ factor coordinates of product $r$ is **identically zero** on all $64$ entries of block $b$—and more generally every perturbation $L_r^{(a)} + \Delta L_r^{(a)}$ changing at most $m_r - 1$ legs of product $r$ contributes identically $0$ to $\Pi_b(P)$.*
2. **Exact $42$-product frozen-core obstruction on `Protected F7 Split` and `Protected F7 Skew`:** *In both `Protected F7 Split` and `Protected F7 Skew` ($R = 47$ over $\mathbb{Z}$ and $\mathbb{F}_7$), on $b_{\star} = \{0, 2\} \times \{0, 2\} \times \{1, 3\}$ the $42$ products outside $A_{b_{\star}}$ consist of **$0$ products with $m_r = 1$**, **$21$ products with $m_r = 2$** (active on exactly one restricted $2 \times 2$ leg), and **$21$ products with $m_r = 3$** (vanishing on all three restricted $2 \times 2$ legs). Consequently:*
   - *All $42 \times 48 = 2,016$ columns of the $64 \times 48R$ restricted Jacobian $J|_{b_{\star}}$ coming from the $42$ outside products vanish identically ($\operatorname{rk}(J|_{b_{\star}}) = 44 < 45 = \operatorname{rk}[J|_{b_{\star}} \mid \mathcal{R}|_{b_{\star}}]$ on both $47$-product partial identities, and $\operatorname{rk}(J|_{b_{\star}}) = 34 < 35$ and $40 < 41$ on the $8$-error feasible and $35$-error cross-flattening rank-$46$ $\mathbb{F}_7$ `orbit/Split` champions).*
   - *For **any** rank-$R$ candidate $\widetilde{P}$ ($R \in \{46, 47\}$) that retains those $42$ outside products unchanged—leaving only $R - 42 \in \{4, 5\}$ remaining product slots—no exact algorithm exists without modifying at least $\delta_{b_{\star}} = 7 - (R - 42) \in \{3, 2\}$ of the $42$ outside products simultaneously on **at least two legs each** ($m_r = 2$) or **all three legs** ($m_r = 3$), even if $\widetilde{P}$ satisfies `FullFeasible` ($\sum_r \operatorname{rk}_{4 \times 4} \ge 64$, $(16, 16, 16)$ leg spans, $(R, R, R)$ paired ranks), achieves full $(64, 64, 64)$ cross-flattening ranks $\operatorname{rk}_{64 \times 64}(\Psi_a(\widetilde{P})) = 64$, and matches all $64 / 64$ unit monomials of $T_4$.*

*Proof.* (1) For a single product $P_r = L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)}$, expanding $\Pi_b\bigl((L_r^{(0)} + \Delta_0) \otimes (L_r^{(1)} + \Delta_1) \otimes (L_r^{(2)} + \Delta_2)\bigr)$ into eight multilinear summands shows that every summand containing fewer than $m_r$ perturbation factors $\pi(\Delta_a)$ multiplies at least one unperturbed factor $\pi(L_r^{(a)}) = 0$ and therefore vanishes identically on $\mathbb{F}^{4 \times 4 \times 4}$. In particular, when $m_r \ge 2$, all three first-order directional derivatives ($1 < m_r$) and every single-leg update ($\Delta_a \ne 0$ for at most one $a \in \{0, 1, 2\}$) vanish on block $b$.

(2) Direct evaluation of the $47$ products of `Protected F7 Split` and `Protected F7 Skew` on $b_{\star} = \{0, 2\} \times \{0, 2\} \times \{1, 3\}$ (verified by [`Subproblems216.cs`](../../tools/Rank47/Corrections/Subproblems216.cs)) partitions $\{1, \dots, 47\}$ into $|A_{b_{\star}}| = 5$ active products, $21$ products with $m_r = 2$, and $21$ products with $m_r = 3$. By (1), all $42$ outside products contribute zero columns to $J|_{b_{\star}}$, and Gauss–Jordan elimination modulo $7$ gives $\operatorname{rk}(J|_{b_{\star}}) = 44 < 45 = \operatorname{rk}[J|_{b_{\star}} \mid \mathcal{R}|_{b_{\star}}]$. If any candidate $\widetilde{P}$ of rank $R \in \{46, 47\}$ retains those $42$ outside products, at most $R - 42 \le 5 < 7$ products can be active on $b_{\star}$, so Proposition 1(2) requires replacing at least $7 - (R - 42) \in \{3, 2\}$ of the $42$ outside products, and by (1) each recruited outside product must change on at least $m_r \ge 2$ legs simultaneously to become active on $b_{\star}$. During the one-hour GPU campaign on `cbd5ac6b`, the rank-$46$ $\mathbb{F}_7$ `orbit/Split` cross-flattening champion explicitly witnessed the independence from global invariants: it retained all $42$ outside products ($|A_{b_{\star}}| = 4 / 7$, $35$ off-target errors) while attaining $(16, 16, 16)$ factor spans, $(46, 46, 46)$ paired ranks, $(64, 64, 66)$ matrix-rank sums, $(64, 64, 64)$ cross-flattening ranks, and $64 / 64$ exact target monomials. $\square$

> [!IMPORTANT]
> **Scope limitation.** Proposition 1's individual counts $|A_b(P)|$ depend on the coordinate frame (mitigated in [`RankSubproblems.cs`](../../src/RankSubproblems.cs) by evaluating both the current basis and the unsheared pre-`SparseOrbit` basis `BasisInv`), and Theorem 1(2) is a **local obstruction for the fixed $42$-product core** descending from `Protected F7 Split` and `Protected F7 Skew`. Neither result imposes any unrestricted lower bound on $R_{\mathbb{Q}}(T_4)$ or $R_{\mathbb{F}_p}(T_4)$; they instead govern the nonlinear two-leg donor-recruitment solvers in [`RankBlockRecruit.cs`](../../src/RankBlockRecruit.cs) and [`BlockAndTuckerRepair.cs`](../../tools/LiveSat/BlockAndTuckerRepair.cs).

---

## Verification

Run on CPU from a fresh checkout with the `.NET 11` SDK:

```sh
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --project tools/ChecksDefect -- --prime
```
