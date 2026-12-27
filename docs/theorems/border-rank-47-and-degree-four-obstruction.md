# Rational border rank $\underline{R}_{\mathbb{Q}}(\langle 4, 4, 4 \rangle) \le 47$ and degree-four power-series obstructions

## 1. Explicit integer certificate for border rank at most 47

**Theorem 1 (Rational border rank at most 47).** *Over $\mathbb{Q}$ (and hence over $\mathbb{R}$, $\mathbb{C}$, and formally over every prime field $\mathbb{F}_p$), the $4 \times 4$ matrix multiplication tensor $T_4$ has border rank at most $47$:*

$$
\underline{R}_{\mathbb{Q}}\bigl(\langle 4, 4, 4 \rangle\bigr) \le 47.
$$

*Explicitly, writing $F(A) = \sum_{r} a_r^{(0)} \otimes a_r^{(1)} \otimes a_r^{(2)}$, there exist integral $33$-, $9$-, and $5$-product factor blocks $(X, Y, W)$, $(M, D)$, and $S$ over $\mathbb{Z}$ (`33 + 9 + 5 = 47` products) such that*

$$
P(t) = F(X + tY + t^2 W) + t\,F(M + tD) + t^2\,F(S) = t^2 T_4 + t^3 R_3 + t^4 R_4 + t^5 R_5 + t^6 R_6
$$

*satisfies $R_0 = R_1 = R_2 = 0$, so $\lim_{t \to 0} t^{-2} P(t) = T_4$ coefficientwise across all $4,096$ entries. Moreover, the reduced certificate [`tools/Rank47/Corrections/reduced.json`](../../tools/Rank47/Corrections/reduced.json) uses exclusively ternary coefficients $\{-1, 0, +1\}$ in every factor matrix and satisfies $R_5 = R_6 = 0$.*

### Structure of the degeneration

Let $J(A, B)$ and $Q(A, B)$ denote the terms of degrees $1$ and $2$ in $s$ inside $F(A + sB)$. Vanishing below $O(t^3)$ reduces to the three order equations

$$
\begin{aligned}
\text{degree } 0:\quad & F(X) = 0, \\
\text{degree } 1:\quad & J(X, Y) + F(M) = 0, \\
\text{degree } 2:\quad & J(X, W) + Q(X, Y) + J(M, D) + F(S) = T_4.
\end{aligned}
$$

1. **Connected 33-term leading cancellation.** In the cyclic certificate [`border47.json`](../../tools/Rank47/ExactBorder/border47.json), $F(X)$ expands into $84$ signed unit tensors occupying $42$ coordinates in cancelling $+1/-1$ pairs whose incidence graph is connected; for fixed projective lines of $X$, the cancelling weights are unique up to a global scalar.
2. **Quadratic vanishing ($Q(X, Y) = 0$).** The $9$ middle products form three cyclic orbits canceling single-leg perturbations $Y$ on two leading orbits, so at most one leg of each leading product varies at order $t$ and $Q(X, Y) = 0$ identically.
3. **Exact linear degree-2 closure.** With $(X, Y, M, S)$ fixed, the degree-$2$ equation is an exact linear system over $\mathbb{Q}$ in $(W, D)$ ($410$ pivots in $672$ cyclic columns; $1,230$ pivots in $2,016$ unrestricted columns).

---

## 2. Sharp minimum cubic support and finite specialization obstruction

**Theorem 2 (Sharp cubic lower bound $\|R_3\|_0 \ge 24$ and degree-six requirement).** *Fix $(X, Y, M, S)$ from the cyclic border-rank-47 construction and vary $(W, D)$ over the entire $786$-dimensional affine solution space of $R_2 = 0$ without imposing cyclic symmetry:*

$$
(W, D) = (W_0, D_0) + \sum_{j=1}^{786} z_j K_j, \qquad K_j \in \ker\bigl[J(X, \cdot)\;\; J(M, \cdot)\bigr].
$$

1. *Across all $(z_1, \dots, z_{786}) \in \mathbb{F}^{786}$ (over $\mathbb{Q}$ or $\mathbb{C}$), the degree-3 error tensor $R_3$ has at least **$24$ nonzero coordinates**, attained with equality by [`reduced.json`](../../tools/Rank47/Corrections/reduced.json) ($\|R_3\|_0 = 24$, $\|R_4\|_0 = 96$, $R_5 = R_6 = 0$).*
2. *Define the linear functional $\Delta(E) = E_{4,14,5} - E_{0,14,4}$. On the entire $786$-dimensional family, $\Delta(R_3) = 0$, $\Delta(R_4) = -1$, and $\Delta(R_5) = 0$, yielding the exact polynomial identity*

$$
\Delta\bigl(P(t) - t^2 T_4\bigr) = t^4 \bigl(-1 + t^2 \Delta F(W)\bigr).
$$

*Consequently, any exact finite specialization $P(t_0) = t_0^2 T_4$ at $t_0 \ne 0$ in this family requires $\Delta F(W) = t_0^{-2} \ne 0$; in particular, every sub-family with $R_6 = 0$ admits **no** nonzero exact specialization.*

*Proof sketch.* Direct symbolic substitution of $(W_0, D_0) + \sum_{j=1}^{786} z_j K_j$ into $R_3$ leaves $21$ coordinates constant in $\{\pm 1\}$ (the cyclic rotations of $(2,11,4), (4,11,13), (6,10,11), (7,10,11)$ with $+1$ and $(6,10,15), (7,10,15), (10,15,12)$ with $-1$), together with three disjoint cyclic triples of the form $(1 + x_c,\, x_c,\, x_c)$ at the rotations of $\{(4,3,15), (6,11,15), (7,11,15)\}$. Since $\min_{x \in \mathbb{C}} \bigl(\mathbf{1}_{1+x \ne 0} + 2\cdot\mathbf{1}_{x \ne 0}\bigr) = 1$, each of the three triples contributes at least $1$ nonzero entry, forcing $\|R_3\|_0 \ge 21 + 3 = 24$. If additionally $(W, D) \in \mathbb{Z}$ and $t_0 \in \mathbb{Q}^\times$, the fixed $+1$ cubic entries and the rational root theorem force $t_0 = \pm 1/q$ with $q \in \mathbb{Z}_{\ge 1}$ (and $q \le 8$ when $W \in \{-1, 0, +1\}$ since $|\Delta F(W)| \le 66$). $\square$

---

## 3. Degree-four formal power-series obstruction and the 888-parameter family

**Theorem 3 (Degree-four power-series obstruction).** *Keep only the constant starting blocks $(X, M, S)$ and outer $t$-valuations $(0, 1, 2)$ fixed, and allow **all** higher-order factor coefficients $(Y', W', Z, H)$, $(D', E, F')$, $(U, V)$ in*

$$
\widetilde{P}(t) = F(X + tY' + t^2 W' + t^3 Z + t^4 H) + t\,F(M + tD' + t^2 E + t^3 F') + t^2\,F(S + tU + t^2 V)
$$

*to vary arbitrarily over a field of characteristic zero, without cyclic symmetry. Although choosing $Y' \ne Y$ can clear $R_3 = 0$ completely, **no formal power series in $\mathbb{C}[[t]]$ with these $(X, M, S)$ can satisfy $\widetilde{P}(t) = t^2 T_4 + O(t^5)$**.*

*The same degree-four obstruction holds uniformly across the entire two-parameter leading circuit $(P, Q) \in (\mathbb{C}^\times)^2$ in $\mathbb{Q}[P, P^{-1}, Q, Q^{-1}]$ using the [`Geometry`](../../tools/Rank47/Geometry/exact.json) pivot embeddings.*

*Proof sketch.* Every $Y'$ satisfying $J(X, Y') + F(M) = 0$ differs from $Y$ by $\ker J(X, \cdot)$ ($\dim = 642$). Infinitesimal mode transformations $\mathfrak{gl}_{16}^{\oplus 3}$ act on $X$ with dimension $528$; quotienting by formal gauge transformations $I + t L_i + t^2 N_i + O(t^3) \in \mathrm{GL}_{16}[[t]]^{\times 3}$ reduces $\ker J(X, \cdot)$ to a $114$-dimensional complement while replacing $t^2 T_4$ by $t^2 \bigl(\bigotimes_{i=0}^{2}(I + tL_i + t^2 N_i)\bigr) T_4$. Solving the degree-$2$ pivot equations polynomially in the $114$ parameters reveals $17$ cubic witness coordinates where the normalized LHS equals $(p, -p, 0, \dots, 0)$ while coordinate $(1, 12, 10)$ lies identically outside the $\mathfrak{gl}_{16}^{\oplus 3}$-tangent image on $T_4$, forcing $p = 0$ and $(L_0, L_1, L_2) \cdot T_4 = 0$ on all $17$ coordinates. At degree $4$, the difference between coordinates $(2, 8, 13)$ and $(1, 4, 13)$ has normalized LHS equal to $-1 + p\,D'_{23,13} = -1$, whereas the second-order maps $N_i$ cancel identically on the RHS and all first-order triples $(L_0, L_1, L_2)$ surviving the $17$ cubic equations evaluate to $0$, yielding $-1 = 0$. $\square$

**Theorem 4 (Degree-two compatibility).** Eliminating $(W',D')$ in the 114-dimensional first-order complement gives 24 independent bilinear equations $A(u)v=0$ with $u\in\mathbb Q^{15}$ and $v\in\mathbb Q^{99}$. For generic $u$ the rank is 15. Three directions in $u$ annihilate $A$ for all $v$. On this common kernel, the 99 free $v$ coordinates and 786 homogeneous $(W,D)$ directions give a family of dimension $3+99+786=888$. The other 63 masks give smaller strata of the broader compatibility locus. See the [rank formula and proof for all 64 masks](border-compatibility-strata.md).

A separate [linearization with three moving frames](leading-space-tangents.md) measures the possible first-order motion of the leading spaces at two certificate points.

### Scope and limitations

These theorems constrain formal power-series liftings and specialized sub-families around the fixed $(X, M, S)$ leading configuration. They do **not** rule out ordinary rank-47 formulas from unrelated starting points, nor isolated finite $t_0 \ne 0$ evaluations when $R_6 \ne 0$ and $(X, M, S)$ or higher terms move outside the tested sub-families.

---

## Verification

Run from the repository root with the `.NET 11` SDK:

```sh
dotnet run --project tools/Rank47/Certificate -- tools/Rank47/ExactBorder/border47.json tools/Rank47/Geometry/exact.json tools/Rank47/Corrections/reduced.json
dotnet run --file tools/Rank47/Corrections/Finite.cs -- --q 2 --iterations 2 --expanded
dotnet run --file tools/Rank47/Corrections/Prime.cs -- --families 0 1 63 --trials 1 --save tmp/prime
```

The certificate checks the displayed polynomial identities. The finite and prime commands exercise sample specializations. For the general symbolic obstructions and the compatibility equations, run the Python checks (standard library only) from `tools/Rank47`.

```sh
python -B Corrections/search.py
python -B Corrections/lift.py
python -B Corrections/circuit.py
python -B Corrections/first.py
```
