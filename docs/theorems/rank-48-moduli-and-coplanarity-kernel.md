# Local moduli of rational rank 48, projective curve incidence, and the $U$-coplanarity-breaking kernel

Let $P_0 = \sum_{t=0}^{47} U_t^{(0)} \otimes V_t^{(0)} \otimes W_t^{(0)} = T_4$ denote the rational rank-$48$ reference decomposition [`fixtures/rank48.json`](../../fixtures/rank48.json), let $\mathcal{M}_{48} \subset (\mathbb{A}^{16} \times \mathbb{A}^{16} \times \mathbb{A}^{16})^{48}$ be the affine variety $\sum_{t=0}^{47} U_t \otimes V_t \otimes W_t = T_4$, and let $G = \bigl(\mathrm{GL}_4^{\times 3} / \text{center}\bigr) \times (\mathbb{G}_m^2)^{48}$ be the continuous gauge group of simultaneous matrix-basis changes and per-product leg rescalings.

---

## 1. Ten-dimensional intrinsic tangent quotient and unobstructed Kuranishi map

**Theorem 1 (Intrinsic tangent space and second-order solvability at $P_0$).**

1. *The $4096 \times 2304$ differential $J = dF_{P_0}$ over $\mathbb{Q}$ has exact rank $\operatorname{rk}(J) = 2,153$, so $\dim \ker(J) = 2304 - 2153 = 151$.*
2. *The infinitesimal gauge algebra $\mathfrak{g} = T_{I} G \cdot P_0$ ($48$ vertex basis generators and $96$ product-scale generators) has exact dimension $\dim \mathfrak{g} = 141$ inside $\ker(J)$, yielding a **$10$-dimensional intrinsic tangent space** modulo gauge:*

$$
\dim_{\mathbb{Q}} T_{[P_0]}(\mathcal{M}_{48} / G) = 151 - 141 = 10.
$$

3. *Projecting onto the first leg $U \in \mathbb{Q}^{48 \times 16}$, $\dim \pi_U(\mathfrak{g}) = 78$, while $\pi_U(\ker J)$ adds **$9$ linearly independent non-gauge $U$-motions**. Holding one entire leg fixed modulo gauge leaves intrinsic dimensions:*

$$
\dim \mathcal{T}_{\text{fixed-}U} = 64 - 63 = 1, \qquad \dim \mathcal{T}_{\text{fixed-}V} = 65 - 63 = 2, \qquad \dim \mathcal{T}_{\text{fixed-}W} = 65 - 63 = 2.
$$

4. *All $\binom{10+1}{2} = 55$ polarized second-order quadratic obstructions $Q(d_i, d_j) + Q(d_j, d_i)$ for a basis $\{d_0, \dots, d_9\}$ of $T_{[P_0]}(\mathcal{M}_{48}/G)$ lie inside $\operatorname{im}(J)$, so the second-order Kuranishi obstruction map vanishes identically on $T_{[P_0]}(\mathcal{M}_{48}/G)$.*

---

## 2. Twenty-eight exact rational curves, straight-line exclusion, and projective plane incidence

At $P_0$, the $48$ factor vectors $\{U_t^{(0)}\}_{t=0}^{47}$ contain no dependent pairs and partition uniquely into **$16$ disjoint rank-two coplanar triples** $B_1, \dots, B_{16}$ ($|B_q| = 3$, $\dim \operatorname{span}\{U_t^{(0)} : t \in B_q\} = 2$), with pairwise direct sums $\dim(\Pi_p^{(0)} + \Pi_q^{(0)}) = 4$ for all $1 \le p < q \le 16$.

**Theorem 2 (Exact fixed-leg rational curves and algebraic straight-line exclusion).**

1. *Integrating higher-order jets and verifying exact polynomial identities over $\mathbb{Q}[s]$ yields **$28$ exact rational curves** $P(s) \in \mathcal{M}_{48}(\mathbb{Q}(s))$ exported in [`src/RankAffine.json`](../../src/RankAffine.json): $16$ Fixed-$U$ curves (plus four affine subspaces of dimensions $4, 2, 3, 2$) and **$12$ non-gauge moving-$U$ curves** ($5$ Fixed-$V$ moving $(U, W)$ and $7$ Fixed-$W$ moving $(U, V)$, plus two $1\text{D}$ moving-$U$ affine charts). Evaluating all $28$ curves across $\mathbb{P}^1(\mathbb{F}_p)$ for $p \in \{3, 5, 7, 11, 13\}$ yields $574 + 344 = 918$ regular specializations (including $284$ moving-$U$ points that deform the $U$-plane spans), all satisfying $T_4$ identically.*
2. *In the pinned gauge slice of [`Intrinsic.cs`](../../tools/Rank47/Corrections/Intrinsic.cs) ($141$ gauge pivot coordinates set to zero), let $c \in \overline{\mathbb{Q}}^{10}$ parameterize a candidate affine straight line $P(s) = P_0 + s \sum_{i=0}^{9} c_i d_i$. Because $d_i \in \ker(J)$, the cubic term vanishes only after the quadratic coefficient $\sum_{0 \le i \le j \le 9} c_i c_j Q_{ij} = 0$ holds. Over $\mathbb{Q}$, the $55$ tensors $\{Q_{ij}\}$ have rank **$54$**, and the unique homogeneous kernel vector fills a $10 \times 10$ symmetric matrix $K$ of rank **$2$**. Because $\operatorname{rk}(c c^T) = 1 \ne 2$ for every $c \ne 0$, **no nonconstant affine straight line exists in this pinned coordinate chart over $\overline{\mathbb{Q}}$**.*

**Theorem 3 (Projective plane-incidence exclusion on the 12 moving-$U$ curves).** *Over the algebraic closure $\overline{\mathbb{Q}}$ (including $s = \infty \in \mathbb{P}^1(\overline{\mathbb{Q}})$), along every one of the $12$ exported moving-$U$ curves:*

1. *Every original triple $B_q = \{i_q, j_q, k_q\}$ remains coplanar identically in $\mathbb{Q}[s]$:*

$$
U_{i_q}(s) \wedge U_{j_q}(s) \wedge U_{k_q}(s) = 0 \in \Lambda^3(\mathbb{Q}[s]^{16}) \qquad (1 \le q \le 16),
$$

*and its primitive exterior plane $\Pi_q(s) = \operatorname{prim}\bigl(U_{i_q}(s) \wedge U_{j_q}(s)\bigr) \in \Lambda^2(\mathbb{Q}[s]^{16})$ never collapses to rank $1$ away from product poles.*
2. *Across all $12 \times \binom{16}{2} = \mathbf{1,440}$ curve and plane-pair exterior wedge tests $\Pi_p(s) \wedge \Pi_q(s) \in \Lambda^4(\mathbb{Q}[s]^{16})$, $176$ pairs meet at finite roots in $\overline{\mathbb{Q}}$ and $132$ meet at $s = \infty$, and **every single intersection root divides the minimal pole polynomial of at least one product** (`regular = 0`). At every regular $s \in \mathbb{P}^1(\overline{\mathbb{Q}})$, $\dim\bigl(\Pi_p(s) + \Pi_q(s)\bigr) = 4$ for all $p \ne q$.*

---

## 3. The $U$-coplanarity-breaking kernel and the 32-product $H_{32}$ sub-tensor

Theorem 4 explains structurally why all fixed-leg curves span exactly $5$ of the $10$ intrinsic moduli ($4$ of $9$ $U$-motions) and preserve all $16$ coplanar $U$-triples.

For each coplanar triple $B_q = \{i_q, j_q, k_q\}$ with $U_{k_q}^{(0)} = \alpha_q U_{i_q}^{(0)} + \beta_q U_{j_q}^{(0)}$, differentiating $U_{i_q} \wedge U_{j_q} \wedge U_{k_q} = 0$ at $P_0$ defines the **first-order $U$-coplanarity-breaking linear map**

$$
\Phi : T_{[P_0]}(\mathcal{M}_{48}/G) \longrightarrow \bigoplus_{q=1}^{16} \mathbb{Q}^{16} / \operatorname{span}\bigl(U_{i_q}^{(0)}, U_{j_q}^{(0)}\bigr), \qquad \Phi(\delta P)_q = \delta U_{k_q} - \alpha_q \delta U_{i_q} - \beta_q \delta U_{j_q} \pmod{\Pi_q^{(0)}}.
$$

(Note that $\mathfrak{gl}_4^{\times 3}$ basis gauges preserve linear relations on $U$ and product scalings are compensated within $\mathfrak{g}$, so $\Phi$ descends modulo $\mathfrak{g}$ on the $10$-dimensional intrinsic quotient.)

**Theorem 4 (Coplanarity-breaking kernel decomposition and 32-product $H_{32}$ sub-tensor modulus).**

1. *On the $10$-dimensional intrinsic tangent space $T_{[P_0]}(\mathcal{M}_{48}/G)$, the map $\Phi$ has exact rank $\operatorname{rk}(\Phi) = \mathbf{5}$, so $\dim \ker(\Phi) = \mathbf{5}$.*
2. *Differentiating the $28$ exported rational curves at $s = 0$ spans $\mathcal{T}_{\text{fixed-}U} \oplus \mathcal{T}_{\text{fixed-}V} \oplus \mathcal{T}_{\text{fixed-}W}$ of intrinsic dimension $1 + 2 + 2 = 5$, and every exported curve satisfies $\Phi(\dot{P}(0)) = 0$ (`0/28`). Consequently,*

$$
\ker(\Phi) = \mathcal{T}_{\text{fixed-}U} \oplus \mathcal{T}_{\text{fixed-}V} \oplus \mathcal{T}_{\text{fixed-}W}.
$$

*Every deformation holding one global leg fixed stays inside the $5$-dimensional coplanarity-preserving subvariety, whereas **all $5$ complementary intrinsic directions break coplanarity of the $16$ $U$-triples at first order**.*
3. *Under the projective order-$32$ stabilizer group $H_{32}$, $P_0$ splits into a free $32$-product orbit $T_{32}$ and a stabilized $16$-product orbit $T_{16}$ ($T_4 = T_{32} + T_{16}$). Freezing all $16 \times 48 = 768$ coordinates of $T_{16}$ identically restricts $\mathfrak{g}$ to an exact $64$-dimensional space (solely the $2 \times 32 = 64$ leg rescalings on $T_{32}$, fixing all $\mathrm{GL}_4^{\times 3}$ frames) and yields restricted Jacobian rank $1,467$ on the $1,536$ coordinates of $T_{32}$, establishing a **$5$-dimensional intrinsic deformation space acting purely on the $32$-product sub-tensor $T_{32}$** (including coplanarity-breaking directions).*

### Implications for rank-$47$ search

Theorem 2(2) explains why `Intrinsic.cs` / `intrinsic.py` found zero Padé curves when setting free tangent coordinates to zero at orders $n \ge 2$: prescribing one coordinate of a quadratic variety linearly ($x(s) = x_0 + s$) introduces $\sqrt{\cdot}$ algebraic branch points whose Taylor expansions are non-rational even on rational varieties. Extracting exact rational curves in the $5$-dimensional coplanarity-breaking quotient $T_{[P_0]}(\mathcal{M}_{48}/G)/\ker(\Phi)$ requires nonzero higher-order free tangent corrections $c^{(n)}$ (stereographic parameterization), starting on the isolated $32$-product $H_{32}$ sub-tensor $T_{32}$.

---

## Verification

Run from the repository root with the `.NET 11` SDK (no GPU or Python required):

```sh
dotnet run --file tools/Rank47/Corrections/Span.cs
dotnet run --file tools/Rank47/Corrections/Planes.cs
dotnet run --file tools/Rank47/Corrections/Jets.cs -- --export tmp/RankAffine.json
dotnet run --file tools/Rank47/Corrections/Intrinsic.cs -- --degree 10
```

Independent Python cross-checks:

```sh
python -B tools/Rank47/Corrections/span.py
python -B tools/Rank47/Corrections/planes.py
```
