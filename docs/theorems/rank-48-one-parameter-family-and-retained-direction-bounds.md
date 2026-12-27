# An infinite inequivalent rational rank-48 family and universal retained-direction exclusions

## 1. Infinitely many inequivalent rational rank-48 decompositions

**Theorem 1 (Rational one-parameter rank-48 family).** *For every nonzero rational parameter $b \in \mathbb{Q}^\times$, the explicit $48$-product formula $P(b)$ in [`proofs/Family48/PencilFamily.json`](../../proofs/Family48/PencilFamily.json) (conjugate by an explicit invertible change of basis $G_0, G_1, G_2(b) \in \mathrm{GL}_4(\mathbb{Q}(b))$ with $\det G_2(b) = c\,b^3 \ne 0$ to [`fixtures/laurent48.json`](../../fixtures/laurent48.json)) computes $4 \times 4$ matrix multiplication $T_4$ exactly:*

$$
X Y = \frac{1}{1024} \sum_{t=1}^{48} \langle A_t(b), X \rangle \, \langle B_t(b), Y \rangle \, C_t(b)^T \qquad \forall\, X, Y \in \mathbb{Q}^{4 \times 4}.
$$

*Moreover, as $b$ ranges over $\mathbb{Q}^\times$, the family realizes **infinitely many pairwise inequivalent rank-$48$ decompositions** modulo the full symmetry group $\mathrm{GL}_4(\mathbb{Q})^{\times 3} \rtimes (D_3 \times S_{48}) \ltimes (\mathbb{Q}^\times)^{96}$.*

*Proof of inequivalence.* At each cyclic matrix interface, factor the rank-one coefficient matrices on the incoming leg as $u_i v_i^T$ and on the outgoing leg as $w_j z_j^T$. For any two projective rows $v_1^T, v_2^T$ and two projective columns $w_1, w_2$ with all four pairings nonzero, the cross-ratio

$$
\chi(v_1, v_2; w_1, w_2) = \frac{(v_1^T w_1)(v_2^T w_2)}{(v_1^T w_2)(v_2^T w_1)}
$$

is invariant under simultaneous interface basis changes $(v^T, w) \mapsto (v^T G^{-1}, G w)$ and individual factor rescalings; collecting the finite multiset of all such nonzero cross-ratios across all three interfaces is invariant under $D_3$ and $S_{48}$. At $b = 1$ (the reference), $\chi \in \{+1, -1\}$ exclusively; on $P(b)$, a $2 \times 2$ interface submatrix equals $\bigl(\begin{smallmatrix} 1 & 1 \\ -1 & b \end{smallmatrix}\bigr)$, achieving $\chi = -b$. Since each equivalence class exhibits only finitely many cross-ratios, $\{P(b) : b \in \mathbb{Q}^\times\}$ visits infinitely many distinct equivalence classes. $\square$

---

## 2. Universal 44-direction and 32-product retention bounds

Every member $P(b)$ shares one fixed $48$-element projective list of factor directions on one leg (consisting of $32$ rank-one matrices and $16$ rank-two matrices $D_0, \dots, D_{15}$).

**Theorem 2 (At most 44 retained reference directions on any leg).** *Over any field of characteristic zero ($\mathbb{Q}$ or $\mathbb{C}$), no exact bilinear formula for $4 \times 4$ matrix multiplication of rank $R \le 47$ can retain $45$ or more of the $48$ projective factor directions of [`Reference.json`](../../proofs/Family48/Reference.json) on **any single leg**, even if the other two factor matrices in every slot and the remaining $2$ products on all three legs vary completely freely:*

$$
\max_{\text{leg } a \in \{0,1,2\}} \bigl|\{[\,L_t^{(a)}\,] \in \mathbb{P}^{15}\}_{t=1}^{R} \cap \{[\,L_{s,\text{ref}}^{(a)}\,]\}_{s=1}^{48}\bigr| \le 44 \qquad (\forall\, R \le 47).
$$

**Theorem 3 (At most 32 retained weighted products and three-block requirement).** *Fixing the $48$ weighted products of the reference decomposition:*

1. *Every rational formula of rank $R \le 47$ must replace **at least $16$ weighted products** (preserving at most $32$).*
2. *The $48$ reference products partition into four $12$-product blocks such that each of the $\binom{4}{2} = 6$ union pairs has tensor rank $24$ with a unique minimal decomposition in characteristic zero; therefore any saving must modify **at least three of the four $12$-product blocks**.*

Together, Theorems 3(1)–(2) exclude

$$
\sum_{k=1}^{15} \binom{48}{k} + 6 \sum_{k=16}^{24} \binom{24}{k} = 1,869,463,313,942
$$

disjoint slot-release subsets against arbitrary rational replacements.

### Proof outline of Theorem 2 on the first leg

Suppose $45$ directions on $B$ survive alongside two arbitrary $4 \times 4$ matrices $F, H$. Reshaping $T_4 \cong I_{64}$ on the $B$-cut shows all $32$ rank-one reference directions must be retained (omitting one forces a replacement product to supply a tight rank-$4$ contraction, forcing rank $1$ on its other legs and violating the $64$-dimensional rank budget), leaving $\binom{16}{3} = 560$ triples of omitted rank-two directions $D_i$ and excess internal dimension $e = r_F + r_H - 6 \in \{0, 1, 2\}$.

1. **Annihilation on eight tight witnesses.** Eight rank-one contractions $(x_g, y_g)$ activate four rank-one reference terms each, partitioning all $32$ while annihilating all $16$ rank-two terms $D_i$. Analyzing the $(2 + 2) \times (2 + 2)$ principal block $J$ of the reverse-product matrix $W = (RL)^T$ where $\operatorname{rk}(I - W) = e$ forces $x_g^T F y_g = x_g^T H y_g = 0$ for all $g = 1, \dots, 8$.
2. **Reduction to the two-parameter skew pairing $(a, b)$.** Across the four dual $4$-term frames containing each left label, usable occurrences ($N_s = 0$, $F y_g \ne 0$, $H y_g \ne 0$) propagate projective line equalities across all $96$ side/label combinations, reducing the $32$ rank-one products to a skew-symmetric pairing parameterized by $(a, b)$ with $a b (b - a + 1) \ne 0$.
3. **Bivariate and univariate minor contradictions.** Contracting $B$ against $z = E_{2,1} + E_{3,0}$ activates only $4$ of the $16$ matrices $D_i$ (at most $4 + 2 = 6$ total terms), yet an explicit $8 \times 8$ scaled residual minor equals

$$
256\,(a - 1)^4\,a^7\,b^7\,(b - a + 1)^6,
$$

forcing $a = 1$. Setting $a = 1$, for each of the $560$ omitted triples a tailored contraction activates $w \in \{6, 7\}$ of the $16$ matrices $D_i$ containing all $3$ omitted ones (leaving at most $w - 3 + 2 = w - 1$ active products), while an explicit $w \times w$ minor evaluates to $c\,b^k$ with $c \ne 0$, forcing $b = 0$, a contradiction. $\square$

---

## 3. Eight-direction tail bound and rational-square obstructions

**Theorem 4 (At most 8 retained rank-two tail directions and rational-square conditions).** *Assume the $32$ rank-one products take the two-parameter form $(a, b)$ deduced above with $a b (b - a + 1) \ne 0$.*

1. *No characteristic-zero formula of rank $R \le 47$ can retain $9$ or more of the $16$ rank-two directions $\{D_0, \dots, D_{15}\}$ on $B$ (even with the other $6$ products completely arbitrary on all three legs).*
2. *At equality ($8$ retained $D$-directions and $7$ arbitrary products), exactly $2$ directions must be retained from each of the four disjoint $4$-element mask groups ($6^4 = 1,296$ masks; only $4$ masks survive Laurent Koszul tests at $a = 1$). Moreover, when $a \ne 1$, any **rational** rank-$47$ completion requires both*

$$
a \in (\mathbb{Q}^\times)^2 \qquad \text{and} \qquad b(b - a + 1) \in (\mathbb{Q}^\times)^2.
$$

*Proof sketch of the conic involution step ($a \ne 1$).* Retaining $9$ directions leaves $7$ omissions across the four disjoint $8 \times 8$ invertible contractions $M_0, M_1, M_2, M_3$, forcing omission counts $(2, 2, 2, 1)$. The three contractions $M_h, M_i, M_j$ with $2$ omissions each use $4 - 2 + 6 = 8$ terms and share all $6$ arbitrary columns $U, V$, making $V^T M_m^{-1} U$ nonsingular $6 \times 6$ diagonal; thus generic linear combinations of $M_h^{-1}, M_i^{-1}, M_j^{-1}$ have rank $\ge 6$. Setting $X = M_h^{-1} M_i$ and $Y = M_h^{-1} M_j$, direct polynomial expansion verifies the Clifford-like relations

$$
X^2 = Y^2 = I_8, \qquad X Y + Y X = c\,I_8, \qquad c \in \left\{\frac{2(a+1)}{a-1},\; \frac{2(2b-a+1)}{a-1}\right\},
$$

with $c^2 - 4 \ne 0$. Hence $J = X Y - Y X$ is invertible and swaps the $\pm s$ eigenspaces of $L = t X + u Y$ along the nonsingular projective conic $s^2 = t^2 + c t u + u^2$, giving $\operatorname{rk}(s M_h^{-1} + t M_i^{-1} + u M_j^{-1}) = \operatorname{rk}(s I_8 + L) = 4 < 6$ at infinitely many points off the six exceptional lines, a contradiction. At $8$ retained directions, setting $s = 0$ forces a diagonal entry to vanish at a root of $t^2 + c t + 1 = 0$, requiring discriminant $c^2 - 4 \in (\mathbb{Q}^\times)^2$ for both values of $c$. $\square$

---

## Verification

**Reproducible computational certificates.** The commands below check the family, the fixed first-list determinant certificates and the tail calculations. Read [Family.md](../../proofs/Family48/Family.md) and [Directions.md](../../proofs/Family48/Directions.md) for the linear algebra and exact hypotheses.

**Archived computational exclusions.** The full three-leg coverage of Theorem 2 and the replacement and block counts of Theorem 3 use [additional proof material](../../Matrix-search-eliminations.md#3-how-much-of-the-48-product-reference-can-survive). The commands below do not traverse all the subsets counted in Theorem 3. See also the [two-factor restriction](two-factor-retention.md).

Run from the repository root with .NET 11. The scripts generate `Rebuilt.json` and `Check.log` locally.

```sh
cd proofs/Family48
dotnet run --file PencilFamily.cs -- Reference.json Rebuilt.json
dotnet run --file ConfirmFamily.cs -- Rebuilt.json Reference.json
dotnet run --file Conjugacy.cs -- Laurent.json PencilFamily.json
dotnet run --file All.cs -- Reference.json > Check.log
dotnet run --file Symbolic.cs -- Reference.json Check.log
dotnet run --file Intersections.cs -- Rebuilt.json Check.log
dotnet run --file Involutions.cs -- Reference.json
dotnet run --file Exterior.cs -- PencilFamily.json
dotnet run --file ExteriorBound.cs -- PencilFamily.json
cd ../..
```
