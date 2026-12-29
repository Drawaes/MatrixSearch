# Quotient-projected bilinear support obstructions, separator contractions, and multi-frame elementary basis shears

This document states and proves **two exact algebraic criteria valid over every field** $\mathbb{F}$:

1. **Theorem 1 (Quotient-projected relaxed bilinear support obstruction, pullback separator certificates, and $16 \times 16$ contraction filtering):** Testing whether a set of two-leg nonlinear slots $S \subseteq \{1, \dots, R\} \times \{0, 1, 2\}$ can close the residual $R_0 = T_4 - P(\theta)$—even when each two-leg product is relaxed from a rank-one outer product $\Delta L_r^{(a_r)} \otimes \Delta L_r^{(b_r)}$ to an **arbitrary $16 \times 16$ matrix** $M_r \in \mathbb{F}^{16} \otimes \mathbb{F}^{16}$ and all $48R$ single-leg Jacobian directions vary simultaneously—reduces exactly to Jacobian membership after projecting each tensor mode modulo the fixed-leg subspace $U_a(S) = \mathrm{span}\{L_r^{(a)} : (r, a) \in S\}$. Whenever $\Pi_S(R_0) \notin \Pi_S(\mathrm{im}\, J(P))$, pulling back any projected left-null witness via $w = \Pi_S^{\mathsf{T}} \tilde{w}$ yields an explicit original-coordinate separator certifying infeasibility and identifying, via $16 \times 16$ mode contractions, which candidate products can break the obstruction.
2. **Theorem 2 (Automorphism invariance of local $\langle 2, 2, 2 \rangle$ conciseness laws under linked elementary matrix-basis shears):** Linked row and inverse-column elementary shears on $\mathbb{F}^{4 \times 4}$ preserve $T_4 = \mathrm{tr}(XYZ)$ identically, so every exact rank-$R$ decomposition $P = T_4$ satisfies all four local $\langle 2, 2, 2 \rangle$ conciseness laws across all $216$ index-pair restrictions in **every** sheared basis frame simultaneously, whereas single-frame four-law candidates (`0 / 0 / 0 / 0` in the working basis) can fail local $\langle 2, 2, 2 \rangle$ conciseness immediately after a single signed unit shear.

Together, Theorems 1 and 2 explain two empirical bottlenecks uncovered in the lower-rank $(40 \le R \le 46)$ finite-field search on `3c9f24f1`:

- Why `0 / 6,306` live nonlinear repairs cleared the full homogeneous obstruction check and `509 / 509` replayed product-slot selections failed even the relaxed $16 \times 16$ bilinear + full-Jacobian equation before GPU refinement (witness-hit scoring selected slots with linearly dependent fixed legs or zero $16 \times 16$ contractions against remaining cokernel separators).
- Why `282 / 284` retained four-law (`0 / 0 / 0 / 0`) records had identical working and restored frames $(B_{\mathrm{inv}} = I_4^{\times 3})$ yet failed local $\langle 2, 2, 2 \rangle$ conciseness under a fixed panel of eight signed unit shears (`0 / 8` failures on [`fixtures/rank48.json`](../../fixtures/rank48.json)).

---

## 1. Quotient-projected relaxed bilinear support obstruction and separator contractions

Let $V = \mathbb{F}^{16}$ over an arbitrary field $\mathbb{F}$, let $T_4 \in V \otimes V \otimes V$ denote the $\langle 4, 4, 4 \rangle$ matrix multiplication tensor $\mathrm{tr}(XYZ)$, and let

$$
P(\theta) = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)} \in V \otimes V \otimes V
$$

have residual $R_0 = T_4 - P(\theta)$ and $4096 \times 48R$ differential $J(P) = \mathrm{d}P_{\theta}$. For each mode $f \in \{0, 1, 2\}$, let $a_f = (f + 1) \bmod 3$ and $b_f = (f + 2) \bmod 3$, and let $\tau_f : V \otimes (V \otimes V) \to V \otimes V \otimes V$ denote the linear isomorphism placing the first factor in mode $f$ and the $16 \times 16$ tensor in modes $(a_f, b_f)$.

Consider a set of distinct-product nonlinear slots

$$
S = \bigl\{(r_1, f_1), \dots, (r_k, f_k)\bigr\} \subseteq \{1, \dots, R\} \times \{0, 1, 2\} \qquad (r_1, \dots, r_k \text{ distinct}).
$$

In any simultaneous update $\Delta$ that holds leg $f_s$ fixed on each $(r_s, f_s) \in S$ $(\Delta L_{r_s}^{(f_s)} = 0)$ and modifies at most one leg on every remaining product $r \notin \{r_1, \dots, r_k\}$, Theorem 1(1) of [`multi-product-quadratic-obstruction-and-support-covers.md`](multi-product-quadratic-obstruction-and-support-covers.md) expands the exact tensor change as

$$
P(\theta + \Delta) - P(\theta) = J(P)\,\Delta + \sum_{(r, f) \in S} \tau_f\Bigl(L_r^{(f)} \otimes \bigl(\Delta L_r^{(a_f)} \otimes \Delta L_r^{(b_f)}\bigr)\Bigr).
$$

Relaxing each rank-one perturbation $\Delta L_r^{(a_f)} \otimes \Delta L_r^{(b_f)}$ to an arbitrary bilinear matrix $M_{r, f} \in V \otimes V$ and allowing an arbitrary full-Jacobian tangent vector $\xi \in \mathbb{F}^{48R}$ yields the **relaxed bilinear support subspace**:

$$
\mathcal{B}_ S(P) = \sum_{(r, f) \in S} \tau_f\bigl(\mathrm{span}\{L_r^{(f)}\} \otimes V \otimes V\bigr) \subseteq V \otimes V \otimes V.
$$

For each mode $a \in \{0, 1, 2\}$, define the fixed-leg subspace

$$
U_a(S) = \mathrm{span}\bigl\{L_r^{(a)} : (r, a) \in S\bigr\} \subseteq V,
$$

choose any linear projection $\pi_a : V \to V$ with $\ker \pi_a = U_a(S)$ (for example, iterative row-pivot elimination onto a coordinate complement of $U_a(S)$), and set

$$
\Pi_S = \pi_0 \otimes \pi_1 \otimes \pi_2 : V \otimes V \otimes V \longrightarrow V \otimes V \otimes V.
$$

**Theorem 1 (Quotient-projected bilinear feasibility, pullback separators, and $16 \times 16$ contraction filter).** Over every field $\mathbb{F}$ and for every slot set $S \subseteq \{1, \dots, R\} \times \{0, 1, 2\}$:

1. **Exact kernel identity and quotient-projected equivalence:** The kernel of $\Pi_S$ equals $\mathcal{B}_ S(P)$:

$$
\ker \Pi_S = U_0(S) \otimes V \otimes V + V \otimes U_1(S) \otimes V + V \otimes V \otimes U_2(S) = \mathcal{B}_ S(P).
$$

   Consequently, the $4096 \times (48R + 256|S|)$ relaxed bilinear + full-Jacobian system $J(P)\,\xi + \sum_{(r, f) \in S} \tau_f(L_r^{(f)} \otimes M_{r, f}) = R_0$ is solvable over $\mathbb{F}$ if and only if

$$
\Pi_S(R_0) \in \Pi_S\bigl(\mathrm{im}\, J(P)\bigr) = \mathrm{span}\Bigl\{\tau_a\bigl(\pi_a(E_i) \otimes \pi_{a_a}(L_t^{(a_a)}) \otimes \pi_{b_a}(L_t^{(b_a)})\bigr) : 1 \le t \le R,\; a \in \{0, 1, 2\},\; 0 \le i < 16\Bigr\}.
$$

   In particular, any simultaneous update holding leg $f_s$ fixed on $(r_s, f_s) \in S$ and modifying at most one leg on every other product $r \notin \{r_1, \dots, r_k\}$ can satisfy $P(\theta + \Delta) = T_4$ **only if** $\Pi_S(R_0) \in \Pi_S(\mathrm{im}\, J(P))$.
2. **Original-coordinate pullback separator certificates and redundant fixed legs:** $\Pi_S(R_0) \notin \Pi_S(\mathrm{im}\, J(P))$ if and only if there exists $\tilde{w} \in V \otimes V \otimes V$ such that $\tilde{w}^{\mathsf{T}} \Pi_S(v) = 0$ for all $v \in \mathrm{im}\, J(P)$ and $\tilde{w}^{\mathsf{T}} \Pi_S(R_0) = 1$. Setting $w = \Pi_S^{\mathsf{T}} \tilde{w} \in \mathbb{F}^{4096}$ produces an explicit original-coordinate separator satisfying all three conditions simultaneously:

$$
w^{\mathsf{T}} J(P) = 0, \qquad w^{\mathsf{T}} \tau_f\bigl(L_r^{(f)} \otimes (V \otimes V)\bigr) = 0 \quad \forall\, (r, f) \in S, \qquad w^{\mathsf{T}} R_0 = 1.
$$

   Moreover, if a candidate slot $(r', f')$ has $L_{r'}^{(f')} \in U_{f'}(S)$ (equivalently $\pi_{f'}(L_{r'}^{(f')}) = 0$), then $U_{f'}(S \cup \{(r', f')\}) = U_{f'}(S)$ and $\mathcal{B}_ {S \cup \{(r', f')\}}(P) = \mathcal{B}_ S(P)$, so adding $(r', f')$ cannot eliminate any separator of $S$.
3. **Necessary $16 \times 16$ separator-contraction condition for slot augmentation:** Let $w \in \mathbb{F}^{4096}$ be any separator satisfying (2) for $S$. For any candidate slot $(r', f') \notin S$, define its $16 \times 16$ mode-$f'$ contraction matrix $C_{r', f'}(w) \in \mathbb{F}^{16 \times 16}$ by

$$
\bigl(C_{r', f'}(w)\bigr)_ {j, l} = w^{\mathsf{T}} \tau_{f'}\bigl(L_{r'}^{(f')} \otimes E_j \otimes E_l\bigr) = \sum_{i=0}^{15} L_{r'}^{(f')}[i]\, w_{\tau_{f'}(i, j, l)} \qquad (0 \le j, l < 16).
$$

   If two coordinate lock masks $\Lambda_{a_{f'}}, \Lambda_{b_{f'}} \subseteq \{0, \dots, 15\}$ freeze the corresponding entries on modes $a_{f'}$ and $b_{f'}$ ($\Delta L_{r'}^{(a_{f'})}[j] = 0$ for $j \in \Lambda_{a_{f'}}$ and $\Delta L_{r'}^{(b_{f'})}[l] = 0$ for $l \in \Lambda_{b_{f'}}$), and $(C_{r', f'}(w))_ {j, l} = 0$ for every unlocked pair $(j, l) \in (\{0, \dots, 15\} \setminus \Lambda_{a_{f'}}) \times (\{0, \dots, 15\} \setminus \Lambda_{b_{f'}})$, then $w$ remains an exact separator for the augmented system (including when $\Lambda_{a_{f'}} = \Lambda_{b_{f'}} = \varnothing$, where $C_{r', f'}(w) = 0 \implies \Pi_{S \cup \{(r', f')\}}(R_0) \notin \Pi_{S \cup \{(r', f')\}}(\mathrm{im}\, J(P))$).

*Proof.* (1) For each mode $a \in \{0, 1, 2\}$, choose a basis of $V$ extending a basis of $U_a(S) = \ker \pi_a$ by a basis of a complement $W_a \cong V / U_a(S)$ on which $\pi_a$ acts injectively. In the induced tensor-product basis of $V \otimes V \otimes V = \bigoplus_{X_0 \in \{U_0, W_0\}} \bigoplus_{X_1 \in \{U_1, W_1\}} \bigoplus_{X_2 \in \{U_2, W_2\}} X_0 \otimes X_1 \otimes X_2$, the map $\Pi_S = \pi_0 \otimes \pi_1 \otimes \pi_2$ is injective on $W_0 \otimes W_1 \otimes W_2$ and annihilates the seven remaining summands, whose sum equals $U_0(S) \otimes V \otimes V + V \otimes U_1(S) \otimes V + V \otimes V \otimes U_2(S)$. Because $U_f(S) = \mathrm{span}\{L_r^{(f)} : (r, f) \in S\}$, we have $\tau_f(U_f(S) \otimes V \otimes V) = \sum_{(r, f) \in S} \tau_f(\mathrm{span}\{L_r^{(f)}\} \otimes V \otimes V)$, so $\ker \Pi_S = \mathcal{B}_ S(P)$. For any linear map $\Pi_S$ and subspace $\mathcal{J} = \mathrm{im}\, J(P)$, $R_0 \in \mathcal{J} + \ker \Pi_S$ holds if and only if $\Pi_S(R_0) \in \Pi_S(\mathcal{J})$. Applying $\Pi_S$ to each Jacobian column $\tau_a(E_i \otimes L_t^{(a_a)} \otimes L_t^{(b_a)})$ gives $\tau_a(\pi_a(E_i) \otimes \pi_{a_a}(L_t^{(a_a)}) \otimes \pi_{b_a}(L_t^{(b_a)}))$.

(2) By linear duality over $\mathbb{F}$, $\Pi_S(R_0) \notin \Pi_S(\mathrm{im}\, J(P))$ holds if and only if there is a linear functional $\tilde{w}^{\mathsf{T}}$ vanishing on $\Pi_S(\mathrm{im}\, J(P))$ with $\tilde{w}^{\mathsf{T}} \Pi_S(R_0) = 1$. Writing $w = \Pi_S^{\mathsf{T}} \tilde{w}$ gives $w^{\mathsf{T}} J(P) = \tilde{w}^{\mathsf{T}} \Pi_S J(P) = 0$ and $w^{\mathsf{T}} R_0 = \tilde{w}^{\mathsf{T}} \Pi_S(R_0) = 1$. For every $(r, f) \in S$ and $M \in V \otimes V$, $\tau_f(L_r^{(f)} \otimes M) \in \mathcal{B}_ S(P) = \ker \Pi_S$, hence $w^{\mathsf{T}} \tau_f(L_r^{(f)} \otimes M) = \tilde{w}^{\mathsf{T}} \Pi_S \tau_f(L_r^{(f)} \otimes M) = 0$. If $\pi_{f'}(L_{r'}^{(f')}) = 0$, then $L_{r'}^{(f')} \in U_{f'}(S)$, so $U_{f'}(S \cup \{(r', f')\}) = U_{f'}(S)$ and $\mathcal{B}_ {S \cup \{(r', f')\}}(P) = \mathcal{B}_ S(P)$.

(3) Any bilinear perturbation $M = \sum_{j \notin \Lambda_{a_{f'}}} \sum_{l \notin \Lambda_{b_{f'}}} M_{j, l} E_j \otimes E_l$ supported on the unlocked coordinates of slot $(r', f')$ satisfies

$$
w^{\mathsf{T}} \tau_{f'}\bigl(L_{r'}^{(f')} \otimes M\bigr) = \sum_{j \notin \Lambda_{a_{f'}}} \sum_{l \notin \Lambda_{b_{f'}}} M_{j, l}\, \bigl(C_{r', f'}(w)\bigr)_ {j, l} = 0.
$$

Because $w$ already annihilates $\mathrm{im}\, J(P)$ and $\mathcal{B}_ S(P)$ while $w^{\mathsf{T}} R_0 = 1$, $w$ separates $R_0$ from $\mathrm{im}\, J(P) + \mathcal{B}_ S(P) + \tau_{f'}(\mathrm{span}\{L_{r'}^{(f')}\} \otimes M_{\mathrm{unlocked}})$ ([`TestProjectedNonlinearSupport`](../../src/Subproblems/ProjectedSupport.cs), [`CountUnlockedSeparatorContractions`](../../src/Subproblems/ProjectedSupport.cs)). $\square$

### Quotient-volume concentration and scope limitations of Theorem 1

- **Mode concentration maximizes quotient equation reduction:** Write $q_a = 16 - \dim U_a(S)$ for the remaining quotient dimension on mode $a \in \{0, 1, 2\}$, so the quotient tensor space has dimension $Q = q_0 q_1 q_2$. Adding one linearly independent fixed leg on mode $f$ reduces $Q$ by $\Delta Q_f = q_{a_f} q_{b_f} = Q / q_f$, which is strictly maximized on the mode $f$ with the **smallest** positive remaining dimension $q_f$ (and simultaneously allows multiple rank-one two-leg perturbations $\sum_{r} \Delta L_r^{(a_f)} \otimes \Delta L_r^{(b_f)}$ sharing fixed mode $f$ to build higher-rank tensors on modes $(a_f, b_f)$). Spreading $14$ slots evenly as $(5, 5, 4)$ leaves $11 \times 11 \times 12 = 1,452$ quotient equations—exceeding the entire generic projected Jacobian dimension $40 \times (11 + 11 + 12 - 2) = 1,280$ at $R = 40$—whereas concentrating positive-contraction slots along the leading mode reaches $\Pi_S(R_0) \in \Pi_S(\mathrm{im}\, J(P))$ at $|S| \in [12, 16]$ across all twelve `R40`–`R46` four-law seeds (`11`–`14` nontrivial single-mode dimensions on eight of twelve seeds).
- **Necessary condition, not sufficient for rank-one closure:** $\Pi_S(R_0) \in \Pi_S(\mathrm{im}\, J(P))$ certifies that $R_0 \in \mathrm{im}\, J(P) + \mathcal{B}_ S(P)$ when each two-leg product $(r, f) \in S$ may contribute an arbitrary $16 \times 16$ matrix $M_{r, f}$ and all $48R$ Jacobian columns may move linearly at once. An actual single-pass repair additionally requires each $M_{r, f} = \Delta L_r^{(a_f)} \otimes \Delta L_r^{(b_f)}$ to have matrix rank at most $1$ and restricts each helper product $h \notin \{r_1, \dots, r_k\}$ to move at most one leg (rather than a sum over all three legs of $h$).
- **Dependence on fixed-leg choice $S$:** Exclusion of a particular slot set $S$ rules out only single-step updates whose multi-leg products are contained in $S$ (with the designated legs fixed). Three-leg product replacements, larger or different slot sets $S'$, and multi-step trajectories remain open.

---

## 2. Automorphism invariance of local $\langle 2, 2, 2 \rangle$ conciseness laws under elementary shears

Identify $V = \mathbb{F}^{16}$ with $\mathbb{F}^{4 \times 4}$ via row-major indexing $E_{r, c} \leftrightarrow 4r + c$ $(0 \le r, c < 4)$, so that $T_4(X, Y, Z) = \mathrm{tr}(XYZ)$ corresponds to $T_4 = \sum_{i, j, k = 0}^{3} E_{i, j} \otimes E_{j, k} \otimes E_{k, i}$.

For each mode $a \in \{0, 1, 2\}$, distinct matrix indices $i \ne j \in \{0, 1, 2, 3\}$, and scalar $s \in \mathbb{F}$, let $S_{i, j}(s) = I_4 + s E_{i, j} \in \mathrm{SL}_ 4(\mathbb{F})$ (with inverse $S_{i, j}(s)^{-1} = I_4 - s E_{i, j} = S_{i, j}(-s)$), and define the **linked elementary basis shear** $\Phi_{a, i, j, s} : V^{\otimes 3} \to V^{\otimes 3}$ on each simple tensor $A^{(0)} \otimes A^{(1)} \otimes A^{(2)}$ by replacing:

- factor $A^{(a)}$ by $S_{i, j}(s)\, A^{(a)}$ (adding $s$ times row $j$ of $A^{(a)}$ to row $i$ of $A^{(a)}$), and
- factor $A^{((a + 2) \bmod 3)}$ by $A^{((a + 2) \bmod 3)}\, S_{i, j}(-s)$ (subtracting $s$ times column $i$ of $A^{((a + 2) \bmod 3)}$ from column $j$ of $A^{((a + 2) \bmod 3)}$),

leaving factor $A^{((a + 1) \bmod 3)}$ unchanged.

**Theorem 2 (Elementary matrix-basis shear invariance of local $\langle 2, 2, 2 \rangle$ conciseness laws).** Over every field $\mathbb{F}$:

1. **Exact stabilization of $T_4$ and invertibility:** For every $a \in \{0, 1, 2\}$, $i \ne j \in \{0, 1, 2, 3\}$, and $s \in \mathbb{F}$, the linear automorphism $\Phi_{a, i, j, s}$ satisfies $\Phi_{a, i, j, s}^{-1} = \Phi_{a, i, j, -s}$, preserves tensor rank and residual Hamming weight only up to basis change while preserving exactness identically:

$$
\Phi_{a, i, j, s}(T_4) = T_4, \qquad P = T_4 \iff \Phi_{a, i, j, s}(P) = T_4.
$$

2. **Universal multi-frame satisfaction on exact decompositions:** If $P = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)} = T_4$, then for **every** finite composition $\Phi = \Phi_{a_1, i_1, j_1, s_1} \circ \cdots \circ \Phi_{a_m, i_m, j_m, s_m}$ of linked elementary shears (spanning the full $\mathrm{SL}_ 4(\mathbb{F})^3$ stabilizer of $T_4$) and every one of the $216$ index-pair restrictions $\Pi_b$ $(b \in \{0, \dots, 215\})$:

$$
\bigl|A_b\bigl(\Phi(P)\bigr)\bigr| \ge 7, \qquad s_{b, m}\bigl(\Phi(P)\bigr) = 4, \qquad \rho_{b, m}\bigl(\Phi(P)\bigr) \ge 7, \qquad \sigma_{b, m}\bigl(\Phi(P)\bigr) \ge 8 \qquad \forall\, m \in \{0, 1, 2\}.
$$

3. **Strict separation from single-frame four-law completeness:** Passing all four local $\langle 2, 2, 2 \rangle$ laws across all $216$ blocks in the standard basis $(B_{\mathrm{inv}} = I_4^{\times 3})$ does **not** imply passing them after a single signed unit shear $\Phi_{a, i, j, \pm 1}$ when $P \ne T_4$. Specifically, across the twelve four-law (`0 / 0 / 0 / 0`) lower-rank records $(40 \le R \le 46)$ in [`fixtures/field/clean_lower40_45.json`](../../fixtures/field/clean_lower40_45.json), `12 / 12` satisfy all four laws on all $216$ standard-basis blocks while failing at least one shear in the fixed eight-shear panel

$$
\mathcal{S}_ 8 = \bigl\{(0, 1, 2, -1),\; (1, 3, 0, +1),\; (1, 2, 0, +1),\; (0, 0, 2, +1),\; (0, 3, 2, +1),\; (2, 2, 0, -1),\; (0, 0, 1, -1),\; (0, 2, 0, -1)\bigr\},
$$

   whereas [`fixtures/rank48.json`](../../fixtures/rank48.json) passes `72 / 72` signed unit shears (`0 / 15,552` failing sheared blocks) over $\mathbb{F}_ 7$, $\mathbb{F}_ {11}$, and $\mathbb{F}_ {13}$.

*Proof.* (1) By cyclic symmetry of $\mathrm{tr}(XYZ) = \mathrm{tr}(YZX) = \mathrm{tr}(ZXY)$, it suffices to verify $a = 0$ directly on the basis expansion $T_4 = \sum_{u, v, w = 0}^{3} E_{u, v} \otimes E_{v, w} \otimes E_{w, u}$. For $a = 0$, $\Phi_{0, i, j, s}$ maps $E_{u, v} \mapsto S_{i, j}(s)\, E_{u, v} = E_{u, v} + s\,\delta_{u, j} E_{i, v}$ on mode $0$ and $E_{w, u} \mapsto E_{w, u}\, S_{i, j}(-s) = E_{w, u} - s\,\delta_{u, i} E_{w, j}$ on mode $2$:

$$
\begin{aligned}
\Phi_{0, i, j, s}(T_4)
&= \sum_{u, v, w = 0}^{3} \bigl(E_{u, v} + s\,\delta_{u, j} E_{i, v}\bigr) \otimes E_{v, w} \otimes \bigl(E_{w, u} - s\,\delta_{u, i} E_{w, j}\bigr) \\
&= T_4 + s \sum_{v, w = 0}^{3} E_{i, v} \otimes E_{v, w} \otimes E_{w, j} - s \sum_{v, w = 0}^{3} E_{i, v} \otimes E_{v, w} \otimes E_{w, j} - s^2 \sum_{v, w = 0}^{3} \delta_{i, j}\, E_{i, v} \otimes E_{v, w} \otimes E_{w, j} \\
&= T_4,
\end{aligned}
$$

because $i \ne j \implies \delta_{i, j} = 0$. The cases $a = 1$ and $a = 2$ follow identically by cyclically shifting $(0, 1, 2)$, and $S_{i, j}(-s)\, S_{i, j}(s) = I_4$ gives $\Phi_{a, i, j, -s} \circ \Phi_{a, i, j, s} = \mathrm{id}$.

(2) If $P = T_4$, then $\Phi(P) = \Phi(T_4) = T_4$ by repeated application of (1), so $\Phi(P)$ is itself an exact rank-$R$ decomposition of $T_4$ in the standard basis. Applying Theorem 1 and Proposition 2 of [`local-2x2x2-conciseness-paired-rank-and-partition-floors.md`](local-2x2x2-conciseness-paired-rank-and-partition-floors.md) to $\Phi(P) = T_4$ forces $|A_b(\Phi(P))| \ge 7$, $s_{b, m}(\Phi(P)) = 4$, $\rho_{b, m}(\Phi(P)) \ge 7$, and $\sigma_{b, m}(\Phi(P)) \ge 8$ for every $b \in \{0, \dots, 215\}$ and $m \in \{0, 1, 2\}$.

(3) Direct evaluation of $\mathcal{S}_ 8$ in [`ProjectedSupportCheck.cs`](../../tools/Rank47/Corrections/ProjectedSupportCheck.cs) and [`EvaluateShearPanel8`](../../src/Subproblems/ShearPanel.cs) certifies all twelve finite-field separation witnesses alongside the exact rank-48 control. $\square$

---

## 3. Reproducible CPU verification

Run from the repository root with `.NET 11` (no GPU or Python required):

```sh
dotnet run --file tools/Rank47/Corrections/ProjectedSupportCheck.cs
dotnet test tests/MatrixSearch.Tests -c Release --filter ProjectedSupportAndShearTests
```

`ProjectedSupportCheck.cs` independently verifies:

- Exact agreement between quotient-projected Jacobian membership $\Pi_S(R_0) \in \Pi_S(\mathrm{im}\, J(P))$ and direct $4096 \times (48R + 256|S|)$ augmented matrix elimination across $16 / 16$ synthetic rank-$6$ test systems, plus original-coordinate verification of every pulled-back separator $w = \Pi_S^{\mathsf{T}} \tilde{w}$.
- `12 / 12` planted multi-product two-leg + 14-helper perturbations of [`fixtures/rank48.json`](../../fixtures/rank48.json) over $\mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}$ (`12 / 12` incomplete subsets rejected with verified pullback certificates, `12 / 12` complete slot sets accepted).
- Exact stabilization $\Phi_{a, i, j, s}(T_4) = T_4$ across all $4,096$ entries and `0 / 72` failing signed unit shears (`0 / 15,552` sheared $\langle 2, 2, 2 \rangle$ blocks) on [`fixtures/rank48.json`](../../fixtures/rank48.json) over $\mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}$.
- Across all $12$ lower-rank four-law (`0 / 0 / 0 / 0`) seeds in [`fixtures/field/clean_lower40_45.json`](../../fixtures/field/clean_lower40_45.json) (including the upgraded `R41` $\mathbb{F}_ 7$ `122`-error / `2`-target-hole / `25`-exact-block and `R44` $\mathbb{F}_ 7$ `75`-error / `16`-target-hole / `10`-exact-block records): working-frame `0 / 0 / 0 / 0` completeness, verified linear and 2-slot projected separator certificates, zero-contraction invariance (Theorem 1(3)), `12 / 12` upgrades to relaxed-bilinear-compatible supports via $16 \times 16$ separator-contraction augmentation, and `12 / 12` basis-dependent local $\langle 2, 2, 2 \rangle$ failure detections by $\mathcal{S}_ 8$.
