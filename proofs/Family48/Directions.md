# Excluding 45 retained directions on the first list

Consider an exact bilinear formula for ordinary 4×4 matrix multiplication over the rationals. Call its first list B by cyclically rotating tr(XYZ). Suppose it uses all 32 rank-one directions of the first list in Reference.json, any 13 of its 16 rank-two directions, and two arbitrary B matrices F and H. All A and C factors are free. We show this impossible, including all four pairs of ranks for F,H. This bound concerns overlap with a fixed reference. It gives no absolute lower bound of 48.

Run with a .NET 10 SDK in the extracted directory.

    dotnet run --file All.cs -c Release -- Reference.json > Check.log
    dotnet run --file Symbolic.cs -c Release -- Reference.json Check.log

All.cs checks the fixed data and writes a certificate for each univariate identity. The six fields are the support mask over indices 32 through 47, the 16 entries of z, the row and column indices of the minor, its coefficient and its exponent. All indices start at zero. Symbolic.cs uses the same input and these minor selections. It obtains the frame vectors from the other two reference lists, constructs the residual directly and uses polynomial arithmetic and determinant expansion by subsets. This double-checks the determinants and coverage. The proofs about arbitrary unknown factors below also require the linear algebra arguments.

## The cut and witnesses

Write T as Σ A_t ⊗ B_t ⊗ C_t with coefficients δ_{jj′}δ_{kk′}δ_{ii′} at positions (ij,j′k′,ki′). The first list is now B. Change coordinates by right multiplying B by diag(L,L) with L=[[1,1],[1,−1]] and left multiplying C by the inverse. Scalars can move between the three factors of a summand. All.cs checks the input identity and derives everything about the fixed B directions in the changed coordinates.

For B_t=U_t V_tᵀ of rank r_t, use row indices (i,k′,j) and column indices (i′,k,j′). The coefficient matrix is I₆₄. Splitting the index of U_t,V_t into r_t columns factors the identity as LR with first matrix entries A_t[i,j] V_t[k′,h] and second matrix entries C_t[k,i′] U_t[j′,h]. Transpose the reverse product and write W=(RL)ᵀ. Its blocks are

    W_{ts} = V_tᵀ C_s A_t U_s.

Write e=r_F+r_H−6. The internal size is 32+26+r_F+r_H=64+e. The identity has rank 64, so e=0,1,2. The complementary projector I−W has rank e. Factoring it and multiplying block t,s on the left and right by U_t,V_sᵀ gives matrices M_t,N_s each with e columns such that

    B_t C_s A_t B_s = δ_ts B_t − M_t N_sᵀ.                      (1)

The F,H principal block J of W has a fixed space of dimension at least six since I−J has rank at most e. All four A,C factors at F,H have rank at least two. Indeed if rank A_F≤1 the first block row of J has image of dimension at most two. The second has at most four. Equality is necessary and J then fixes the direct sum of these two images. Its F,F block must fix a two-dimensional space, impossible. Swap the two slots or transpose the block argument for C.

The checker finds eight pairs x_g,y_g such that x_gᵀ B_t y_g selects exactly four of the 32 fixed rank-one terms among the reference list. These groups partition the 32 and all sixteen reference rank-two directions D vanish on all eight tests. The contraction has rank four with spaces {u x_gᵀ} and {y_g vᵀ}. Each free A and C lies outside the corresponding space by the rank-two lower bound. If just one free term contributes, subtracting that term leaves rank five, impossible with four retained terms. If both contribute, let p,q be the ranks of their A and C lists modulo those two spaces respectively. Factoring the difference through six columns with factor ranks 4+p and 4+q yields rank at least 4+p+q−2. Thus p=q=1 and

    A_F=μ A_H + u x_gᵀ,    C_F=ν C_H + y_g vᵀ,    μν≠0.

Modulo the image of [μ V_Fᵀ ; V_Hᵀ] (vertical stacking), expansion gives

    J ≡ z [ν x_gᵀ U_F, x_gᵀ U_H] + (vᵀu) w [x_gᵀ U_F,0],
    z=(V_Fᵀ C_H u,0),    w=(V_Fᵀ y_g,0).

If vᵀu=0 the image has dimension at most five. Six independent fixed vectors force this image of dimension at most four and the lines w,z to form a direct sum fixed by J. Yet Jw has z coefficient ν x_gᵀ F y_g ≠ 0. Thus F,H vanish on all eight tests.

## Four-term frames

In each group g scale each B_{g,i}=b_i d_rᵀ/((x_gᵀ b_i)(d_rᵀ y_g)), indexing its left direction by i and its right by r. The tight rank-four contraction forces A_{g,i}=q_{g,r} x_gᵀ and C_{g,i}=y_g p_{g,i}, with rows p and columns q forming dual bases in that group's matching of i with r.

Fix a left label i. Its four groups g have linearly independent y_g, checked directly. Call an occurrence s=(g,i) usable when N_s=0 and F y_g,H y_g are both nonzero. There are at least two usable occurrences.

* When e=0, ker F and ker H have dimensions summing to two.
* When e=1, take F invertible and H of rank three. Then M_F≠0. Otherwise (1) gives C_F A_F=F⁻¹ and C_H A_F H=0, contradicting rank C_H≥2. If N_s≠0 then (1) at F,s forces F y_g to lie on the line im M_F. This excludes at most one group, while ker H can exclude at most one more.
* When e=2 both are invertible. At least one of M_F,M_H has rank two. If both had rank at most one, the diagonal blocks in (1) would force A_F and C_H each to have rank at least three. Then C_H A_F has rank at least two, contradicting (1) at F,H. Choose M_F of rank two. Now N_s≠0 implies M_F N_sᵀ≠0 so F y_g belongs to im M_F. This excludes at most two groups.

Take a usable g and any other h containing i. They have exactly two common left labels i,l. Equation (1) at t=(h,j), s=(g,i) says

    (d_{r(h,j)}ᵀ y_g) (p_{g,i} q_{h,r(h,j)}) (x_hᵀ b_i)=0.

The first factor is nonzero for exactly the two j outside {i,l}, as checked from B. The last is nonzero. Thus p_{g,i}=α p_{h,i}+β p_{h,l}. Use the tensor identity for arbitrary P,

    Σ_t B_t ⊗ A_t P C_t = P ⊗ I₄.

Set P=B_{h,i} and multiply the second factor by p_{g,i} on the left. Only group h contributes among the first 32. For each of the other 15 terms, (1) at t,s forces p_{g,i} A_t b_i=0 unless B_t y_g=0. Hence

    β (B_{h,i}−B_{h,l}) ⊗ p_{h,l}

is in the tensor product of span{D : D y_g=0} with the row space. Whenever the difference lies outside this span, β=0 and the two p lines coincide. The checker verifies that for any two usable groups these forced equalities connect all four occurrences. Transpose all factors, exchanging A and C as well, and repeat. For the transposed problem (1) exchanges the roles of M and N. Thus p_{g,i} has a common line p_i for each i and q_{g,r} has a common line q_r for each r.

## Two parameters

For every left and right label pair the groups containing both either match them once or put them in different slots in three groups. Thus p_i q_r is nonzero exactly on the matched pairs. Label the eight sign lines by normalizing their first sign to +, then reading their last three signs as binary digits with + equal to 1 and − equal to 0. Use row order (7,2,6,3,4,1,5,0) and column order (2,7,0,5,1,4,3,6). The 8×8 matrix of pairings has diagonal nonzero entries in both diagonal blocks, with every off-diagonal entry in those blocks zero. Each other block has zero diagonal and all other entries nonzero. Scale the first four p and q to make the first block identity, choosing those rows and columns as coordinate bases. The other columns form an invertible matrix Q since the last diagonal block is invertible. The other rows are Q⁻¹ up to scaling, so Q and its inverse have zero diagonals.

Each principal three-by-three determinant vanishes. Consequently the ratios −Q_ij/Q_ji multiply to one on every triangle, so row scalings make Q skew symmetric. Arbitrary row and column scalings here are allowed by scaling the projective representatives and maintaining the dual first basis. By diagonal congruence and a common scalar make entries 01,02,03,12 equal to one. Explicitly use scalar s=Q_12/(Q_01 Q_02) and diagonal entries 1 and 1/(s Q_0j) for j=1,2,3. Denote the two remaining upper entries 13,23 by a,b. Then a b (b−a+1) ≠ 0. The last four rows p can be taken as (b−a+1) Q⁻¹. These are the last four entries of the P and Q arrays in Slice, with Q stored by columns. For any matched pair, duality now fixes its product using q_r p_i/(p_i q_r).

## Determinants

Contract B against a matrix z with the entrywise pairing. Remove the 32 known products. The resulting 16×16 matrix on A,C must be a sum of outer products from active D and at most two free terms. For z with ones in zero-based positions 9 and 12 and zeros elsewhere only four D are active. Multiply the residual by 4ab(b−a+1). The minor on rows (3,4,8,9,6,14,2,5) and columns (12,4,10,15,0,7,2,3) in All.cs is

    256 (a−1)^4 a^7 b^7 (b−a+1)^6.

Indeed each entry has degree at most five after clearing the denominators 4 and 1,a,b,b−a+1 up to signs. Exact evaluation on 41×41 distinct grid points proves this identity by interpolation. The unscaled rank is at most six, so a=1.

Set a=1 and scale by 4b. Each entry now has degree at most three in b. For each omitted triple the checker exhibits a functional active on a set of w=6 or 7 of the sixteen D including all three omitted ones. A w-row minor is c b^k with c nonzero. The checker proves this polynomial identity at 3w+1 points with k≤3w. The rank is therefore at least w, but only w−3+2=w−1 products can contribute. This contradiction finishes the proof. The same rational rank calculations and polynomial identities apply over any field of characteristic zero.

## Additional restriction when the 32 products have the two-parameter form

Assume the 32 rank-one products are already in the form above for some a,b with ab(b−a+1)≠0, including the indicated weights on all three lists. The remaining 15 products cannot use even 11 of the 16 D directions on B, with all choices on A,C allowed. This conclusion uses an extra hypothesis on the 32 products. The argument for 45 retained directions deduced that hypothesis. We have not deduced it just from 43 or 44 retained directions.

    dotnet run --file PencilFamily.cs -c Release -- Reference.json Rebuilt.json
    dotnet run --file Intersections.cs -c Release -- Rebuilt.json Check.log

We check k=4 and k=5 omitted D directions with k−1 free products. The 16 D split into four disjoint sets of four with masks 57856,5264,2372,43. Symbolic.cs verifies the same bivariate determinant above for a functional on each set. The four functionals, in order, have nonzero entries (+1,+1) on (9,12), (−1,−1) on (8,13), (−1,+1) on (8,13) and (−1,+1) on (9,12). At least one functional misses an originally active direction. At most three retained products and four free products contribute there. Thus a=1.

For a=1 the verified family in PencilFamily.json expresses the residual exactly as Σ D_i ⊗ u_i ⊗ v_i in B,A,C order, absorbing scalars into the factors. Intersections.cs checks 198 functional supports S on which both {u_i} and {v_i} for i in S are independent. The matrix slice on A,C then has rank |S| with column and row spaces U_S and V_S equal to those spans. The checker uses elimination over Laurent polynomials in b. It accepts only pivots consisting of a nonzero constant times a power of b. These pivots stay nonzero throughout the domain. For each support it constructs annihilators by elimination, checks every pairing and uses ranks of stacked annihilators to bound dimensions of intersections from above.

Let d_S count omitted indices in S. If d_S=k, the original rank exceeds the available product count. If d_S=k−1 the test is tight. All k−1 free products must be active, with their A factors independent and lying in U_S and their C factors independent and lying in V_S. Intersect these spaces over all tight tests. Both intersections must have dimension at least k−1. Intersecting each further with the corresponding space of any other support Z must leave dimension at least d_Z. Indeed, quotienting by the respective common space kills every free product, leaving at most |Z|−d_Z contributions to a slice of original rank |Z|.

For the final 32 cases, two of the four disjoint supports G,H have k−1 omissions in their union. The combined eight columns are independent, as are the eight rows. Every linear combination of these two slices with both coefficients nonzero therefore has rank eight. Exactly eight products are available. A free product active on both tests would vanish for some such combination. Thus each free product is active on precisely one of G,H. Each of the slices now uses exactly four terms and forces their A and C factors into its own column and row spaces.

Project the residual on A modulo U_G and on C modulo V_H. This kills every free product and all retained products belonging to G or H. For a further tested support S put Z=S outside G and H. The checker finds S with an omission in Z for which the original columns on G and Z are jointly independent and the original rows on H and Z are jointly independent. Hence the projected slice has rank |Z|, but fewer than |Z| products remain available.

| Omitted | Direct rank failures | Intersection failures | Projection failures | Total |
| --- | ---: | ---: | ---: | ---: |
| 4 | 1,772 | 48 | 0 | 1,820 |
| 5 | 2,960 | 1,376 | 32 | 4,368 |

## Bound of eight retained D directions under the same 32-product hypothesis

    dotnet run --file Involutions.cs -c Release -- Reference.json
    dotnet run --file Exterior.cs -c Release -- PencilFamily.json

Assume the specified 32 products and suppose nine distinct D directions occur in the remaining 15 slots. Choose one term per direction as retained. Treat the remaining six terms as arbitrary, padding shorter formulas with zero terms. This covers any count of retained directions from nine upwards.

### Three invertible contractions

Number the four masks above from 0 to 3 in the given order. Write Mᵢ for the corresponding scaled 8×8 submatrix from the determinant proof and w=b−a+1. Suppose a≠1. Each Mᵢ has determinant 256 (a−1)⁴ a⁷ b⁷ w⁶ and requires at least eight active terms. A mask with d omissions can use at most 4−d+6 terms, so d≤2. Seven omissions across four disjoint masks force counts 2,2,2,1. The three masks with two omissions each use exactly eight active products. They share all six arbitrary terms.

Write U,V for the matrices of six shared left and right columns after the 8×8 projection. For each of the three tight contractions the eight columns on each side form a basis. Inverting this basis factorization shows that Vᵀ Mᵢ⁻¹ U is diagonal with six nonzero diagonal entries, the reciprocals of the corresponding term weights. Thus any linear combination of the three inverses, except on a union of six proper planes in coefficient space, has rank at least six.

Among the three tight indices there is exactly one h whose partner 3−h is absent. Call the other two i,j. Put H=Mₕ, X=H⁻¹Mᵢ and Y=H⁻¹Mⱼ. Involutions.cs computes the polynomial matrices from the 32 products, clearing inverses by the adjugate. For all four choices of h, entry by entry it verifies

    X² = Y² = I,    XY + YX = c I,
    c = 2(a+1)/(a−1)           if h is 0 or 3,
    c = 2(2b−a+1)/(a−1)        if h is 1 or 2.

In the first case (a−1)²(c²−4)=16a. In the second it is 16bw. Both are nonzero in the domain. Thus J=XY−YX is invertible since J²=(c²−4)I. It anticommutes with X and Y, hence also with L=tX+uY. We have L²=(t²+ctu+u²)I.

Work over the algebraic closure. On the nonsingular conic s²=t²+ctu+u² with s≠0, the two eigenvalues of L are s and −s, with J interchanging their eigenspaces. Each eigenspace has dimension four. Consequently

    sH⁻¹ + tMᵢ⁻¹ + uMⱼ⁻¹ = (sI + L)H⁻¹

has rank four. A nonsingular projective conic has infinitely many points and each of the six exceptional lines meets it in at most two. Choosing a point off all six and with s≠0 contradicts the rank-six bound. Therefore a=1.

### Exterior powers on the line a=1

Use the exact 16-term expression Dᵢ ⊗ uᵢ ⊗ vᵢ for the remainder at a=1. Choose a projection of the D space into dimension e=2p+1, with p=1 or 2, killing a set F of retained directions. The checker determines F from the exact zeros of the projection. With n=16−|F| the projected reference uses n terms. A shorter expression retaining F could use at most n−1.

For each projected D vector q use the linear map γ ↦ q ∧ γ from exterior degree p to degree p+1. For q≠0 this map has rank r=2 or 6 respectively, seen by taking q as the first basis vector. Tensoring the map with u vᵀ and summing gives a matrix of rank at most r per product. The two exterior spaces are dual under the top exterior pairing. Under that identification the map is symmetric or skew-symmetric up to sign. Its column space and the column space of its transpose agree after the fixed identification. A basis of its image is given by q wedged with each degree-p coordinate wedge avoiding a nonzero pivot coordinate of q.

Build the left matrix from these basis columns tensored with uᵢ and the right matrix with vᵢ instead. Each has N=rn columns. The exterior matrix factors as left times an invertible block diagonal matrix times right transpose, because each term has exterior rank r. If the two column ranks are at least x and y, the rank of the exterior matrix is at least x+y−N by the dimension of the kernel of the left matrix. A bound strictly above N−r rules out n−1 products.

Exterior.cs uses exact Laurent polynomials and accepts only nonzero monomial pivots, valid for every b≠0. The modular pivot selection for choosing a projection is just a heuristic. The checker verifies all annihilations over the integers, uses the full set of killed directions as F, then enumerates all 11,440 nine-element sets and checks each contains a certified F. There are 649 three-dimensional witnesses and 28 five-dimensional witnesses in this cover. Each five-dimensional witness has N=78 and x=y=76, so 74 exceeds the 72 allowed by twelve terms. For regression checks the program also builds the exterior matrix directly at b=2 modulo 1009 and repeats after deleting one term. The Laurent bounds establish the characteristic-zero result.

## Necessary conditions with eight retained D directions

    dotnet run --file ExteriorBound.cs -c Release -- PencilFamily.json

Choose eight distinct D directions and seven arbitrary terms. When a=1 the exterior test with more projections leaves just four retained masks among 12,870. In zero-based bit notation they are 26058, 30750, 34785 and 39477. The four masks remain unresolved.

Assume a≠1. Write nᵢ for the number of retained directions in group i and eᵢ=nᵢ−1. A contraction can use at most 7+nᵢ=8+eᵢ terms, so each eᵢ≥0. For any nonempty selection S of at most three contractions, let δᵢ count the seven arbitrary terms whose scalar coefficient vanishes at contraction i. Let U,V now contain just the common arbitrary columns with nonzero coefficients throughout S. There are m≥7−Σδᵢ such columns, counting slots with possible repetitions.

In one contraction write M=P D Qᵀ using all slots with nonzero weights and the designated retained terms of that group. Thus D is invertible diagonal and has size 8+eᵢ−δᵢ. Every M is invertible, so QᵀM⁻¹P D is idempotent of rank eight. It differs from identity by a matrix of rank eᵢ−δᵢ. Restricting to the m common slots gives

    Vᵀ Mᵢ⁻¹ U = Dᵢ⁻¹ + Eᵢ,    rank Eᵢ ≤ eᵢ−δᵢ,

where Dᵢ contains the m shared weights. Any combination whose diagonal part is nonsingular therefore has rank at least m−Σ(eᵢ−δᵢ) ≥ 7−Σeᵢ. This holds even when U or V is dependent.

For each triple S the conic argument supplies a rank-four combination with nonsingular diagonal part. Thus Σeᵢ over each triple is at least three. The four eᵢ sum to four, so each equals one. The retained set must contain exactly two directions per group, leaving 6⁴=1,296 possibilities. The four masks at a=1 also have this pattern.

For a rational formula with a≠1 there are two further necessary conditions. Take a triple h,i,j as in Involutions.cs. Set s=0 and solve t²+ctu+u²=0 over the algebraic closure, with u=1. Here L²=0, so L has rank at most four. Now S consists of just i,j. The inverse combination has rank at most four but the diagonal bound gives at least five unless some diagonal entry vanishes. Its vanishing forces t to be a ratio of rational weights up to sign. Thus c²−4 must be a rational square. Using both choices of c shows that **a and b(b−a+1) must both be nonzero rational squares**. This applies only to eight retained directions and the stated 32-product form.

A convenient test set for a≠1 is a=x² and b=(1−x²)/(y²−1), where x,y are nonzero rationals with x²,y²≠1. Then (b−a+1)/b=y². The conditions are necessary, and passing them does not imply a decomposition.
