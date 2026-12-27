# How the search rules out 4×4 matrix multiplication algorithms

The [core proofs and verifiers](proofs/) run from a fresh checkout. For standalone mathematical statements with LaTeX proofs and `.NET 11` C# verification commands, see [original theorems and discoveries](docs/theorems/README.md), and see [known bounds and foundations](docs/known-bounds-and-foundations.md) for external papers and preprints. References to ZIP archives and campaign directories below document historical runs and require local copies.

The campaign counts below refer to the completed five-day checkpoint of 18 December 2026. The [discovery audit](tools/Discovery/README.md) covers additional search families. The [production guide](docs/rank-search.md#live-portfolio) defines the live counters.

### Binary lifting and pair-span exclusions

The [47 global exchanges](fixtures/binary47.json) and their rank-47 binary reference each pass all 4,096 tensor equations over F₂. For each identity, the modulo-four witness specifies rows whose derivative sum vanishes modulo two but whose residual sum is two modulo four. This excludes every lift with that fixed binary reduction. Rational coefficients with even denominators or different binary reductions remain open. Run `dotnet run --file tools/Discovery/BinaryCertificates.cs -- --verify` to replay the witnesses.

The pair-span tests ask whether the target slices lie in the span of the supplied pairs. Nonzero defect rules out completion of that leg over the tested field. Changing the pairs can change the answer. The common defect-one example over F₅ and F₁₀₁ comes from a deletion of the rational rank-48 reference. The reconstruction identifies the missing term. Flip counts, repeated starts and failed local optimization steps carry no general exclusion count.

We are looking for an exact formula for multiplying two general 4×4 matrices using fewer than 48 scalar multiplications, with rational coefficients. We test 47 products and lower ranks. The search has a verified 48-product reference. No exact improvement has passed independent verification in this campaign.

## The counts and their units

| Result | What we counted | How to interpret it |
|---|---|---|
| At least **7.17708 × 10¹⁶⁷⁹** | Normalized 47-product formulas with coefficients in {0, ±1, ±½, ±¼, ±⅛} | Whole families excluded by necessary matrix-rank conditions and finite graph searches |
| At least **4.63467 × 10⁵³⁶** | Normalized 47-product formulas using only {0, ±1} | Already included in the first row |
| At least **2.33953 × 10¹⁷⁰²** | Normalized 48-product formulas in one restricted family | A separate product count. Other 48-product families work |
| At least **9.82832 × 10¹⁰¹⁷** | Normalized 47-product formulas retaining 24 particular reference products | A separate lower bound with possible overlap |
| **1,869,463,313,942** | Sets of reference positions that cannot be replaced by fewer rational products | Each set permits arbitrarily many proposed replacements |
| **279,468,065,595,264** | Selections of six changes from a library of 768 exact expansions | The associated spaces of possible formulas can overlap |
| **999,694 of 1,000,000** | Ordered changes of basis for one triangular splitting with 26 fixed products | The remaining 306 tuples are unresolved. Several tuples may give equivalent tensors |
| **22,275,502,063** | Search starts in the final saved state on 18 December | Includes related restarts and controls. Several starts can reach the same result |

**Use the first row as the lower bound for the counted 47-product family.** The rows cannot be summed. There is no known count here of all inequivalent algorithms, no percentage of the unrestricted space covered and no probability of eventual success.

A formula is an unordered sum of weighted products. Permuting terms and moving nonzero scales between the three factors of one product while keeping their product unchanged have no effect on this count. More general changes of basis can still relate two counted formulas.

## What an exact algorithm has to do

Write the multiplication problem as the trilinear form `T(X,Y,Z) = tr(XYZ)`. The third matrix tests every output coefficient. Each product multiplies a linear combination of entries of X by a linear combination of entries of Y. The third factor distributes that scalar to outputs, with the transpose convention from the trace.

Flatten each 4×4 coefficient matrix into a vector of length 16. Call the vectors of product t the three **legs** Aₜ, Bₜ and Cₜ. An r-product formula must satisfy

    T[i,j,k] = Σₜ Aₜ[i] Bₜ[j] Cₜ[k]     for all i,j,k from 0 through 15.

Exactly 64 of the 4,096 target entries are one. The other 4,032 must be zero. A single wrong entry gives a concrete counterexample to that formula. With rational coefficients we can clear denominators and compare integers exactly. A near-zero floating-point error, a formal limiting family and an equality modulo a prime each require further work.

### Four kinds of decision

| Decision | Consequence |
|---|---|
| A coefficient fails exact comparison | Reject that complete formula |
| A necessary condition fails for a partial construction | Reject every completion covered by the assumptions of that condition |
| A finite branch has been exhaustively checked | Close that branch in its specified field and coordinates |
| A start repeats, performs poorly or reaches a time limit | Skip, defer or resample it. The mathematical question stays open |

The worker uses some tests during search. Separate calculations on saved snapshots establish the larger exclusions. A proof about a sample does not automatically become a global filter.

## 1. Tests on individual formulas and partial sums

### Exact arithmetic and modular reduction

An exact rational identity remains an identity after reduction modulo a prime that divides none of the relevant denominators. A mismatch modulo that prime rejects the proposed rational formula. For example, the powers of two in the counted alphabet are invertible modulo three and five.

A field solution can fail to lift to rational coefficients. The search tries prime-power corrections, rational reconstruction and integer lattice reduction, then evaluates all coefficients again. Failure to correct a specified branch can rule out that branch. An unsuccessful bounded reconstruction leaves other lifts open. If the prime divides a denominator, the search needs a valid rescaling or a different prime before drawing conclusions.

### Missing dimensions and low support

A contraction fixes one input direction Z and leaves a 16×16 matrix on the other two legs. For multiplication its rank is exactly `4 rank(Z)`, where Z is viewed as a 4×4 matrix. Each product contributes a matrix of rank at most one. Therefore every exact formula satisfies

    number of t with ⟨Aₜ,Z⟩ ≠ 0  ≥  4 rank(Z).

The other legs obey the same inequality. A nonzero direction activating only three products proves that the entire corresponding factor list must change, even if the other two lists are completely free. An invertible direction needs at least 16 active products. The code tests matrix units, rank-one directions and broader sets of directions. A single violation suffices. Passing a sampled list only passes those checks.

The target also has rank 16 when any single leg is separated from the other two. A deficient factor span cannot work. For a proposed *minimal* decomposition, dependence among the paired products permits elimination of a redundant term by absorbing its coefficient into the others. Such dependence can suggest a shorter formula, so it is important to distinguish redundancy from a wrong identity.

### Solve an entire leg by linear algebra

Fix B and C. Form a matrix with the flattened outer products Bₜ Cₜᵀ as columns. All 16 target slices must lie in this column space. Gaussian elimination tests them together. If one slice lies outside, no choice of A can work with those B and C. If all are inside, solve for A and verify the complete tensor. The method applies in any cyclic orientation.

### Residual rank and the cost of releasing products

After freezing some products, subtract them from T to obtain the residual E. If k slots remain, each of the three ordinary matrix unfoldings of E must have rank at most k. A rank of 13 immediately rules out a 12-product completion.

A stronger test projects one leg to d coordinates and builds a matrix using alternating products of degree s, called a **Koszul flattening**. Each scalar product adds rank at most `C(d−1,s)`. Consequently a measured rank above `k C(d−1,s)` excludes the whole completion. For three coordinates and degree one the limit is 2k. For five coordinates and degree two it is 6k. A nonzero minor modulo a good prime also certifies a nonzero rational minor. Randomly chosen projections can supply proofs when they succeed. A weak projection leaves the branch open.

For r existing products and a residual rank lower bound b, releasing m products can lower the required residual rank by at most m while opening m more slots. A rank-47 completion needs

    m ≥ max(0, ceil((b + r − 47) / 2)).

For example, a 47-product candidate with a residual of rank at least five needs at least three products released. The search checks specific released subsets and raises the minimum only after exhausting a whole subset size.

### Exact completion using a full-rank contraction

For a fixed partial sum of 31 or 32 products, the remaining budget n is 16 or 15. Choose a contraction H of E. Rank above n is impossible. Rank below n leaves this test undecided. At rank n, all slices must fit the row and column spaces of H. Restrict to an invertible n×n minor H₀ and multiply the restricted slices by H₀⁻¹.

The resulting matrices must be diagonal in one common basis over the chosen field. The solver splits joint eigenspaces recursively and allows repeated eigenvalues. Noncommutation rejects a branch. Commutation alone can admit a nonzero Jordan block, so the solver checks the full common eigenbasis. Over a prime field, a diagonalizable matrix with eigenvalues in that field also satisfies Mᵖ = M. Successful reconstruction goes through all 4,096 equations.

## 2. Restrictions that apply across whole families

### A limit on tight inputs

Any rank-one input activates at least four products. Call the input tight when it activates exactly four. Two inputs differing only by a nonzero scalar count as one. **A formula of length at most 47 has at most nine tight rank-one inputs per leg**, over any field. At 44 products the bound is eight and at 41 products it is seven.

Suppose ten inputs were tight on one leg. They would occupy 40 disjoint slots and leave only seven slots to describe a six-dimensional matrix space. In the reduced equations, taking determinants gives a monic quartic evaluated at seven affinely independent linear forms. Either the quartic, after subtracting one constant in the function field, has seven roots, or the degree-four determinant of a variable matrix has at least six distinct linear factors. Both are impossible. The full argument is in `results/upgrade-108/Nine.md`.

### The 36 products of the squared 2×2 formula

The standard 2×2 formula uses seven products. In its tensor square, 36 of the 49 products avoid the product of traces in both copies. Retaining those 36 leaves a seven-dimensional problem in each factor. Restrict the first input to trace zero and change sign on one scalar coordinate of the second input. The resulting six-dimensional space of alternating matrices needs exactly twelve products. A dimension argument groups the symmetric parts of possible rank-one summands and rules out all ways eleven products could span the alternating space. The unrestricted remainder needs twelve or thirteen.

**A rational formula of length at most 47 must change at least five of these 36 weighted products**, even with complete freedom over the other 13. For a subset of n released terms, label each term by the tight input it activates on each leg. A projection on the first leg removes as many terms as there are distinct labels. A graph on the other two labels tests if more projections can remove the balance while leaving the seven-dimensional remainder intact. This excludes 58,337,462 choices through nine releases, including every choice through four. The count measures overlapping sets of restrictions. The 49-product construction here differs from the 48-product reference used elsewhere in this document.

### Exact checks on deformed input sets

A related test specifies nine tight inputs on each of two legs. It allows the coefficients of every product to vary. In the squared formula each input on one side shares one slot with each of four inputs on the other side. Independence on these four slots determines the corresponding 36 weighted products. Changing the prescribed inputs changes those products.

The finite family in `results/upgrade-109/Bends.md` allows 64 choices on each side. It holds the shared directions fixed and permits a change of one outer vector per side from a specified integer set. **All 4,096 pairs exclude a rational formula of length 47 or less.** Ordinary rank and exterior powers rule out 3,629 pairs. An equality test on paired coefficient matrices rejects 336. The alternating argument covers the original grid. Six altered seven-dimensional remainders and 124 larger ones require further arithmetic checks.

For those checks, each product contributes a matrix of rank 20 in a third exterior power. With eleven products, the combined column and row dimensions can sum to at most 220 plus the rank of the target matrix. Trying a proposed product direction can exceed that allowance. Projecting away a factor of one product also leaves at most ten products, whatever that product weighs.

We use these tests over the fields of three or five elements. To cover *all* rational weights, normalize the factors separately at the chosen prime. A weight with negative valuation has that prime in its denominator after cancellation. Eliminating its invertible 20-dimensional block gives a second rank test after reduction. When several products reduce to the same directions, divided differences supply linear constraints on how they can separate. The final span test includes every possible surviving contribution, including derivatives when needed. Known eleven-term controls with cancelling denominators 3, 27 and 729 survive. Both the CPU and CUDA implementations give the same final direction lists in the twelve cases using five.

### Matrix ranks within a product list

For length at most 47, [at least seven coefficient matrices on each leg](docs/theorems/tight-input-and-strassen-square-exclusions.md#1-universal-upper-bounds-on-tight-rank-one-inputs-and-per-leg-factor-ranks) must have matrix rank above one. Reshape the 4,096 coefficients into a 64 by 64 identity matrix. Each product contributes at most the matrix rank of its coefficient on the selected leg. Six exceptional matrices would give a factorization of width at most 65. The complementary projection would have rank at most one, contradicting a block of rank at least two. The proof in Frame.md in the accompanying package works over any field.

### Shared active products across all three legs

Suppose all three legs have nine tight inputs each. Each set of nine uses 36 products. **The restricted proof rules out all three sets occurring together in a rational formula of length at most 47.** At least one leg must have eight or fewer tight inputs. This test allows the nine inputs themselves to vary without prescribing a grid or coefficient alphabet.

The union of any two sets has at most 40 products because all its third-leg matrices have rank one. Each pair therefore shares at least 32 products, and at least 28 must be common to all three.

If all 36 products coincide across the legs, their labels define three bipartite graphs. Each graph has nine vertices on each side, four neighbors per vertex and nine induced matchings of four edges. A rank-four condition on each pairing reduces the graph enumeration to 20 labeled cases. Normalizing a forest of nonzero entries and solving the remaining dot product equations fixes all the lines up to the allowed changes of basis. One case gives the squared formula's remainder. The other 19 fail the exterior and denominator tests. For 31 through 35 common products, the same incidence calculation needs only partial matchings. If H products are common, the least pairwise overlap E lies between H and floor((36+H)/2). At least H−27 of the nine matchings in each graph must have size four. Enumerating the possible supports and applying the rank-four test to those full matchings leaves zero surviving configurations for every such H and E. At H = 30 some arrangements pass the necessary checks. The accompanying proof package includes Overlap.md and Sharp.cs for this calculation.

For 28 through 30 common products we contract the identity on the seven-dimensional subspace annihilating one leg's tight inputs. Only eleven slots remain. Some are constrained by tight inputs on the other legs, leaving too few independent maps to represent the identity. The case with 30 common products and 33 shared products per pair requires a finite check. Of 664 partial assignments, 34 complete assignments pass. For each one, three extra constraints leave a six-dimensional subspace on which eight maps with seven independent coefficients would have to realize the identity. A determinant argument excludes this. See NineTogether.md and VerifyNine.cs. This combines a hand proof and executable checks.

The proof package (`Matrix-4x4-grid-proof.zip`) contains the derivations, finite tests and a CPU-only verification command. The 4,096 input specifications and the released-product subsets are independent ways to describe search families. They cannot be added to the normalized coefficient counts.

### Three 64-dimensional rank bounds

Split the six indices of the trace tensor into two groups of three. In the right order, the tensor becomes a 64×64 identity matrix. Each product contributes rank equal to the rank of one of its 4×4 coefficient matrices. Rotate the split to obtain

    Σ rank(Aₜ) ≥ 64,    Σ rank(Bₜ) ≥ 64,    Σ rank(Cₜ) ≥ 64.

Any smaller sum is impossible. If all sums are exactly 64, call the formula **saturated**. The product images on each split form a direct sum. The summands must act as projectors onto their own images and annihilate the others. With D₀ = A, D₁ = B, D₂ = C and subscripts taken modulo three, this implies

    Dᵢ(t) Dᵢ₊₁(s) Dᵢ₊₂(t) Dᵢ(s) = [t=s] Dᵢ(t).

In particular, each product has the same matrix rank on its three legs. The loop equations on a given split require equality on that split. Equality in all three sums gives the equal-rank conclusion. [Two equalities alone are insufficient](docs/theorems/partial-saturation.md).

### Six span tests on full formulas

For the split governed by the middle matrix B, the four vectors formed by combining A with each row of B span the relevant side of a product's contribution. Collecting these across all products must span dimension 64. Combining each column of B with C gives the same requirement on the other side. Rotating A, B and C gives six necessary span tests. These can fail even when the three sums of ranks are large enough. One search branch computes rank changes for each coefficient edit and keeps twelve candidates that pass all six tests. A passing candidate still has to satisfy all 4,096 tensor equations.

### Compatibility graphs

Fix one or more distinguished products, normalize their coordinates and enumerate the possible other products. Each vertex represents a candidate product. An edge requires compatibility in both orders and all cyclic orientations. A valid formula needs a set of mutually adjacent vertices of the required size. Graph coloring bounds that size because a clique can contain at most one vertex of each color. Remaining cases go to exhaustive branching.

* **An invertible factor.** In the saturated case over F₃, normalize the invertible term to (I,I,I). Other terms have rank at most two. A formula with at most 48 products would need at least 13 rank-two terms. Two enumerations across 17 cases exclude such a set. The family needs at least 49 products.
* **Rank-three factors.** Their kernel and image constraints allow at most four in the saturated case over any field. Additional finite calculations exclude all saturated 47-product profiles over F₃ having at least two rank-three products. In the two-product case, 356,608 normalized pairs reduce to 162 representatives. Their graphs have 19,211,319,096 edges in total. None admits the 13 mutually compatible rank-two terms required. Independent checks cover the vertex construction and counts. The full edge and clique computation has not been independently repeated for every graph.

For 47 nonzero products without an invertible term, q rank-three products require `17 − 2q` rank-two and `30 + q` rank-one products. The profiles q = 0 and q = 1 remain open under this argument. So do formulas with a rank sum above 64 on any leg. Good reduction carries these saturated exclusions to rational coefficients with denominators coprime to three because a rank drop would violate a 64-dimensional bound.

### Converting an exclusion into a count

The counting programs group 4×4 matrices over F₃ by matrix rank and number s of nonzero entries. In the bounded alphabet each nonzero residue permits four signed lifts. Requiring maximum absolute entry one leaves `4ˢ − 3ˢ` choices. A sign convention removes duplicate factor lines, with an overall product sign kept separately.

For each rank r, let e(r,m) count selections of m product lines distinct after reduction of that rank with allowed weights. The two-rank-three profile contributes `e(3,2) e(2,13) e(1,32)`. The programs add only disjoint profiles, including the invertible case. A row-space calculation and direct matrix enumeration agree on all 1,680 digits of the dyadic count and 537 digits of the ternary count. This verifies the arithmetic of the count separately from the exclusion proofs.

## 3. How much of the 48-product reference can survive?

### Exhaustive replacement and block tests

Fix the reference products in their original coordinates, including their scalar weights. A saving obtained by releasing k products would have to express their sum with at most k−1 products. The calculation groups subsets by dimensions of their factor spans, rejects impossible dimensions, then uses ordinary and exterior rank tests, additional projections and exact checks on the remaining exceptional cases. An independent traversal checks the 15-position boundary.

**Every rational saving must change at least 16 of the 48 weighted products.** A formula can preserve at most 32. This constraint allows reordering and internal rescaling.

The reference also splits into four specified blocks of twelve products. Each pair of blocks has rank exactly 24 in characteristic zero, and its length-24 decomposition is unique up to ordering and internal rescaling. Preserving the other two blocks therefore leaves no saving. A saving must touch **at least three blocks**.

The two tests cover the following disjoint sets of released positions.

    Σ(k=1…15) C(48,k) + 6 Σ(k=16…24) C(24,k) = 1,869,463,313,942.

For k above 15, a subset inside a pair of blocks meets both blocks and thus identifies its unique pair. The count concerns choices of slots. For each choice the argument covers arbitrary rational replacements.

### Limits on retained directions

Over the rationals and complex numbers, a formula of length at most 47 can keep at most **44 of the 48 reference directions on any single leg**. A direction is one coefficient matrix up to a nonzero scalar. This allows the other two factors in every retained slot to change arbitrarily. Over F₃ the established upper bound is 45 on each leg.

To see why, suppose 46 directions on B remain. The reference has 32 rank-one and 16 rank-two matrices on B. The free product must have matrix rank on **each** leg at least the sum of the two omitted ranks. Indeed, on the 64-dimensional B cut the free product acts as identity on the kernel of the sum of the other terms. Its square still acts as identity there and has rank bounded by each of its three matrix ranks.

Eight rank-one contractions activate exactly four terms each and partition the 32 rank-one terms. Omitting a rank-one direction would require the free product to participate in a minimal rank-four contraction. That forces rank one on its other factors, contradicting the preceding inequality.

Omitting two rank-two directions instead forces a new invertible factor. The eight contractions restrict this factor to an eight-dimensional space and eliminate all 32 rank-one terms from a projected tensor equation. The remaining 14 retained directions impose linear constraints on the inverse of the new factor. Expressing the remaining cubic monomials as independent variables gives a weaker linear system. It forces the inverse to be zero, a contradiction. Two separate characteristic-zero computations agree on all 360 cases, covering 120 omitted pairs on each leg. The full proof and reproduction commands are in `results/upgrade-106/Retained.md`.

### Choices when exactly 45 directions remain

Over characteristic zero, retaining 45 forces all 32 rank-one directions to stay on that leg. Each missing rank-one direction would force a new product to supply a specific rank-four contraction. The two replacement products cannot cover two such omissions while meeting the 64-dimensional cut equality. For one omission, use the pinned product to constrain the inverse matrix of the other product. Restrict the contraction equations on four subspaces, replace cubic monomials by shared linear variables and eliminate them exactly. Split the remaining systems by whether the rank-one correction to the inverse vanishes.

Two exact computations cover 2,880 systems. This leaves 560 choices of omitted triples per leg for a further test, each made entirely of rank-two directions. No exact algorithm is known from these survivors. See `results/upgrade-106/TwoFree.md` and `results/upgrade-106/two-audit.txt`.

Both free products must vanish at each of the eight rank-one witnesses. Otherwise their factors would force a contradiction in the six-dimensional fixed space of the two free products on the cut. Inside the common annihilator of the witnesses, a rank-one test matrix reduces the remaining equation to a sum of rank-one matrices equal to a multiple of the 4×4 identity. Three terms cannot suffice. With exactly four terms, each contributes one diagonal entry in a dual basis, fixing ratios across tests.

Two independent implementations agree on all 1,680 choices. The rank test rules out another 80 choices and the ratio test another 32 on each of the second and third legs. See `results/upgrade-106/Spots.md`.

For each of the second and third legs, the remaining 448 choices split into 256 opposite-parity, 64 paired and 128 separated cases. Projecting the identities onto two four-dimensional spaces forces a configuration indexed by signs. In the resulting basis, the equations force a common line that contradicts the 64-dimensional cut. This characteristic-zero proof excludes all such choices on the second and third legs. See `results/upgrade-107/All.md` and `results/upgrade-107/SecondProof.md`. The checkable reference data and all proof dependencies are in the 44-direction review archive. This is a research argument with internal review.

### First-leg frames and determinants

For the first leg all four possible free rank pairs fail. The 45 retained terms contribute 58 columns to the 64-dimensional cut. This leaves at most two extra dimensions even if both free matrices are invertible. The eight rank-one contractions each give four-term dual bases. For every label that occurs in four bases the extra dimensions can interfere with at most two of the four occurrences. In the other occurrences we compare two normalized directions. If their difference lies outside the span of the rank-two directions annihilating the corresponding witness, the two occurrences must use the same projective line on a neighboring leg. The forced equalities connect all four occurrences in all 96 choices of side, label and two usable groups.

The resulting pairing matrix reduces to a skew-symmetric block with two free parameters a,b. A linear test supported on four of the sixteen rank-two directions has a residual minor of size eight that forces a=1. With a=1, each of 160 selected minors equals a nonzero constant times a power of b. The parameter b cannot vanish. For every omitted triple, at least one of these minors has size greater than the remaining number of active products. This rules out all 560 triples on the first leg. Combined with the preceding results, all 17,296 choices of 45 retained directions fail on each of the three legs. These choices overlap. They do not count distinct algorithms.

The [full argument and checks](proofs/Family48/Family.md) use two independent determinant calculations. All.cs uses exact integer evaluations and polynomial degree bounds. Symbolic.cs expands the selected determinants as polynomials. Directions.md gives the proof. The narrower projective proof for ranks four and two (`Matrix-45-directions-42.zip`) is independent of the determinant step.

### Exact reference family

The same archive includes a formula with 48 products for every nonzero rational b. Two implementations verify all 4,096 coefficients. A ratio of four pairings varies with b and survives the usual basis changes, term scalings and permutations. The family realizes infinitely many inequivalent 48-product decompositions. Conjugacy.cs checks that a change of bases carries the campaign’s existing RankLaurent.cs formula to this family term by term. Count both descriptions as a single family. All members share one list of directions, so a saving must change at least four directions on that list. The formula does not establish rank 47. The checks and the proof apply to exact coefficients. Use Family.md to run the integer example.

If the 32 products have the specific two-parameter form in Directions.md, at most **eight** of the sixteen remaining reference directions on that leg can stay. If the first parameter differs from one, retaining nine directions would force three invertible matrices to share six terms. The inverses would have a common six-by-six diagonal restriction, yet a conic of linear combinations has rank four. This gives a contradiction. When the first parameter equals one, 677 projections and exterior-power rank bounds exclude all 11,440 nine-element sets for every allowed second parameter. Involutions.cs and Exterior.cs verify the two parts. The restriction depends on the full 32 products. The unrestricted 44-direction bound above requires only directions on one leg.

### Three remainder tensors over the field with three elements

For the two-parameter family, all three parameter pairs that keep the denominators invertible modulo three require at least 16 more products in that field. The two pairs with first parameter one have rank exactly 16. This eliminates every 15-product completion that reduces cleanly to one of these cases, even if it retains none of the sixteen tail directions. Rational factors with poles at three and singular parameter reductions require separate tests.

A line through two candidate product directions determines a six-dimensional space of inputs that kill both terms. Every five-dimensional restriction inside it has at most 13 products. Each contributes at most six to the rank of an 80×80 matrix built from exterior multiplication. One rank above 78 rules out the line. Connect points on lines that survive. A repeated point would require all lines through it to survive. The maximum degree rules this out. In one case, every compatible set spans at most six dimensions. In each of the other two, no compatible set of 15 points spans eight dimensions. A solution needs 15 distinct points spanning all eight dimensions. The proof and standalone CPU verifier (`Matrix-ternary-remainder-proof.zip`) include a witness for each rejected line.


### Exact checks for the active fixed tensor

RankCore.json stores an 8×8×8 remainder with a 16-product control. It has rank **16 over F₃ and F₅**. The certificate over five (`Matrix-rank-core-mod-five.zip`) uses 317,886,556 projective lines. The verifier checks a separate rejection witness on 317,874,100 of them. The 12,456 surviving lines give a graph on 10,895 active points with 186,840 edges, maximum degree 1,350 and largest spanning clique of size 14. The modulo-three checker above also evaluates RankCore.json directly. Its graph contains 2,229 lines and again has maximum spanning size 14.

A rational 15-product completion for this fixed tensor would need a rank-one tensor entry with reduced denominator divisible by three, and one divisible by five, possibly in another product. A 14-product rational completion is impossible. Any reduced line through a primitive factor lifts to a rational plane containing that factor. Killing one product leaves at most 13. The exterior minors would then vanish for all lines through the point even after reduction, contradicting the degree bound.

For the parameter pair (−1,−1) in the skew family, the modulo-three checker also tests how the three sets of factor directions can coexist. A rational 15-product solution needs a product entry whose denominator is divisible by **nine**. Contracting any two legs with functionals annihilating their primitive reductions would otherwise give zero modulo three. The 2,680 possible annihilator spaces per leg have 116 compatible pairs for each pair of legs and no compatible triple. This argument allows reductions to lose dimension.

### Constraints on the two-parameter family

The modulo-five computation at (−1,−1) (`Matrix-minus-mod-five.zip`) leaves 19,024 lines out of 317,886,556 on the tested axis. Only eight maximal cliques span all eight dimensions and each has size eight. This excludes a 15-product formula modulo five.

The three-axis denominator proof (`Matrix-denominator-225.zip`) strengthens the requirement at five. For a = b = −1, the common denominator of the individual product entries must be divisible by **225**. If each term has at most one factor of five in its denominator, leading residues have to cancel. On each axis the graph admits only eight spanning maximal cliques, each a basis. For every choice of how many axes use spanning cliques, the verifier tests the resulting rank, sparsity or matching constraints. No choice passes. The argument allows reductions of primitive directions to coincide or lose dimension. Individual terms can account for different prime factors of the common denominator. This is a restriction on the specified remainder.

A symbolic test of shared Strassen channels (`Matrix-shared-channel-proof.zip`) applies over the complex numbers for every nonsingular parameter value in the construction. Splitting the eight-dimensional space into two four-dimensional spaces gives two diagonal blocks with transposed 2×2 actions, plus four off-diagonal coupling matrices. Use the same seven Strassen channels on the two diagonal blocks. Each off-diagonal block needs at least two additional rank-one directions beyond its seven crossed matrices. For any nonzero symmetry multiplier on that block, at least one of the four basis slices has a skew part of rank four after multiplication. One extra rank-one direction can supply at most rank two. The required symmetrizing matrix would satisfy a system of 304 linear equations with 64 unknowns, whose only solution is zero. A second system with 128 unknowns gives the same result without matrix inversion. Seven pairs with one extra odd product therefore fail.

The grading proof (`Matrix-grading-proof.zip`) covers any completion whose product directions, taken as a set, are unchanged by the specified involution. Averaging the formula with its reflected copy would give a symmetric decomposition of at most the same length. Each of the four blocks needs at least seven products, which forces seven reflected pairs and at most one extra product. The proof covers that extra product on a diagonal block as well as on an off-diagonal block. Therefore any 15-product solution in this family must break the specified symmetry. Each half of each factor still needs contributions from at least 11 terms in an asymmetric solution.

The simultaneous span test (`Matrix-six-span-proof.zip`) applies at a = b = −1 regardless of how large the denominators are. Move all powers of three into product weights so that each factor vector has an entry prime to three and all entries are integral at three. Reduce the vectors modulo three. No axis can span more than six dimensions, and at least one axis spans at most five. The checker tests which fourth directions are possible after removing three products, then checks which pairs of directions on separate axes can occupy disjoint product slots. The six-dimensional cases leave 32 possible spans on each axis. No triple of spans satisfies the three pairwise conditions. This test leaves open cases with further dimension loss.

The simultaneous pairing test (`Matrix-simultaneous-pairing.zip`) covers any rational plane through two product factors on one axis of the same remainder. Of the 3,174 lines modulo three that meet the initial rank conditions, 832 leave too few independent pairs of factors for the 13 remaining products. Another 640 fail a compatibility test. It asks whether the same two spaces of products can satisfy several restrictions simultaneously, even if individual terms have arbitrary denominators. This leaves 1,702 lines per axis. Several lines can apply to the same formula. The count does not enter the totals for eliminated formulas.

### Retaining two directions per product

Each proposed product may choose any one position in the exact 48-product reference. It can keep two directions from that position and use an arbitrary third factor, including any scalar coefficient. Each product can choose a different pair of legs. Positions may repeat. Every such formula needs at least 48 products, even with unrestricted rational coefficients.

To check this, omit one position. On each of the other 47 positions consider the three linear spaces obtained by varying one factor freely. An integer array defines a linear functional that is zero on all 141 spaces but has nonzero value on the multiplication tensor. The two-factor certificates (`Matrix-two-factor-proof.zip`) give such an array for every possible omission and verify the original tensor. A formula of length 47 has to omit at least one reference position. Consequently at least one product must be outside this family. A fixed omitted position covers all 3⁴⁷ choices of which leg to vary, with overlaps between choices.

### Allowing one product to retain a single factor

Suppose 46 products each retain two factor directions from a reference position, with the choices of position and legs independent between products. If these 46 products can be completed by one more product, **all three factors of the last product must use new directions** on their corresponding legs.

At least two reference positions remain unused by the 46 products. If the extra product keeps a direction from position t, choose any unused position i different from t. The single-factor certificates (`Matrix-single-exception.zip`) supply an integer functional that vanishes on every two-factor space except the one indexed by i and on all products containing the specified extra direction on that leg. Its value on the target is nonzero. The independent checker verifies 1,792 witnesses covering all 6,768 combinations of i, t and retained leg. These exclusions overlap with the two-factor family and apply over fields of characteristic zero.

### Allowing one unrestricted product

See the [two-factor theorem and replay instructions](docs/theorems/two-factor-retention.md).

**Any 47-product formula over the rationals must use at least two products outside the two-factor family.** The restriction applies to the supplied reference decomposition and any simultaneous invertible change of variables preserving the target. It leaves open formulas with more extensive changes.

Assign 46 products to reference positions whose two directions they keep. Two of the 48 labels must be unused. For each omitted pair, an alternating four-linear form Y that vanishes on every allowed two-factor space gives a necessary equation on the free product x ⊗ y ⊗ z. Namely, Y(x,T) = Y(x,x,y,z) = 0, where T is the target tensor. The left side is linear in x. Rotating the legs supplies constraints on y and z. A final integer functional kills the allowed spaces and the tensor product of the three remaining factor subspaces, with nonzero value on T.

The free-product proof and checker (`Matrix-free-product-proof.zip`) verify 845 alternating forms in 85 systems. Seventeen verified symmetries reduce all 1,128 omitted pairs to 51 representatives. The checker uses integer arithmetic throughout. This result includes the preceding two restrictions. The three exclusions overlap.

### Allowing two unrestricted products

Set aside three labels from the reference. For each of 45 products, choose any remaining label and keep two of its factor directions. Allow two more products to vary without restrictions. The two-free-product proof and checker (`Matrix-two-free-128.zip`) exclude 128 of the 17,296 possible triples of omitted labels, including labels 0, 1 and 2. The other triples remain open under this test. Each triple defines a family of formulas with arbitrary coefficients. The number 128 counts label sets in four disjoint symmetry orbits.

For omitted labels 0, 1 and 2, write x and y for the second-leg factors of the two unrestricted products. Alternating three-forms give 114 linear equations on the 120 coordinates of the exterior product x ∧ y. Both vectors must satisfy another 14 linear equations because their exterior product lies in the remaining six-dimensional space. This confines x and y to one plane. A final 16 equations force both vectors to vanish, contradicting the target. The checker verifies every pairing with integer arithmetic and uses nonzero modular minors to certify independence over the rationals.

### New paired directions and library combinations

Let U be the span of the reference's 48 paired matrices Bₜ Cₜᵀ. For a candidate, reduce each new paired matrix modulo U by subtracting everything already expressible in U. The dimension of the remaining span measures how many independent new directions it contributes.

For each pair of legs, a shorter formula over characteristic zero or F₃ must add at least **three independent directions** beyond the corresponding reference span. It must also use at least **nine products outside the BC span, seven outside AB and seven outside CA**. These counts can overlap. Changing many coefficients can leave every paired span unchanged.

The paired-direction proof and checkers (`Matrix-paired-directions.zip`) use three-by-three and four-by-four minors to restrict the reference terms that can occur in a low-rank matrix. If a formula introduces at most two independent directions, its new products satisfy relations involving two or three of them. The allowed supports for these relations cannot supply all the missing reference terms. The product counts follow by enumerating subsets on the remaining factor. See Cubic.md and Quartic.md in the package. The tests apply to the supplied reference and its images under symmetries of the target. They do not give the fraction of all possible formulas excluded.

A separate search allows six distinct changes from a library of 768 expansions. It groups their enlarged paired spaces, checks linear dependence between the groups and bounds the number of rank-one matrices required in each. Even with completely free first factors, all `C(768,6)` choices in this construction require 48 products. Other combinations of new factor spaces remain possible.

## 4. Tests on the 47-product modular candidates

The [product distance](docs/theorems/modular-product-distance.md) and [position distance](docs/theorems/modular-position-distance.md) pages identify the snapshots covered by each exclusion.

A **parent** is a saved approximate formula from which the worker proposes changes. The following results apply to named samples over F₃ or F₅ in their fixed coordinates. Several samples contain the same parents. A conclusion about these samples does not transfer automatically to the whole population or to arbitrary rational coefficients.

### Replacing every product inside a fixed space of paired factors

A 47-term trial gives 47 paired matrices aᵢbᵢᵀ. Include all 16 target slices along the third leg in their span W. We allow any 47 rank-one matrices in W, with completely free third factors. A solution needs the chosen matrices to span the target slices. This permits replacing every pair at once.

Choose a basis of W starting with the original independent pairs. Expand all 2×2 minors in its coordinates x. Each minor is linear in the monomials xᵢxⱼ. The squares of the first coordinates have zero coefficients since those basis matrices have rank one. Find the nullspace of the resulting matrix. To list rank-one directions with first nonzero coordinate h, normalize xₕ=1. The entries xₕxⱼ now give xⱼ directly. Project the nullspace onto those entries and enumerate that much smaller space, restoring xₕ=1 separately if its square was omitted. Handle the original coordinate axes explicitly. If only residual coordinates remain, direct enumeration also works. Check every reconstructed matrix for rank one. A search limit produces an undecided result.

Connect basis coordinates that occur together on a rank-one line. Every candidate term belongs to just one connected component. The dimensions of the projected target spans in disjoint components add to a lower bound on the required number of products.

When the sum is too small, select an independent subset of new lines and test which original axes could be omitted. For 47 independent original axes, extend a candidate cover to 47 independent lines if needed. If k new lines occur then k old axes are omitted. Project onto the omitted coordinates and all residual coordinates. The k new lines must still be independent there and span every projected target slice. The check enumerates the feasible omission sets and line subsets. It skips an inactive axis only after verifying the target has a nonzero row there.

On 36 saved trials across the fields of three and five elements, all 108 cyclic orientations failed. In 10 cases the rank-one lines did not span the target. Another 86 failed the component bound, and 12 required the omission check. Six planted 48-term repairs pass the rank-48 bound. The zero-product control fails. These are overlapping modular families. A successful repair of one of these trials in the same field needs at least one pair outside W for each orientation. See `results/upgrade-110/Cover.cs` and `Cover.log`.

### Fixed legs and changes involving several legs

A low-support contraction can disqualify a complete list of factors on one leg. The search also tests a more permissive family. For a product Aᵢ ⊗ Bᵢ ⊗ Cᵢ, all changes that keep two directions fixed lie in the sum

    V ⊗ Bᵢ ⊗ Cᵢ  +  Aᵢ ⊗ V ⊗ Cᵢ  +  Aᵢ ⊗ Bᵢ ⊗ V,   V = Fₚ¹⁶.

For the 24 parents at round 27,715,801, even summing these spaces over 46 slots and allowing one arbitrary product cannot reach T. Thus every matching to an exact formula must change at least two factor directions in each of at least two slots. The test allows arbitrary changes on a single leg of every other product.

### A four-entry certificate for a blocked repair

The 12 ternary parents at round 30,021,668 and the 12 at round 29,502,549 pass the following obstruction. Use indices starting at zero. In every product, at most one of A[0] − A[6], B[0], C[0] + C[4] is nonzero. Changing any one factor leaves their product zero. The same evaluation on the target tensor is one. This single calculation rules out all 3⁴⁷ assignments of a freely replaceable leg to each slot for every parent. These assignments overlap. They count choices of search subspace, with no implication that an iterative search cannot escape. The per-term check and corrupted controls are in `results/upgrade-108/Direct.cs`.

### At least 13 changed products

For each orientation enlarge the parent's paired span by the 16 target slices. Call this space U. Rank-one matrix enumeration and checks on differences of rank-one matrices exclude solutions with zero or only one new independent direction modulo U in the audited samples.

When k products are released, write S for the target minus the retained products. All slices of S lie in U. Put the new first factors into a matrix A and the new paired factors modulo U into P. Then `A Pᵀ = 0`. Since P needs rank at least two, A can have rank at most k−2. This limits every ordinary unfolding of S to k−2.

At k = 12, the ordinary limit is 10 and the three- and five-coordinate exterior limits are 24 and 72. Two distinct traversals found no surviving subset. A check of twelve slots includes smaller changes because some released products can be put back unchanged.

| Snapshot round | Parents | Minimum changed products | Open cases in either traversal |
|---:|---:|---:|---:|
| 27,355,690 | 24 | 13 | 0 |
| 27,715,801 | 24 | 13 | 0 |
| 28,373,683 | 24 | 13 | 0 |

For example, the first traversal at round 27,715,801 passed 1,944,556 sets to the final tests. Ordinary ranks rejected 301,128, the three-coordinate test rejected 1,639,041 and the five-coordinate test rejected 4,387. The independent traversal passed 1,670,153 sets to its final tests and closed all of them.

### At least four changed positions on one leg

A position means one of the 16 matrix entries on a leg, across **all 47 products**. Allow arbitrary replacements at three positions on each leg. The three legs can choose different positions. Each parent has `C(16,3)³ = 175,616,000` choices of position sets. These choices overlap because some released entries may stay unchanged.

1. Every previously deficient contraction must depend on at least one position allowed to change. Otherwise its violation persists.
2. When two indices are fixed, solve the resulting linear system for the third leg. Reject inconsistent systems and parameterize the remaining freedom.
3. When two indices vary, introduce variables for mixed quadratic terms. Inconsistency even with this added freedom proves impossibility.
4. For the survivors, enforce the shared polynomial relations through degree three, substitute forced values and branch over the field as needed. A branch limit leaves a case open.
5. A separate solver reorders and rescales the products, verifies support witnesses and conditions successive rows independently. Planted tests recovered all 24 positive controls and rejected all 24 corrupted controls.

| Snapshot round | Triples surviving the linear tests | Open after both checks |
|---:|---:|---:|
| 27,355,690 | 1,174,671 | 0 |
| 27,715,801 | 1,014,263 | 0 |
| 28,373,683 | 1,012,583 | 0 |
| 28,669,696 | 2,228,112 | 0 |
| 28,981,082 | 744,623 | 0 |

For the latest 24 parents, bilinear tests rejected 389,743 triples and polynomial tests rejected 354,880. The independent solver visited 646,698 nodes. Any exact solution over the parent's field must change at least four positions on at least one leg. We have not exhausted all four-position choices.

**Why both distance measures matter.** A move can change 30 products by altering just one matrix position on each input. It clears the product-count threshold but still falls inside the excluded coordinate family for a parent covered by both proofs.

### Changes along one shared direction

For each parent from round 28,981,082, select two adjacent factors in cyclic order. Choose any nonzero directions x and y up to scaling in four dimensions. Allow each slot to change A by uₜ xᵀ and B by y vₜᵀ, with independent four-vectors uₜ and vₜ. Allow every entry of C to change. Project A and B onto the tests perpendicular to x and y respectively. The projected equations have 144 rows and 16 output coordinates, and they are linear in C.

If xᵀy is nonzero, use y and x to test the two missing directions. Each mixed set of tests has zero target. Compute larger linear spaces containing all possible missing rows using the fixed part of C. Their entrywise products must generate all 16 output directions after applying C. Including all kernel directions as extra output rows gives an upper bound on that dimension. A dimension below 16 excludes the family.

If xᵀy is zero, the mixed targets can be nonzero. Restrict a retained rank-one input to its set S of active terms. Those columns of C must span the four target directions from varying the opposite input. Solve the projected equations as C = C₀ + ΓN, with rows of N spanning the kernel. The image of ker(N restricted to S) under the corresponding columns of C₀ is fixed. At most rank(N restricted to S) additional dimensions can appear. Reject the choice if more are required.

Two independent calculations exclude 740,880 nonorthogonal and 192,816 orthogonal choices across 12 ternary and 12 quinary parents, including every cyclic orientation. The total of **933,696** counts overlapping families. Each field has 12 × 3 orientations, with 40² direction pairs over F₃ or 156² over F₅. Larger simultaneous changes and other parents remain open. See `results/upgrade-106/Research.md`, `Space.cs`, `Reverse.cs`, `Ortho.cs`, `CutAdd.cs` and `RadFinal.cs`.

### Joint constraints on a two-dimensional extension

Split the shared index into two groups of two. Keep one sector, solve for the output factors and find spaces P and Q for the other sector that make both mixed products vanish. A completion needs a rank-32 matrix cut. To test all output corrections preserving P and Q together, find a subspace that every allowed matrix maps into a space of too small a dimension. This rules out 18,656 of 21,861 fixed projections on 12 ternary parents.

For each input direction, count the active fixed positions and bound how many adjustable positions can contribute. Tight directions require every adjustable position to be active and give inverse matrix identities. When only one extra product is available, two positions cannot vanish together. Testing one linear form consistently across inputs, and testing positions jointly, leaves 410 projections open. A separate CUDA scan checks the missing sector. It uses rank constraints to force additional active positions, then projects away all adjustable terms by dividing the positions between the two sides. CPU checks confirm each rank witness used. This leaves 107 projections open. These tests keep P and Q fixed. See `results/upgrade-106/JointSupport.md` for controls, scope and reproduction commands.

## 5. Restricted constructions and symmetry tests

### A triangular splitting with 26 fixed products

Use the seven products of the 2×2 formula on blocks. For each block triple, expand its inner 2×2 trace. Keep the two diagonal terms in the central triple. In the two other groups keep the four terms with ordered indices and their cyclic shifts. The inner bases can vary independently for the two groups. For each of six matrices we use the ten determinant-one choices with entries 0 or ±1 up to overall sign.

After fixing these 26 terms, the remainder can cost at most 21 products in a 47-product algorithm. We can exclude 995,436 tuples with a single exterior matrix test. For a stronger bound, mark at least two factors per remaining monomial. We can eliminate some products by projecting the first argument onto the marked space. The other two arguments still have two known blocks, whose exterior ranks add even when the unknown block changes. This and further direct projections exclude another 3,792 tuples. With identity bases the remainder alone needs at least 27 products.

For each of the remaining 772 cases, we can also test one unknown product at a time. After normalizing a rational factor to have an odd coordinate, consider a projection that kills its reduction modulo two. The projection lifts to a rational one killing the factor. If an exterior rank exceeds the cost of 20 products on this projection, every direction in its kernel is impossible. For 610 cases the surviving directions imply that the least common denominator of the entries of the rank-one summands must be even. This still permits rational solutions. For 80 of these cases, a larger matrix that includes the three factors of the required fractional product rules out every possible triple. Another 113 cases leave a single possible triple after reduction. When the larger matrix reaches its rank limit, the other 20 products must have independent paired factors. Linear equations derived from the kernels of the larger matrices leave fewer than 20 dimensions. For 273 further tuples the kernels also restrict the other products when the augmented rank is one below the limit. In that case each column of the tested image is either zero or a common vector after reduction. Enumerating these patterns constrains the three pairs of factors. Their allowed spaces must support the same 20 independent triples. The checker intersects the resulting spaces and tests their dimensions for every surviving choice of marked product. The triangular splitting proof (`Matrix-triangular-466.zip`) verifies 999,694 exclusions out of one million and lists the 306 unresolved cases.

### Compressed residuals

One route fixes 32 products and compresses the remainder to an 8×8×8 tensor. A decomposition with 15 products would give 47 after expansion. The worker verifies both the 512 compressed entries and the 4,096 full entries. Different fixed sums define different problems.

| Test | How it removes a branch |
|---|---|
| Retained products | Subtract the proposed retained terms and lower-bound the remainder. Over F₅, a 15-product solution of the embedded core cannot keep even one of the sixteen control products with its original weight. |
| Projected directions | Quotient out a proposed factor direction and bound the remaining exterior ranks. Additional bordered matrix tests constrain the missing rank-one product. The specified F₃ catalogue leaves 798, 600 and 600 directions on the three axes, each from 3,280. |
| Two-dimensional restrictions | Project to two slices and enumerate coefficient types, multiplicities and common annihilators. Of 31,891 profiles for one fixed F₃ complement, 16,782 fail necessary rank or independent-selection conditions. Surviving profiles still need a full completion. |
| Eight visible and seven hidden terms | Contract against directions killing the hidden terms. Test the ranks of commutator images, the availability of rank-two alternating matrices, matching of planes across orientations and the dimensions required for a low-rank extension. |
| Projected rank-one spaces | A paired matrix must have all 2×2 minors zero. Substitute a basis of the candidate space, solve the resulting quadratic conditions and test whether the surviving lines span enough target slices. Certified limits also reject excess overlap with particular archived sets of paired directions. |
| Fixed matrix pencils | For a prescribed pair of slices, test possible eigenvalue types, multiplicities, kernels and extensions to other slices. A complete exclusion applies to that pencil and its stated field. |

Exterior lower bounds on selected compressed tensors also apply to complex border rank. A lower bound of 15 still permits a 15-product solution. Failure to solve a compressed problem leaves other choices of the 32 fixed products open.

### Block dimensions

Three cyclic rectangular blocks of types (2,3,3), (3,2,3), (3,3,2) require at least four additional scalar products over any field. This permits arbitrary linear input maps. The proof constructs subspaces annihilating selected blocks. With at most three extra terms, vanishing matrix products would force one subspace to have both dimension at least four and dimension at most two. The contradiction excludes the entire layout.

Six 2×2 blocks at seven products each plus five scalar terms would use 47 products. Kill three blocks on one input. If the other two inputs inject into the remaining 17 coordinates, contraction rank can fall by at most two when restricting to the input images. The required rank is a multiple of four. This forbids rank three modulo four before restriction. The resulting parity equations force three scalar forms to be dependent on the common kernel of the killed blocks. Across the 60 choices of input and triple, at least 20 must have that dependency or a nonzero common kernel even after adding the five scalars. The degenerate layouts remain open. See `results/upgrade-106/BlockParity.md`.

When the six maps on one leg each have the form P X Q, kill three blocks on the second leg and the complementary three on the third. The two remaining input spaces multiply through just the five scalar terms. One space must have a common nonzero kernel vector or the other must have a common proper image space. Removing matrices that annihilate the opposite space must leave dimensions totalling at most six. This applies to all 20 complementary splits. See `results/upgrade-106/Complement.md` for the two rank bounds and their scope.

For each of the 60 choices of a leg and three blocks, take the common kernel of the three maps. **At least 30 kernels must consist entirely of singular matrices.** On every other kernel the five scalar forms span at most three dimensions. The proof compares coefficients in a bordered determinant. A fourth independent form would give an input where an odd ambient rank must equal a multiple of four. A nonsingular kernel also forces both complementary kernels on the other legs to have dimension four or five and a common kernel vector or a common proper image. At equality all 30 singular spaces must have both. See `results/upgrade-106/Border.md` and `results/upgrade-107/Compression.md`.

### Normal and transposed panels

See the [panel lower bound and companion exclusions](docs/theorems/thin-panels.md) for the full mixed-orientation argument and archive instructions.

The thin-panel package (`Matrix-thin-panels.zip`) covers independent calls that apply linear combinations of 2×2 blocks of the first input or their transposes to vectors formed from the second input. Each call must implement the full vector map. A width d call costs at least ⌈7d/2⌉ products even with both orientations present. Restricting every input block to a multiple of the first matrix unit forces total width at least 14. The full computation therefore costs at least 49 products. Sharing products between calls remains open.

The 46-product companion identity computes two ordinary and two transposed columns. The distance argument in Gap.md gives a lower bound of ten simple tensors for its difference from ordinary multiplication under invertible basis changes. A 47-product solution can retain at most 41 unchanged weighted terms under those changes of basis. In the original coordinates, at most **23** of its 46 weighted terms may survive. The fixed-term test splits the columns into two pairs, checks all 8,388,608 subsets of one pair and combines lower bounds using a common exterior projection. See FixedTerms.md and VerifyPanel.cs. This uses [Jeserigk's theorem](https://github.com/Justus42/matmul-rank-n2m) on the exact rank of the two-column problem.

Even when the weight on each product can change freely, a formula with at most 47 products can use at most **24** distinct three-factor directions from the companion in those coordinates, with at most **14** from each half. To test 25 directions, first bound the common kernels of each half. The surviving configurations require 23 fixed weights. Subtracting those 23 terms leaves room for 24 more products. The exterior projection has rank at least 146 in every remaining case, but 24 products give rank at most 144. See Weights.md and VerifyWeights.cs in the same package.

A separate commutative program in the same package multiplies ordinary four-by-four matrices in 46 scalar products by mixing inputs inside both factors. The sample passes 8,448 coefficient checks and 1,000 signed integer trials. This meets [Waksman’s 1970 count](https://ieeexplore.ieee.org/document/1671519) and does not count as a bilinear rank improvement.

### Sharing a 26-product formula

For multiplying a 4×2 matrix by a 2×4 matrix, if a subset of k output factors spans s ≤ 3 dimensions, the formula needs at least 23 + k − s products. Two proportional nonzero output factors therefore require at least 24 products. The bound follows by counting independent product vectors which give zero when the shared coordinates are perpendicular.

For one specific 26-product formula, integer elimination classifies the rank-one pairs in both original pair spaces over any field. Adding 21 products while keeping each added pair in the corresponding space would force the other half of the multiplication to use at most 23 products including two proportional outputs. That construction is impossible. The argument in `results/upgrade-107/One.md` further requires at least two independent directions outside the original pair space on each side. It uses third-order minors of the seed and lower bounds for computing the output modulo a small subspace. For a two-dimensional extension, every pair of independent added directions needs at least two other slots whose output contributions cannot be absorbed, with independent opposite input factors among them. See `results/upgrade-107/Pivots.md`. On each side the added pairs with nonzero class must occupy at least six slots. Their corresponding opposite factors must span at least four dimensions including all forms supported on a common row after a basis change. These two sets of added slots are disjoint. At most nine slots remain for all other types. A quotient bound and fourth minors further constrain the possible supports. See `results/upgrade-108/FullRow.md`, `Split.md` and `Four.md`. Higher-dimensional cancellations remain open. See also `results/upgrade-106/Bridge.md`.

### Two evaluations per product pair

In one construction each pair evaluates the same three linear forms with opposite perturbations. Subtracting the two products and dividing by two leaves terms linear and cubic in those perturbations. The construction requires the cubic terms to sum to zero. Restricting two inputs to upper triangular matrices gives a smaller multiplication tensor.

One proposed 23-slot core fails because two slices require five independent directions in four active slots. Another computes the triangular product in 19 terms and uses four more slots with a zero first perturbation. It satisfies the first 2,320 coefficient equations. Restricting the third input to its first row and setting the first input's first column to zero leaves twelve independent outputs of a flattening. Four original slots and the four additional slots can supply at most eight. The full construction would require at least eight such extra slots. See `results/upgrade-108/Flag.md`.

### Cyclic, group and character restrictions

* **Cyclic symmetry.** Subtracting the formula with two inputs exchanged isolates the commutator. Adding them isolates the symmetric product. Both must use compatible factors. In characteristic zero a cyclic solution of length at most 47 needs at least two three-product orbits outside the specified 14-dimensional control space of alternating volumes. Tests on common shifts of selected planes exclude further restricted families.
* **Order-three actions.** For the particular rational action and coordinates in the denominator proof, an exact invariant formula needs at least four three-product orbits with entries whose denominators are divisible by three. Dyadic coefficients alone cannot realize that action in those coordinates.
* **Pauli character templates.** Over F₃, two 16-product templates, one eight-product template and smaller templates costing at most seven cannot reproduce the specified signed multiplication table. Other template budgets remain open.

An exact commutator construction solves only the alternating part. A template rejection or a symmetry trial says nothing by itself about general asymmetric formulas.

## 6. How the GPU avoids repeating work

These decisions affect how much time a candidate receives. They contribute **zero** to the mathematical exclusion count.

| Mechanism | What it does | What could be missed |
|---|---|---|
| Start fingerprints | Normalize product signs and scales, round at 10⁻⁸ resolution, sort product hashes and consult a rank-specific archive that includes the CUDA policy. Eligible starts persist in SQLite. | Rounding and collisions can combine distinct starts. Some random, temporary, block and symmetry routes bypass the archive. |
| Residual fingerprints | Group repeated error patterns, retain diverse examples and spend fewer retries on old targets. | Different factorizations of the same error can have different repair opportunities. |
| Exact transformations | Use flips, splits, merges, rescalings and basis changes to get alternative representations. Some walk modes keep a short cache to discourage immediate reversals. | The cache cannot classify all equivalent formulas or prove a component exhausted. |
| Numerical ranking | Compare residual error, factor norms, cancellation, stability under rebalancing and prospects for rational reconstruction. | A promising path can pass temporarily through a high-error or poorly conditioned region. |
| Sparse and coupled changes | Price interactions between simultaneous changes, including their cross term. Prefer candidates moving enough products and adding independent pair directions. Keep some random proposals. | A strong local score may still preserve an impossible factor list. An aggressive filter can miss useful intermediate states. |
| Population management | Compare matched GPU trials, vary rank and parent, release products, refit, transfer candidates across ranks and reserve exploratory work. | An unproductive batch gives evidence about allocation only. |
| Bounded parameter and symmetry searches | Explore selected coefficient grids, denominator limits, group actions, temporary product counts and resource budgets. | Only a complete enumeration with exact rejection of every case can exclude the specified bounded family. Integer failure alone says nothing conclusive about fractional coefficients. |

The worker checks whether each of the 48 input and output positions has at least four active coefficients. In a field where one position fails, its rank-four target slice cannot be correct. The candidate can still serve as a parent. For optional polishing of weak candidates, the worker keeps one trial in seven when the candidate has deficient support, has no score improvement and the cell has fewer than 1% wins over at least 512 attempts with no saves or hits. This affects effort allocation. Skipping a repair proves nothing about its possible descendants.

### Ternary support and repair

The GPU checks 21,523,360 projective inputs per leg, counting active products and comparing their number with four times the rank of the input matrix. It accumulates the change in total deficit for each possible single-coefficient edit on that leg. A walk keeps a passing leg valid. A separate archive keeps up to 12 passing candidates by residual error. The support condition alone misses some bad formulas. Deleting the last reference product leaves zero violations and 2,560 incorrect entries. The worker uses a quarter of support batches to guide changes with a second test. It measures which dimensions of the target contraction are missing from the active columns on the next leg. The archive alternates fixed and rotating reuse in blocks of 24 support batches. The search tries short exchanges between products and changes coordinates for reused starts. For the last five places it favors candidates whose product ranks and linear dependencies require more changes from the known solution. It attempts exact completion on every eligible candidate before removing duplicate residuals. The worker keeps six independent fresh starts. On some batches it also rewards changes to pairs of factors relative to a starting parent, or uses one lane for a transformed reference with a product removed. A reference candidate passes the recorded distance tests if every paired span adds at least three dimensions and enough paired products leave the three original spans. It can still lack the linear dependencies needed to cancel those additions. These measures guide the search. They do not certify an algorithm.

During part of the ternary search the GPU can change two products together. It records signs on inputs where losing a single active product would break the rank requirement. This lets it check whether adding one factor to another on one leg, with a compensating subtraction on another leg, retains the required support. One version accepts moves with no increase in the error count. An exploratory version allows up to three additional errors. The worker also runs the same search without these moves for comparison. The full tensor equations still need to hold for success.

### Example from the current search

A matched replay on the round 28,981,082 sample produced 20 distinct qualifying F₅ candidates tying their parents at four wrong coefficients after removing repeated outputs. All retained the missing coefficient at index (0,0,0). Each changed one position on two legs and two on the remaining leg. The four-position proof covers all of them even though their other errors moved.

A separate experimental CUDA kernel frees the first row and column on each leg, seven positions per leg. It restricts moves to directions that preserve equations with the other two indices in the inner 3×3 blocks. It recovered 72 of 160 perturbed rank-48 controls and accepted none of 160 corrupted controls. All 68 ternary rank-47 endpoints passing a sampled support test failed the complete support check. These experiments are outside the certified totals.

## 7. How to audit a result

1. Identify the exact claim, including field, coefficient set, coordinates, fixed products, symmetry and product budget.
2. Check whether each rejected branch has a necessary inequality, a contradictory system, an exact counterexample or a complete finite enumeration behind it.
3. Count unresolved branches explicitly. A timeout, an incomplete enumeration and failure to find a useful projection all leave a branch open.
4. Check known solutions and intentionally corrupted inputs. For large enumerations compare independent traversals, arithmetic implementations or certificates, and state which parts were repeated.
5. For a proposed discovery, export the coefficients, reconstruct rational values where needed, and independently expand all 4,096 entries using exact arithmetic. Count nonzero products after simplification.
6. Compare counts only after matching the unit, normalization and overlap. Neither the number of starts nor the size of a proven family measures the fraction of the unrestricted problem solved.

### Supplementary proof archives

- Rational pairing conditions (`Matrix-pairing-verification.zip`) and two free products for one orbit of 32 omitted triples (`Matrix-two-free-triple.zip`)
- Triangular splitting (`Matrix-triangular-split.zip`), triangular verification (`Matrix-triangular-verification.zip`) and additional triangular certificates (`Matrix-triangular-193.zip`)

The archives cover overlapping families. Count each excluded case only once.

### Evidence in the project

Paths below are relative to the project root. The [core proofs](proofs/) ship with the source. The historical archives and upgrade directories listed here refer to local copies.

| Subject | Files |
|---|---|
| Tight inputs and the squared 2×2 construction | `results/upgrade-108/Nine.md`, `results/upgrade-110/proof/README.md`, `results/upgrade-110/proof/Verify.cs` |
| Worker behavior, archive and controls | `docs/rank-search.md`, `docs/dyadic-search.md`, `src/RankGpu.cs`, `src/RankArchive.cs` |
| Reference products and compressed target | `src/RankOrbitSeeds.json`, `src/RankCore.json` |
| Linear completion, support, projections and lifts | `src/RankFullBasis.cs`, `src/RankDirection.cs`, `src/RankKoszul.cs`, `src/RankLifting.cs`, `results/upgrade-103/Pencil.md` |
| Rank sums and graph exclusions | `results/upgrade-100/Packing.md`, `results/upgrade-102/Four.md`, `results/upgrade-103/Invertible.md`, `results/upgrade-105/Coverage.md`, `results/upgrade-105/graphs.txt` |
| Normalization and full decimal counts | `results/upgrade-102/Coverage.md`, `results/upgrade-105/dyadic-union.txt`, `results/upgrade-105/ternary-union.txt`, `results/upgrade-103/dyadic-invertible48.txt` |
| Reference replacement, block and library results | `results/upgrade-100/Confirmed.md`, `results/upgrade-97/OtherPairs.md`, `results/upgrade-96/Three.md`, `results/upgrade-99/Coverage.md`, `results/upgrade-99/SixChoices.md` |
| Modular distance proofs | `results/upgrade-101/TwoDirections.md`, `results/upgrade-102/EditBound.md`, `results/upgrade-104/Replacements.md`, `results/upgrade-105/Replacements.md` |
| Coordinate masks and independent checks | `results/upgrade-105/Coordinates.md`, `results/upgrade-106/JointBox.log`, `results/upgrade-106/VerifyMasks.log` |
| Compressed tensor restrictions | `results/upgrade-91/Fifteen.md`, `results/upgrade-92/SingleF5.md`, `results/upgrade-93/DefectThree.md`, `src/RankPairLimits.cs` |
| Special constructions | `results/upgrade-95/Cartan.md`, `results/upgrade-95/PauliBound.md`, `results/upgrade-101/Denominators.md`, `results/upgrade-105/Blocks.md` |
| Replay of tied candidates | `results/upgrade-106/Tied.cs`, `results/upgrade-106/tied-105.log`, `results/upgrade-106/TieAudit.log` |
| Campaign reports | `results/rank-5d-20261213-1410/hours` |

### Recompute the two normalized 47-product counts

Run from the project root in PowerShell with the .NET 11 SDK. The commands write to a new temporary directory and leave the recorded integers untouched.

```powershell
$source = 'results/upgrade-105'
$out = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
dotnet run --file "$source/Union.cs" -c Release -- $out.FullName
if ($LASTEXITCODE) { throw 'Row-space calculation failed' }
dotnet run --file "$source/AuditUnion.cs" -c Release -- $out.FullName
if ($LASTEXITCODE) { throw 'Independent count failed' }
foreach ($file in 'dyadic-union.txt', 'ternary-union.txt') {
    $expected = (Get-Content "$source/$file" -Raw).Trim()
    $actual = (Get-Content (Join-Path $out.FullName $file) -Raw).Trim()
    if ($actual -ne $expected) { throw "Mismatch in $file" }
    "$file matches all $($actual.Length) digits"
}
```

This reproduces the counts for the listed profiles. The graph searches and their assumptions are separate verification work, documented in the evidence files above.
