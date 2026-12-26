# Rank-47 results and handoff

**The 4 × 4 matrix multiplication tensor has border rank at most 47 over the rationals.** The [cyclic integer certificate](ExactBorder/border47.json) and a [second integer reconstruction](Geometry/exact.json) both pass coefficient verification. These are upper bounds. We do not claim minimality, novelty or inequivalence of the two certificates. Ordinary rank at most 47 remains open in this repository. The [48-product family](../../proofs/Matrix-exact-48-family.zip) is the ordinary-rank baseline.

## Verify the result

From this directory with .NET 10, the following command verifies both original certificates and the [reduced correction](Corrections/reduced.json) on CPU. No numerical library, search data or GPU is needed. A successful limit verification returns exit code 0.

```powershell
dotnet run --project Certificate -c Release -- ExactBorder/border47.json Geometry/exact.json Corrections/reduced.json
```

The [independent verifier](Certificate/README.md) reads consecutive triples of length-16 rows. It computes all Laurent coefficients with arbitrary-precision integers and compares direct multiplication with the expansion at eleven dyadic parameters. The supplied certificates contain only small integers. The [cyclic generator](ExactBorder/Program.cs) also performs checked integer arithmetic. Regenerate and check it from this directory with

```powershell
Push-Location ExactBorder
dotnet run -c Release
Pop-Location
dotnet run --project Certificate -c Release -- --self-test
dotnet run --project Certificate -c Release -- ExactBorder/border47.json
```

## Proof

Use the trilinear form tr(ABC). Row-major index 4i+j represents matrix coordinate (i,j). Let T have ones at (4i+j,4j+k,4k+i) and zeros elsewhere. A triple (a,b,c) stands for a ⊗ b ⊗ c. Its bilinear implementation multiplies ⟨a,A⟩ by ⟨b,B⟩ and writes the result to output (i,k) with weight c[4k+i]. Write F for the sum over triples. The letters below denote the arrays in the JSON file.

The certificate specifies a polynomial tensor using 33 + 9 + 5 products over ℚ(t).

```text
P(t) = F(X + tY + t²W) + t F(M + tD) + t² F(S).
```

The outer scalar t or t² can be absorbed into one leg of each term. Let J(X,Y) and Q(X,Y) be the linear and quadratic coefficients in F(X+tY). The conditions for a degeneration of order two are

```text
degree 0    F(X)                             = 0
degree 1    J(X,Y) + F(M)                    = 0
degree 2    J(X,W) + Q(X,Y) + J(M,D) + F(S) = T.
```

1. In the cyclic construction the 33 leading terms expand to 84 signed units occupying 42 positions, with one plus and one minus at each. The graph joining cancelling terms is connected. For fixed leading triples their dependence is unique up to common scale.
2. The nine middle products are three cyclic copies of one group. Write eᵢ for coordinate vector i. One group sums to (e₆+e₇) ⊗ e₃ ⊗ (e₁₃−e₉) + e₁₂ ⊗ e₂ ⊗ e₉. This is exactly cancelled by changing leg 0 of leading term 18 by e₉−e₁₃ and leg 2 of term 24 by −e₂, and rotating the changes for the other groups. Terms and legs are zero-based. Each affected product changes one leg, hence Q(X,Y) = 0.
3. The remaining equation is linear in W,D. Cyclic symmetry gives 14 representative products with 48 unknowns each. Integral elimination has 410 pivots in 672 columns and returns 69 nonzero representative coefficients with magnitude at most 3. The full arrays have 207 nonzero correction entries. Substitution into all 4,096 coordinates verifies the constant equation, independent of the elimination method.

Thus t⁻²P(t) tends coefficientwise to T. This proves the bound, including over ℝ and ℂ. The integral polynomial identity through degree two can also be reduced modulo any prime as a formal degeneration.

[Exact output](ExactBorder/verified.txt) gives 45, 225, 0 and 174 nonzero residual entries at Laurent powers 1 through 4. At zero-based tensor coordinate (2,3,12), the residual of the cyclic formula is exactly −t. No finite nonzero t gives an ordinary algorithm in that formula. Coefficient extraction and interpolation have additional arithmetic costs.

## Higher-order corrections

The [exact correction search](Corrections/README.md) varies W and D over all 262 cyclic free dimensions. The new [ternary formula](Corrections/reduced.json) preserves X, Y, M and S. The table counts nonzero coordinates in P(t) − t²T before dividing by t².

| Formula | Degree 3 | Degree 4 | Degree 5 | Degree 6 |
|---|---:|---:|---:|---:|
| Original cyclic | 45 | 225 | 0 | 174 |
| Reduced | 24 | 96 | 0 | 0 |

With these fixed X, Y, M and S, **24 is the minimum degree-three support** even when the rotations vary independently across all 786 free dimensions. The degree-four minimum of 96 applies only to the narrower search described in [Corrections](Corrections/README.md). If degree six vanishes, two coordinates of the residual differ by −t⁴, ruling out every nonzero specialization in that case.

Allowing Y and all higher leg coefficients to vary gives a 47-product example with zero degree-three error. A [power-series check](Corrections/lift.py) shows that the same starting X, M and S cannot also cancel degree four. These results concern this particular construction. They give no general lower bound on ordinary rank.

The [two-parameter check](Corrections/circuit.py) extends the obstruction to every nonzero P,Q in the [circuit](Circuit/README.md) with the Geometry pivot embeddings and the same M,S. The [first-order calculation](Corrections/first.py) extends the original 99 directions to 102 by taking three sums of omitted coordinates. With the 786 independent corrections this gives **888 parameters** preserving the first three coefficients. The [CPU experiments](Corrections/README.md#finite-parameter-probe) lowered the numerical residual at t = 1/8. Ordinary rank 47 remains open.

## Live search results

On 26 December 2026, revision `1ea106ee` ran the live rank-47 and rank-46 portfolio for 30 minutes on a copy of the stopped checkpoint. It advanced from round 39,342,833 to 39,385,817. The worker recorded 6,668,288 walks, 241,180,672 modular repair proposals and zero new modular hits. Both unrestricted numerical records held. No ordinary formula or new border certificate was found.

| Rank | Norm cap | Initial relative error | Final relative error | Relative reduction |
| ---: | ---: | ---: | ---: | ---: |
| 47 | 1,536 | 0.303435% | 0.272709% | 10.13% |
| 47 | 3,072 | 0.145377% | 0.143230% | 1.48% |
| 47 | 4,096 | 0.107182% | 0.106932% | 0.23% |
| 46 | 4,096 | 0.887974% | 0.830844% | 6.43% |

The [repair replay archive](../../proofs/Matrix-rank47-scaled-repairs.zip) contains the final retained deletion pools, verification code, instructions and expected results. At each scale q the target is qT modulo 2q. For each of the 36 retained rank-47 parents a row combination annihilates every derivative and pairs nontrivially with the residual. Changing at most one factor of each product gives exactly the linearized change, so those edits cannot repair these parents.

The six closest parents each miss one complete four-term output dot product. For each seven-product subset, the replacements must sum to those seven old products plus the residual. Matrix flattenings excluded all but 142 of the 377,348,994 subsets across the six parents. Projected skew block matrices excluded the remaining 142. A smaller repair could leave some of the seven products unchanged. Thus **each of these six parents needs at least eight changed products**. This gives no general lower bound on ordinary rank.

### CPU replay after the search changes

All three [Lab starts](../../docs/rank-search.md#rank-47-lab-starts) won their matched caps when replayed against the saved population. The [4,096 point](Lab/curve/trial-4096.json) has 0.089886% relative error, 15.94% below the final live result at that cap. All 4,096 coefficients still have nonzero residuals in exact replay of the stored floating-point factors.

The [coupled repair check](../../docs/rank-search.md#live-route-tests) tried 32 deterministic starts per eligible parent. It produced 574 proposals in 1,152 rank-47 attempts, including proposals for all six four-error parents. Each corrected its selected coefficient. None reduced its parent's total error count. At rank 46, eight of 570 proposals reduced their parent's error count in 960 attempts. No proposal solved the full modular target. These figures measure CPU preparation. The following run measured these starts.

### Lab continuation and new checks

Revision `98a274cc` completed a second 30-minute run on 26 December, from round 39,385,817 to 39,428,213. At rank 47 the relative errors at caps 2,048 and 3,072 fell by 11.32% and 15.95% during the run. At 4,096 the import accounted for almost the entire improvement. The final relative error there was 0.089886%. Among 784 rank-47 coupled attempts, 412 generated templates and two improved their parents before CUDA. Neither q = 4 nor q = 8 recorded a gain. No new liftable scaled sum emerged.

The following checks use the revised algorithms after that run. They have no live campaign budget.

- The [coplanar walk](../../src/LiveWalkCoplanar.cs) found 150 reductions in 100 walks of 64 steps. At 54 products up to 18 original products had changed. All 42 returns to 48 recovered exact rational identities. After rescaling factors within products and ignoring product order, every return matched the starting formula modulo 2³¹−1. No 47-product identity emerged.
- On the final retained rank-47 pools, the [relaxed two-plane repair](../../src/LiveScaledCoupled.cs) improved 22 of 288 attempts at q = 4 and 29 of 352 at q = 8. The best still had four errors. The best repair of the two 4T modulo 16 starts reduced the error count modulo 32 from 132 to 104. Doubling the first leg to target 8T gave 105 errors modulo 64 at best. Both experiments preserved every lower digit.
- The [new algebraic searches](Corrections/README.md#leading-spaces-and-finite-fields) tested leading subspaces, nonlinear specialization and independent symmetric sums. The closest sampled finite-field sums had 46 erroneous coefficients. These counts use different fields and objectives from the scaled search.

See the [walk and repair checks](../../docs/rank-search.md#live-route-tests) for the commands. These CUDA controls exercise planted dependencies. The next run measured the detector in live walks.

### Coplanar continuation

Revision `977d8627` ran the rank-47 and rank-46 portfolio for 30 minutes on 26 December 2026, starting from a copy of the Lab checkpoint. It completed 35,859 rounds, from 39,428,213 to 39,464,072. The worker exited cleanly with all rounds saved. **No ordinary rank-47 formula or new border certificate was found.**

| Rank 47 norm cap | Initial relative error | Final relative error | Relative reduction |
|---:|---:|---:|---:|
| 1,536 | 0.272693% | 0.247723% | 9.16% |
| 2,048 | 0.201448% | 0.199230% | 1.10% |
| 4,096 | 0.089886% | 0.089886% | 0% |

The best point at 1,536 descended from the 4,096 Lab start through regularized GPU L-BFGS. Its achieved norm was 1,528.66. The unrestricted leaders at both ranks held. Exact dyadic replay of all 32 final numerical leaders found nonzero residuals at all 4,096 entries in each.

- **Walks.** The detector removed 3,050,864 products in 193,593,344 dependency checks across 5,947,392 walks. The largest circuit grew from 10 to 33 products. Removals per 1,000 checks rose from 5.27 to 15.76, while walk count fell by 5.71% across the two runs. The adaptive schedules differed. The CPU shadow walks applied 983 bridges in 276 samples with 90 product reductions and no returns to 48. The binary archive still has five rank-47 classes. The nine additional binary representations all have obstructions modulo four.
- **Coupled repairs.** At rank 47, 684 attempts produced 465 templates. Before CUDA, 35 improved their own parents, up from two in 784 attempts in the Lab run. Only three rows derived from these templates reached the device shortlist. One beat its original parent. The best retained error counts stayed at 7, 4 and 4 for scales 2, 4 and 8. The imported seeds reached their expected precision, with 104 and 105 errors at best on the next digit. No lift succeeded.

The [replay archive](../../proofs/Matrix-rank47-coplanar-run.zip) includes the measured counters, the six numerical points in the table and fixed-digit obstruction witnesses. Extract it and run `python verify.py` with Python 3.10 or later. The verifier checks the nine binary sums and all 32 rank-47 deletion parents already correct modulo their scale. The four other parents were at lower precision. Each obstruction applies only while the corresponding lower digits remain fixed.

## Research workflow

The numerical work explains how to look for other constructions. None of it is a prerequisite for verifying the bound. The CPU programs are separate from the production runner and contain no checkpoint updates. Build all twelve projects from here with

```powershell
dotnet build Rank47.slnx -c Release -m:1 -p:UseSharedCompilation=false -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true -warnaserror:IDE0005
```

1. [Lab](Lab/README.md) contains the input factors, curvature and continuation solvers and exact replay for the unequal and nearly equal weight families. Look at the stationary point at [N = 24,414](Lab/next/lower/point-24414.json). Its observed relative error is 0.000148437139365. Numerical continuation alone gives no certificate.
2. [Branches](Branches/README.md) contains four asymmetric saddle points. Each has one negative curvature direction. All four have higher error than the lowest saved solution at the corresponding norm. Continuity between those samples remains unproved.
3. [Circuit](Circuit/README.md) solves the sparse leading cancellation symbolically in a learned 11-dimensional basis per mode. Two nonzero parameters remain after rescaling. Its 45 cancelling pairs refer to these coordinates. The cyclic certificate uses 42 pairs in different coordinates after specialization.
4. [Remainder](Remainder/README.md) decomposes the finite remainder and supplies a joint numerical fit. The [joint coefficients](Remainder/joint.json) are a reconstruction seed. Their exact binary64 replay fails the pole and constant equations. [Geometry](Geometry/README.md) recovers projective frames, specializes to integer supports and solves the remaining linear equations exactly.
5. [ExactBorder](ExactBorder/Program.cs) generates the cyclic identity directly from sparse factors. [Certificate](Certificate/README.md) checks the exported factors independently. Preserve both certificates when exploring changes.

## Open work

- For an isolated nonzero specialization with fixed X, Y, M and S, keep degree six. Its coefficient at (4,14,5) minus that at (0,14,4) must equal 1/t². Check the combined residual at all 4,096 coordinates with exact arithmetic. For coefficientwise cancellation through degree four, change at least one of X, M or S or change the order pattern.
- Examine the other stationary configurations for distinct integer supports. Check exact coefficient identities before reporting rank claims. Matching numerical fits or term counts do not establish equivalence.
- For smaller border rank, look for an explicit rank reduction or a new degeneration using at most 46 terms. Removing any single leading triple without changing the others breaks the connected cancellation.

The production search is controlled separately. Consult the repository [README](../../README.md) and inspect the local campaign state before considering any restart.
