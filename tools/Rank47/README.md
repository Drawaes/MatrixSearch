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

The [two-parameter check](Corrections/circuit.py) extends the obstruction to every nonzero P,Q in the [circuit](Circuit/README.md) with the Geometry pivot embeddings and the same M,S. For finite specialization, [99 compatible first-order directions](Corrections/first.py) give **885 parameters** together with the independent corrections. The [CPU experiments](Corrections/README.md#finite-parameter-probe) lowered the numerical residual at t = 1/8. Ordinary rank 47 remains open.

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
