# A two-parameter leading cancellation

[circuit.json](circuit.json) encodes a zero sum of 33 simple tensors in dimension 11 × 11 × 11. For each listed coordinate put sign times Pᵖ Qᑫ at the specified mode, term and index. Use zero for unlisted entries. Terms run from 6 to 38 inclusive in the original zero-based numbering. P and Q can be arbitrary nonzero rationals. The identity survives arbitrary independent linear embeddings of the three 11-dimensional spaces.

## Derivation and scope

The input is the folded large group of the [numerical decomposition](../Lab/next/lower/point-24414.json). The three pivot lists pick a basis in each mode. Orthogonal projection and a threshold of 0.001 on normalized coordinates propose a sparse pattern. Thresholding is a heuristic. The integer proof only concerns the resulting support.

- The 143 nonzero factor entries contribute to 45 positions in the expanded tensor. Each position receives precisely two contributions with opposite signs. The graph on 33 terms with one edge per pair is connected. Following the edges forces every coefficient of a linear dependence among the 33 fixed triples to be the same.
- Divide each entry by its chosen sign. Each pair imposes equality of two products of three nonzero variables. The 45 exponent rows have rank 44. Integral row operations with unit pivots give a Laurent monomial solution with 99 free nonzero variables. Every substitution is checked by evaluating the original exponent rows exactly.
- Per triple, fix the first occupied coordinate in each of the first two modes by redistributing scalar factors without changing the product. Fix one more entry by an overall scaling. In each mode a spanning tree on the 11 coordinates uses 10 relative coordinate scales. Set the two entries defining each edge equal after sign removal. The tree construction and the individual row normalizations can be performed in that order. These 97 normalizations leave two parameters. This describes the selected support up to those scalings. We have no classification under arbitrary basis changes or across other supports.

## Fixed pivot embeddings

[The symbolic check](../Corrections/circuit.py) embeds the three pivot bases using the corresponding vectors of [Geometry](../Geometry/exact.json). For every nonzero P and Q it solves the first two correction equations with the same M and S. The [degree-four obstruction](../Corrections/README.md#varying-the-leading-circuit) persists throughout this family. Changing the pivot embeddings or the initial middle and tail products remains open.

## Relation to the finite data

The measured factors have finite nonzero residuals. For each sample, project the logs of absolute coordinate magnitudes onto the nullspace of the 45 equality rows. Check the signs separately, embed back into the numerical basis and compute the linear and higher-order parts of the difference. In [results.txt](results.txt), maxDelta is the largest relative movement of an individual leg. At norm 24,414 it is 0.00055966. The parameters of the projected sample in this convention are approximately 1.044055 and 1.008252. Their exact limiting values are unknown.

[frame.json](frame.json) contains the projected coefficients relative to unit pivot directions and measured leg lengths, with exponent directions for varying the two parameters multiplicatively. [The joint solver](../Remainder/JointFit.cs) uses that file. The [final integral construction](../ExactBorder/Program.cs) has its own independent proof in the full 16-dimensional coordinates. No proof of convergence of the numerical path is required.

Run from this directory with .NET 10 on CPU.

```powershell
dotnet run -c Release -- ../Lab/next circuit.json frame.json
```
