# Proofs and verification

These checks address different mathematical questions. Run the commands from the repository root with .NET 11.

| Claim | Evidence |
|---|---|
| 48 products suffice over the rationals | [Derivation](Family48/Family.md), [coefficients](Family48/PencilFamily.json) and [symbolic checker](Family48/ConfirmFamily.cs) |
| Border rank is at most 47 | [Polynomial identities](../tools/Rank47/README.md#proof) and [integer verifier](../tools/Rank47/Certificate/README.md) |
| The 48 binary references occupy five obstructed classes | [Classification audit and limits of the public replay](../docs/theorems/binary-quotient-connectivity-and-2adic-obstructions.md#verification) |
| The two rank-profile blocks give complementary first-order motions | [Restricted Jacobian and quadratic audit](../docs/theorems/rank-48-restricted-tangents.md) |
| The binary search connects classes 3 and 4 | [Move certificate](binary-circuit-3-4.json) and [replay code](../tools/ChecksCircuit/Program.cs) |
| Four 47-product integer formulas each recover 61 of 64 monomials | [Coefficients](../fixtures/partial.json) and [.NET 11 C# replay](../tools/Rank47/Corrections/Profiles.cs) |
| All 216 $\langle 2, 2, 2 \rangle$ restrictions satisfy four independent conciseness laws and multi-frame shear invariance, with twelve ranks 40–46 four-law controls | [Local conciseness proofs](../docs/theorems/local-2x2x2-conciseness-paired-rank-and-partition-floors.md), [projected-support and shear proofs](../docs/theorems/projected-bilinear-obstruction-and-multi-frame-shears.md), [`Subproblems216.cs`](../tools/Rank47/Corrections/Subproblems216.cs) and [`ProjectedSupportCheck.cs`](../tools/Rank47/Corrections/ProjectedSupportCheck.cs) |
| Binary-to-mod-4 lifting is strictly first-order linear, $\mathrm{Strassen}^{\otimes 2}$ has 108 Kuranishi-obstructed tangent directions, and decoupled Puiseux jets eliminate fractional aliasing | [Witt-jet, projective-height and Puiseux proofs](../docs/theorems/witt-jet-lifting-projective-height-and-valued-degenerations.md) and [`WittJetAndHeightCheck.cs`](../tools/Rank47/Corrections/WittJetAndHeightCheck.cs) |

## Exact family

```sh
cd proofs/Family48
dotnet run --file PencilFamily.cs -c Release -- Reference.json Rebuilt.json
dotnet run --file ConfirmFamily.cs -c Release -- Rebuilt.json Reference.json
cd ../..
```

## Border construction

```sh
dotnet run --project tools/Rank47/Certificate -c Release -- tools/Rank47/ExactBorder/border47.json tools/Rank47/Geometry/exact.json tools/Rank47/Corrections/reduced.json
```

## Additional controls

Initialize the [submodules](../.gitmodules) for the binary reference. All controls below run natively on .NET 11 without Python or CUDA ([`profiles.py`](../tools/Rank47/Corrections/profiles.py) remains available as an optional Python cross-check).

```sh
git submodule update --init --recursive
dotnet run --project tools/ChecksCircuit
dotnet run --file tools/Rank47/Corrections/Profiles.cs
dotnet run --file tools/Rank47/Corrections/Loops.cs
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --file tools/Rank47/Corrections/ProjectedSupportCheck.cs
dotnet run --file tools/Rank47/Corrections/WittJetAndHeightCheck.cs
dotnet run --file tools/Rank47/Corrections/Span.cs
dotnet run --file tools/Rank47/Corrections/Planes.cs
```

See [original theorems](../docs/theorems/README.md) for mathematical statements and proofs of the results established in this repository, and [known bounds and foundations](../docs/known-bounds-and-foundations.md) for published bounds and external papers. The [research log](../docs/research-log.md) and [exclusions](../Matrix-search-eliminations.md) also describe historical experiments whose campaign files and optional witness archives remain local. The commands above work without those files.
