# Proofs and verification

These checks address different mathematical questions. Run the commands from the repository root with .NET 10.

| Claim | Evidence |
|---|---|
| 48 products suffice over the rationals | [Derivation](Family48/Family.md), [coefficients](Family48/PencilFamily.json) and [symbolic checker](Family48/ConfirmFamily.cs) |
| Border rank is at most 47 | [Polynomial identities](../tools/Rank47/README.md#proof) and [integer verifier](../tools/Rank47/Certificate/README.md) |
| The binary search connects classes 3 and 4 | [Move certificate](binary-circuit-3-4.json) and [replay code](../tools/ChecksCircuit/Program.cs) |
| Four 47-product integer formulas each recover 61 of 64 monomials | [Coefficients](../fixtures/partial.json) and [exact replay](../tools/Rank47/Corrections/profiles.py) |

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

Initialize the [submodules](../.gitmodules) for the binary reference. The partial-product check uses Python 3.10 or newer.

```sh
git submodule update --init --recursive
dotnet run -c Release --project tools/ChecksCircuit
python -B tools/Rank47/Corrections/profiles.py
```

The [research log](../docs/research-log.md) and [exclusions](../Matrix-search-eliminations.md) also describe historical experiments. Their campaign files and optional witness archives remain local. The commands above work without those files.
