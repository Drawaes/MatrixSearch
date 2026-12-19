# Fixed-pair Segre search

Run from the repository root with .NET 10. The program uses a single CPU search thread, no packages and no campaign services.

```powershell
$env:DOTNET_PROCESSOR_COUNT = 2
dotnet run -c Release --project tools/Discovery/Segre
dotnet run -c Release --project tools/Discovery/Segre -- --pilot
dotnet run -c Release --project tools/Discovery/Segre -- --controls
dotnet run -c Release --project tools/Discovery/Segre -- --binary
```

The full run writes `runs.json`, `binary.json`, two modular matches and `rational.json` under `results/discovery-audit/Segre`. The pilot command regenerates the matches. Controls print to stdout. All indices start at zero. Each term stores three 16-vectors in trace order. The rational witness divides A alone by `denominator`.

## Search

* `Geometry.cs` enumerates pairs sharing a line, triples of left and right ranks at most two and sets of four through six of ranks at most three. Quotienting successive independent points and grouping proportional images finds all qualifying flats.
* `Search.cs` enumerates projective left factors in the box. For each y it solves for the matrices with every column in the line of y and enumerates their projective points. Every new line permits a basis exchange at any nonzero coefficient. The benchmark uses the first such slot and applies the inverse transformation to A. It checks the full tensor and pair independence after each move.
* At defect one, append one independent target slice to the pair basis. Project the recovered coefficient columns modulo the coefficient of the extra slice. Zero, parallel and minimally dependent triples are exactly the circuits of size one through three. Removing a circuit K leaves a target quotient of dimension |K|. The solver accumulates independent product images there and solves A on reaching full dimension.
* The sparse solver restricts the left support first. It solves linear equations for proportional rows with unrestricted right factors. `Directions` counts covered projective vectors, including pruned supports. `Tested` counts explicit complete ratio trials. `Fibers` counts nonempty left directions in sparse mode and contained product lines in catalog mode.
* `Minors.cs` uses all 2×2 minors to certify complete product catalogs where possible. `Match.cs` enumerates projective frames on eight rank-one column lines per leg for the reference comparison. `Rational.cs` checks the particular signed lift by integer multiplication.

The solver assumes independent pair columns and targets the supplied 16×16×16 tensors, fields through 101 and at most 48 terms. It skips dependent corpus pairs. Sparse scans have a weight bound unless a complete catalog is available. The frame matcher and rational lift specialize to the pilot. A fixed-pair obstruction leaves changes to the pair span and mixed-leg searches open.
