# LiveSat CPU controls

Run the checks from the repository root with the .NET 11 SDK. The build
includes the worker, native CP-SAT libraries, and binary and ternary fixtures.
Each command uses the current host's runtime identifier.

```sh
dotnet run --project tools/ChecksSat -c Release
dotnet run --project tools/ChecksSat -c Release --no-build -- windows
dotnet run --project tools/ChecksSat -c Release --no-build -- parallel
dotnet run --project tools/ChecksSat -c Release --no-build -- timeout
```

The window controls replay synthetic tensors with simultaneous low-bit
changes, high bits outside the window, mod-4 carries and inconsistent lifts.
They also test one-error relocation and an infeasible support constraint in
F3 and F5. The parallel checks use one persistent client per field for
characteristics 2, 3, 5 and 7.

The timeout test starts a separate copy of the checks executable as a stalled
worker. Further requests test rejection of a forged mod-4 witness and an
invalid binary graph variant.

## Checkpoint controls

Use a frozen checkpoint containing rank-47 one-error archive entries in
F3 and F5. Replace `tmp/checkpoint.json` with the path to your copy.

```sh
dotnet run --project tools/ChecksSat -c Release --no-build -- binary tmp/checkpoint.json 3000
dotnet run --project tools/ChecksSat -c Release --no-build -- snapshot tmp/checkpoint.json 8 3000
dotnet run --project tools/ChecksSat -c Release --no-build -- diversity tmp/checkpoint.json
dotnet run --project tools/ChecksSat -c Release --no-build -- portfolio tmp/checkpoint.json 1200 2
dotnet run --project tools/ChecksSat -c Release --no-build -- reduction tmp/checkpoint.json
dotnet run --project tools/ChecksSat -c Release --no-build -- batch tmp/checkpoint.json 3000
```

`portfolio` compares 1, 2 and 4 native CP-SAT workers on the same selected
terms, masks, seeds and deadlines. It rotates execution order across windows.
The arguments set milliseconds per window and the number of seed repetitions.
Each timed call includes model construction. The binary models here bypass
the separate XOR reduction. The CSV records process CPU time, elapsed time,
solver status and verified Hamming errors. Coupled binary windows use mod 4,
and projected windows use mod 2.

`reduction` checks XOR propagation against exhaustive alternatives for
three products with two-coordinate legs. It measures how often binary
checkpoint windows cannot change two products as masks expand.

`batch` runs three persistent clients together on checkpoint parents with a
shared starting barrier per round. It checks all returned tensors, including
the binary variants. Run from the same frozen checkpoint for comparisons.

`binary` replays rank-47 graph vertices, checks each obstruction certificate
against the full Jacobian, and verifies returned graph variants independently.
Failure counts depend on the equation order. Class indices refer to the
checkpoint's rank-47 vertices, with -1 for a variant matching none of them.

`snapshot` tests up to eight one-error entries and one other archive entry
per field with a 3,000 ms budget. It verifies each result on matrix units.
`supportEdits` counts positions where a coefficient became zero or nonzero.
`incidenceChanged` compares sorted counts of zero products of adjacent
factor matrices. Equal counts leave basis equivalence undecided.
`diversity` compares support multisets over 12 seeds on one input per
field, ignoring product order and nonzero coefficient values.
