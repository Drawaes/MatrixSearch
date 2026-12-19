# Sparse tensor SAT benchmark

Run from the repository root on Windows x64 with the .NET 10 SDK. NuGet restores the locked Z3 and OR-Tools packages into this project's ignored `obj/packages`. Each invocation runs up to two simultaneous single-worker searches.

```powershell
$env:DOTNET_PROCESSOR_COUNT = 2
$proj = 'tools/Discovery/Sat/Sat.csproj'
dotnet restore $proj --locked-mode --disable-parallel
dotnet build $proj -c Release --no-restore -m:1
$app = 'tools/Discovery/Sat/bin/Release/net10.0/win-x64/Sat.dll'
dotnet $app run demo 800 '^(f2-planted-2|f3-flex-5|f3-corrupt)$' sat,cp,smt,maxsat,local,repair,pairs 47
dotnet $app verify demo
dotnet $app inspect repair f3-flex-5 repair
dotnet $app run two 2000 '^two-' sat,cp,smt,maxsat,local,repair,pairs 47
dotnet $app verify two
```

The `two-` templates use [F3Two.txt](F3Two.txt), the first parent from the [GPU seed 9423 output](../../../results/discovery-audit/Gpu/extra-9423/search-3-47-False.json). Each name selects a sign-only or expanded mask. The [GPU report](../../../results/discovery-audit/Gpu/Report.md) gives the independent residual check.

`run NAME [milliseconds] [case-regex] [comma-separated-methods] [seed]` replaces NAME.jsonl and NAME.csv under `results/discovery-audit/Sat`. The defaults select 800 ms, all 47 base cases, the four global solvers plus local search and seed 47. Select `^six-` for the four follow-ups. Use fresh names to preserve archived assignments. `verify NAME` reads saved assignments and rebuilds the CSV. `inspect NAME CASE METHOD` prints the nonzero residual coefficients in zero-based trace order.

## Templates

Each product stores A, B and transposed output C as three consecutive row-major 16-vectors. For matrix units the required coefficient of A_ij B_jk C_ki is one. All other cells must vanish. Every leg must be nonzero. The masks specify permitted coefficients for every term and leg. No complete term is frozen in the global models. Fixed signed supports set the leading A and B signs positive by absorbing the signs into C. Flexible signed coefficients range over -1, 0, 1. P=0 denotes integer equality.

- `f2-planted-N` adds N random slots per leg where available to the AlphaTensor rank-47 support in `upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz`. All allowed bits are unknown. `f2-ban-N` deletes and forbids a live slot, expands the support and adds repair slots. `f2-r46-N` drops a small product and expands the mask.
- `f3-sign-i` and `f3-flex-i` use zero-based row i of `src/RankCutStarts.txt` with fixed support or optional coefficients plus repair slots. `f3-r46-i` drops one term and widens the mask. Repair slots allow additional products at wrong cells, favoring terms needing fewer new coefficients.
- `z-binary-sign` and `f3-binary-sign` search signs on the binary support. `z-flex-i` permits erasures and extra signed entries.
- `restricted` and `planted-flex` use the 47 surviving Strassen-square products with A_00 and A_33 zero. The latter adds one optional slot per leg. `corrupt` reverses the target sign for A_01 B_10 C_00 on the fixed mask.
- `six-sign` and `six-patch-N` use `F3Six.txt`, a verified six-error rank-47 ternary assignment in the same digits as the cut starts. The patches expose up to N more products per bad cell.

## Methods and checks

Z3's `sat` tactic solves Boolean products with parity, a modulo-three state machine or a binary adder. `maxsat` uses Z3 Optimize with one unit-weight soft equality per cell and hard leg constraints. `smt` uses QF_BV with seven-bit unsigned sums of shifted products, bounded by 94. OR-Tools `cp` uses native XOR on Boolean conjunctions or signed integer products with bounded quotient variables for F3.

`local` uses random-order strict coordinate descent with incremental Hamming gains, perturbations and restarts. Controls start cold. On search cases local search starts from the input, while global solvers receive only domains and equations. `repair` and `pairs` spend one fifth of their budget on local search and optimize groups of 3–8 terms or pairs with MaxSAT. They subtract frozen contributions from every target cell. Pairs prioritize coverage of errors relative to product count. The seed affects local and hybrid search. Time limits and scheduling affect the number of sweeps and subproblems.

JSONL stores each returned assignment as 0, 1 and minus characters. The dense checker validates domains and all 4,096 coefficients. A second checker independently multiplies all 256 pairs of matrix units. UNKNOWN includes timeouts and supplies no witness. UNSAT applies only to that mask and alphabet. OPT records completed optimization, BEST a heuristic result. The benchmark stores no proof traces. See [Report.md](../../../results/discovery-audit/Sat/Report.md) for reproduction and measurements.
