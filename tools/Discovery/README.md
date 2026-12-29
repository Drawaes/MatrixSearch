# Discovery benchmarks

The target is an exact rational decomposition of the 4×4 multiplication tensor with 47 or fewer products. See the [research log](../../docs/research-log.md) for campaign outcomes. These historical experiments refer to local paths under `results/`. Some analyses require saved campaigns that are excluded from Git. The [main verifiers](../../README.md#verify-on-cpu) run independently of them.

The [production portfolio](../../docs/rank-search.md#live-portfolio) uses the benchmark inputs and selected algorithms. `dotnet run --file Build.cs` builds that worker and its SAT helper. The isolated benchmark build below only supplies the experiment commands. To regenerate the compressed projection maps after reproducing the CPU and GPU catalog files, run `dotnet run --project tools/Discovery/GpuCatalog -- --export`.

## CPU projects

For the production CUDA and CPU controls, follow the [live route tests](../../docs/rank-search.md#live-route-tests). The standalone benchmark commands use their own batch sizes and search budgets.

Use .NET 11 from the repository root. Build all twelve experiments with `dotnet build tools/Discovery/Discovery.slnx` or run an individual project. The [SAT benchmark](Sat/README.md) targets Windows x64.

- [Inverse pairs and equivariant Gram systems](Symmetry/README.md)
- [Integral subgroup catalog and FP64 orbit optimization](Catalog/README.md)
- [Modular orbit searches](ModularCatalog/README.md)
- [Complex and real QR variable projection, L-BFGS and LM](Complex/README.md)
- [Quadratic arithmetic](Quadratic/README.md)
- [Gauge recovery, continued fractions and lattice reduction](Gauge/README.md)
- [Laurent diagnostics](Border/README.md)
- [ADMM, box constraints and homotopy](Continuation/README.md)
- [SAT, MaxSAT, CP-SAT and SMT](Sat/README.md)
- [Exact pair rewrites and circuits](Segre/README.md)
- [Policy and schedule search](Learning/README.md)

## CUDA commands

Run the [build app](../../Build.cs) with `--discovery` on Windows or Linux. It detects the GPU architecture and writes an isolated executable, tables and CUDA library under `results/discovery-audit/Gpu/bin/`. The [build guide](../../docs/running.md#build-and-test) lists the prerequisites. Use fresh output directories. Reusing an output path replaces the log and named candidates.

```powershell
dotnet run --file Build.cs -- --discovery
$gpu = 'results/discovery-audit/Gpu'
$app = "$gpu/bin/MatrixSearch.dll"
dotnet $app rank-discovery --walks 8192 --steps 128 --batch 2048 --rounds 24 --seed 9421 --out "$gpu/confirm"
foreach ($seed in 9422,9423) {
  dotnet $app rank-discovery --walks 8192 --steps 128 --batch 2048 --rounds 24 --seed $seed --out "$gpu/extra-$seed" --extra tools/Discovery/Sat/F3Six.txt
}
dotnet $app rank-polish "$gpu/polish" 128 80
dotnet $app rank-polish "$gpu/cross" 4 512 results/discovery-audit
dotnet run --project tools/Discovery/GpuCatalog -- results/discovery-audit/GpuCatalog 128 256
$env:DOTNET_PROCESSOR_COUNT = '2'
dotnet build tools/Discovery/Complex
$complex = 'tools/Discovery/Complex/bin/ComplexSearch.dll'
dotnet $complex results/discovery-audit/LongQR 1 98304 0 qr elite
dotnet $complex verify results/discovery-audit/LongQR
dotnet $app rank-polish "$gpu/long-cross" 4 512 results/discovery-audit LongQR
dotnet run --file tools/Discovery/Replay.cs
dotnet $app rank-discovery --binary-alt results/discovery-audit/Segre/binary.json --walks 65536 --steps 192 --out "$gpu/family"
dotnet run --file tools/Discovery/BinaryCertificates.cs
dotnet run --file tools/Discovery/BinaryCertificates.cs -- --verify
```

The binary family command uses the [Segre project](Segre/README.md) output. The first certificate command generates row subsets for the original and 47 transformed binary formulas. The verification command only reads the supplied subsets and recomputes the scalar sums. Run the [Segre pilot](Segre/README.md) on the existing pilot data or generate the same inputs with the seed 9421 command above and `--out "$gpu/pilot"`.

- [rank-discovery](../../src/RankDiscovery.cs) needs the upstream binary factors, the rank-seven control, the orbit seed, and the signed cut starts. The optional `--checkpoint` defaults to the completed five-day search. It reads signed ternary FullEntry arrays when available. The run log records whether it loaded the checkpoint. `--extra` accepts one 2,256-digit ternary start per line. The solver interprets digit 2 as −1 over other fields.
- The [warp walks](../../native/discovery.cu) use exact signed numerators with common leg denominator 1, 3 or 16, or residues modulo 2, 3, 5 or 7. The ternary variant rejects absolute values above one. Other rational walks reject absolute numerators above 127. Thus the integer and rational searches cover bounded subsets. Plus moves raise rank in the first half. The second half prioritizes merges. A warp searches for literal shared factors from 32 starting indices per step. A failed scan can miss projectively equivalent factors or other possible edges. The paired walk uses the fixed-point-free high-bit involution on the 56- and 64-product starts. Each ordinary move and its disjoint mate preserve that symmetry.
- Sandwich starts apply elementary GL₄ transformations to adjacent legs on the host. Meta batches restart from a sampled endpoint. A basis change preserves factor equalities, so these transformations alone cannot open a missing shared-factor edge. The binary feedback batch uses the least inconsistent endpoint from a sample of up to 48 novel high-ceiling states, with a fallback to the parent. [CPU elimination](../../src/RankBinary.cs) counts inconsistent dependent equations in fixed order. Zero is the exact first lifting condition. A smaller positive count depends on the basis and row order and gives no lift guarantee.
- Per-walk stats include flips, plus moves, merges and rejected moves. Merges count as flips. The harness checks all potential improvements and samples other endpoints for 4,096-coefficient evaluation. Equality keys ignore term order only. The binary control is included in the low-rank count. The result files contain no claim to count inequivalent algorithms.
- Slice tests use a CUDA elimination of the 256 × (r + 16) matrix of product columns and target slices. The test counts pivots in the final 16 columns. The CPU checker performs an independent reduced elimination, checks entrywise errors and solves the free leg at zero defect. The paired search compares entrywise selection with defect-first selection plus periodic re-encoding. These treatments compare complete policies. Their trajectories diverge after selection. The independent minima of defect and errors may belong to different candidates. The final integer score equals 32 times the number of wrong coefficients plus the defect. The reported kernel time includes both metrics.
- [rank-polish](../../src/RankDiscoveryPolish.cs) uses [CUDA FP64 L-BFGS](../../native/discovery_polish.cu) with five correction pairs and Armijo backtracking. With zero memory the direction is steepest descent. The program checks each loss on the CPU and compares the squared gradient norm on four lanes per batch. Groups 0–3 use checkpoint perturbations, small deletion perturbations, random starts and larger deletion perturbations. Lane zero retains the unperturbed control. With the optional audit directory and four lanes the rank-47 and rank-46 inputs are the saved checkpoint, the finite Laurent fit, the real QR fit and the real part of the complex QR fit. This requires the Border and Complex outputs. Timings for each group refer to the same full batch.
- [GpuCatalog](GpuCatalog/Program.cs) uses the CPU Catalog best orbit assignment per group and rank. Orthonormal parameter columns give an orthogonal projection of the gradient onto the template. Each batch contains a saved leader, perturbed leaders and random starts. The CPU validates every endpoint against all group generators and computes the full tensor error. The GPU test covers one layout per group and rank. The CPU catalog enumerates size partitions separately.
- For a focused run of the existing numerical solver, the standard production command `rank-gpu --rank both --rounds 4 --walks 64 --output <fresh-directory>` limits search to ranks 47 and 46 with no core floors. Use `rank-gpu --resume --rounds 2 --output <same-directory>` to extend it. These commands require the original native libraries from the root build. The benchmark commands above are separate bounded experiments and do not schedule background work.

