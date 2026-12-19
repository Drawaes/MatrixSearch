# CPU schedule search for 4×4 multiplication

Run from the repository root with .NET 10. The project embeds `src/RankCore.json` and has no package dependencies. Choose empty output directories. The default benchmark takes about four minutes on a Ryzen 9 9950X with two workers.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '2'
$project = 'tools/Discovery/Learning/Learning.csproj'
dotnet build $project -c Release -p:UseSharedCompilation=false -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
$app = 'tools/Discovery/Learning/bin/Release/net10.0/Learning.dll'
dotnet $app control
dotnet $app results/discovery-audit/Learning/repro 5
dotnet $app cycle results/discovery-audit/Learning/repro results/discovery-audit/Learning/cycle-repro
dotnet $app replay results/discovery-audit/Learning/repro/residual-held.jsonl 4704522 results/discovery-audit/Learning/replay-repro
```

The optional fold count defaults to 5. One fold runs a shorter check. Seed 4704522 requires five folds. Replay applies the recorded actions, checks the 30- and 300-sweep results, then continues all five methods with and without ridge regularization.

The optional `cycle` command reuses the training records. It runs each held-out policy ten times in sequence. The Q policy observes current factors at every decision and restarts its phase index each cycle. The first cycle must match the original actions and error. In the cycle output, `Polished` contains the tenth cycle result and the 300-sweep rows use that result. Training counts and times refer to the original search.

## Episodes and scores

Each episode fits all three 16-dimensional factor matrices at rank 47 or 46. The tensor represents `tr(ABZ)` in row-major order. Starts use dense uniform noise or shuffled subsets of Strassen squared and the expanded rational 48-product fixture with uniform noise of amplitude 0.025. Every product can move. Fold `f` uses base seed `100000*rank + 1000*f`, training offsets 0–8, held-out offsets 500–523 and search offset 900. Each family supplies one third of each split.

Each action runs five FP64 alternating least squares sweeps. The mode solve adds proximal weight times the old factor to the right side and proximal weight plus ridge plus 1e-9 to the Gram diagonal. The solver relaxes each update by omega and equalizes the three leg norms after each sweep. `Solver.cs` defines the eight actions in digit order. Six actions give 30 sweeps. Held-out episodes continue with 270 common sweeps at omega 1.5.

The relative error E is the Frobenius residual divided by 8. R is the sum of rank-one term norms divided by 8. Each search minimizes a geometric mean of E or, in a separate run, E times sqrt(max(1,R/24)). The latter applies a soft penalty. Both objectives use the same starts.

- Static tuning enumerates 128 constant settings, including the eight actions.
- Random samples 128 uniform schedules. Evolution shares its first 16 schedules, then uses tournaments, one-point crossover, mandatory mutation and elitist replacement.
- UCT expands one schedule prefix, samples a uniform suffix and backs up negative mean log score with exploration coefficient 0.04.
- Tabular Q-learning uses phase, error bin and a norm split at 32. Each trajectory supplies six log-score reductions for reverse-order updates with discount 1. Exploration falls from 0.45 to 0.05 after trying unseen actions. Held-out choices use frozen greedy values with plain ALS for unseen states.

Each method uses 128 passes over nine training starts per rank and fold. Open-loop methods retain the lowest training score. Q-learning retains the final table. Training JSONL contains schedules, batch scores, UCT visits and Q tables. Held-out JSONL contains every paired result. CSV ratios below one favor the named method over the baseline.

## Verification and limits

The controls check known rank-48 and rank-49 formulas, damaged copies and recovery from a noisy rank-49 start. Every training endpoint and both held-out endpoints undergo dyadic rounding at denominators 1, 2, 4, 8 and 16 after normalizing the first two legs by their maxima. Every exact match must satisfy all 4,096 checked integer equations and an independent BigInteger matrix-unit multiplication test before saving. A scalar reconstruction checks every held-out error.

Normal equations can lose precision at high norms. Rounding covers a limited grid and leaves basis changes unresolved. The searches optimize short continuous trajectories. They do not establish a rank bound or train a neural policy over individual products. Floating-point trajectories can vary across runtime and hardware.
