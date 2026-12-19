# Saturated cuts and twisted Gram search

Run from `tools/Discovery/Symmetry` in PowerShell with the .NET 10 SDK. The console app uses one CPU search thread and no external packages. Each command writes to stdout. The filenames in comments match the saved runs in [the report](../../../results/discovery-audit/Symmetry/Report.md).

```powershell
$env:DOTNET_PROCESSOR_COUNT='2'
dotnet build -c Release -m:1
$exe='bin/Release/net10.0/Symmetry.exe'
& $exe core                                    # core.txt
& $exe cross                                   # cross.txt
& $exe collapse                                # collapse.txt
& $exe mod 20000 4                              # mod.csv
& $exe two7,full49,red49,gram49 1 0 42          # exact.csv
& $exe two7,full49,red49,gram49 4 700 42 0.02   # near.csv
& $exe two7,full49,red49,gram49 4 700 42 0.2    # noisy.csv
& $exe gram49,red49,full49 1 12000 42 0.02      # long.csv
& $exe gramA,gramB,gramNeg 16 1000 42           # gram.csv
& $exe gramA,gramB 8 10000 42                   # long-gram.csv
& $exe gramReal,gramIntra 8 10000 42            # extra.csv
& $exe gram49 8 120 42 0.2 0 lm                 # lm-control.csv
& $exe gramA,gramB,gramReal,gramIntra,gramNeg 8 120 42 0 0 lm  # lm.csv
& $exe full49 4 150 42 0.02 0 alt              # alt-control.csv
& $exe full0,full1,full4 4 150 42 0 0 alt      # alt.csv
foreach ($p in '0','0.02','0.2') {
    & $exe two6,red0,red4,full0,full1,full4 8 600 42 0 $p  # inverse-$p.csv
}
```

Real runs take comma-separated modes, start count, iteration cap, initial seed, optional Gaussian parameter noise σ, optional weight on −log|det| and optional method. Seeds increment by one. Use the penalty only on normalized cold inverse runs. The default solver uses L-BFGS with an Armijo line search. `lm` uses analytic derivatives and damped normal equations for Gram runs. `alt` alternates full inversions and leading singular projections and retains the lowest loss. Singular or unstable projections can stop early. `mod` takes trials and starts per field and partition. It accepts nonincreasing defect and skips singular intermediate row replacements.

The full cuts have 17 doubles (`full0`), one triple and 15 doubles (`full1`), or one quadruple and 14 doubles (`full4`). Singles fill 47 terms. `red0` and `red4` use four 16-dimensional sign sectors with selected stabilizers. `gramA` uses S=I, `gramReal` also imposes CW=0 on swapped terms, `gramB` uses split S with one external double pair, and `gramIntra` pairs doubles within their orbits. `gramNeg` reverses the short fixed orbit sign. Controls use Strassen and its square. `gram49` derives the monomial target and scales from the unperturbed split control, then checks the full tensor independently.

`initial` and `final` exclude penalties. `kInf` refers to the actual cut in the solver basis. `cutMax` checks the unprojected inverse. `gramGap` compares expanded and reduced squared residuals divided by one plus the expanded loss. Inapplicable metrics are zero. `tensorRel` is the relative Frobenius error after projection or Gram decoding. `gradGap` checks three central directional differences on the first start, scaled by one plus the absolute analytic derivative. The clock covers optimization including line searches, excluding initialization and final verification. For real noncontrols with loss below 1e−8 and tensor error below 1e−5 the app writes parameters to the assigned results directory. These require independent exact reconstruction. Modular zeroes require a direct coefficient check. The finite core tests cover only the specified orbit structures.
