# Laurent border diagnostic

Run from the repository root with .NET 10. The console app uses one computation thread, no GPU and no package dependencies.

```powershell
$env:DOTNET_PROCESSOR_COUNT = 2
dotnet run -c Release --project tools/Discovery/Border
dotnet run -c Release --project tools/Discovery/Border --no-build -- --verify
```

The first command reads the final rank-46 and rank-47 records and checkpoint in `results/rank-5d-20261213-1410/search` and the top records in `results/upgrade-{77,79..116}/restore/records`. It checks run IDs, payload digests, saved losses and final factors, runs controls and writes CSV files and two curves under `results/discovery-audit/Border`. The second command needs only the saved curves and `exact.csv`. It verifies both residues and recomputes the three recorded rational losses per projected curve.

## Model and checks

Each arc has a pole order p and coefficient arrays in increasing power order. Each row contains 48 values per product in A, B, C order. Evaluate all three leg polynomials at t and divide one leg per product by t^p. The app convolves them and checks all negative orders for zero, then checks the constant against the 4,096 entries of cyclic matrix multiplication. Errors are Frobenius norms. Loss is squared error. Relative error divides the norm by eight.

* Whole-record fits use the same product indices and fix B and C by projection onto the last training directions or by a pivot coordinate. Twice reorthogonalized least squares fits each factor. With R equal to the sum of product norms divided by eight, t = (R_final/R)^(1/max(1,p)). The records supply no true t. Holdouts use the final R but exclude final factors from regression. Anchored fits enforce the endpoint. Mixed fits round p times each product's training log-norm slope against log R and clamp to [0,p].
* Group fits select at least three products by absolute two-leg cosine to a shared reference. They share two constant legs and use zero-sum dyadic leading vectors on the third leg. Slopes restore the saved factors up to reciprocal scaling and rounding at t = 1. The projected variant refits all B vectors against the ordinary A,C products outside the triple and the common A,C center plus two derivative differences inside. Its endpoint can move. The finite comparison refits B on the original A,C span.
* Integer arithmetic treats binary64 coefficients as dyadic rationals. A failing coefficient needs one mismatched coordinate. A passing coefficient requires all coordinates. A separate integer evaluator checks finite losses directly and differentiates the cubic numerator at zero by an exact centered stencil. Only a pole-free sum has a finite limit.
* Controls use supplied t, pivot normalization and reconstruction on a known 1/16 grid. They test a regular limit, a finite-only solution, three-way simple and double poles, a broken residue, pure magnification and a four-product grouped limit. The real fits have no assumed reconstruction grid beyond the explicit zero-sum constraint.

## Output and scope

`snapshots.csv`, `terms.csv`, `growth.csv` and `group-path.csv` describe the observations. `fits.csv`, `predictions.csv`, `coefficients.csv` and `sweep.csv` cover the models. Stack error compares the concatenated product tensors relative to their observed norm. Mass sums individual coefficient norms. A mismatch index of −1 means exact agreement. Group indices and leg numbers start at zero. `products.csv` fits full tensor entries without preserving rank one and checks normalized minors in the first unfolding.

The fits assume stable term order and skip series with a same-index signed cosine below 0.8. They do not undo global basis changes. Higher orders extrapolate far outside the observed interval. These tests can reject specific curves. They cannot determine the border rank of matrix multiplication.
