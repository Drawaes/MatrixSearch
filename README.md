# ![MatrixSearch — Computational discovery of matrix multiplication algorithms](docs/social-preview.png)

**How many multiplications does it take to multiply two 4×4 matrices?**

The conventional algorithm uses **64**. Two levels of Strassen’s algorithm use **49**. Exact formulas using **48** are known. Can we do better?

MatrixSearch combines GPU search, finite-field algebra and symbolic computation to find exact algorithms using **40–47 bilinear products** over the rationals. Each product multiplies one linear form in the first matrix by one in the second. The count excludes additions and multiplication by fixed constants.

[Verify the results](#verify-on-cpu) · [Original theorems](docs/theorems/README.md) · [Known bounds](docs/known-bounds-and-foundations.md) · [Search architecture](docs/rank-search.md) · [Proofs and verifiers](proofs/) · [Research log](docs/research-log.md)

The banner shows a two-dimensional slice through three 47-product formulas. Higher points have smaller error. The bright paths follow descent on this slice. Download the [interactive plot](docs/landscape.html) and open it in a browser to rotate the surface and inspect each formula. The [calculation](tools/Rank47/Landscape.cs) uses all 4,096 coefficients.

## Results

| Question | Result in this repository |
|---|---|
| Can 48 products compute every output exactly? | **Yes.** The [one-parameter family](proofs/Family48/Family.md) works for every nonzero rational parameter. |
| Can 47 products recover the answer in a limit? | **Yes.** Two [integer certificates](tools/Rank47/README.md#proof) establish border rank at most 47. |
| Can 47 or fewer products compute every output exactly? | **Open here.** The [exclusions](Matrix-search-eliminations.md) apply to specific families of formulas. |

The distinction is in the higher powers of a parameter. In the border construction, the 47 products sum to a polynomial whose first nonzero coefficient is the desired matrix product. Evaluating it at a fixed nonzero parameter leaves extra terms. The [correction search](tools/Rank47/Corrections/README.md) eliminated degrees five and six and proved that at least 24 degree-three entries survive for the fixed starting factors.

The [five-day GPU campaign](docs/research-log.md#five-day-gpu-campaign) recorded **22.3 billion starts**, including restarts and controls. Subsequent searches produced [four integer formulas](tools/Rank47/README.md#what-the-three-error-candidates-compute) that recover 61 of the 64 required monomials with 47 products. Exact verification checks all 4,096 tensor coefficients.

## Verify on CPU

Run from the repository root with the [.NET 11 SDK](global.json). The checks below work without CUDA, submodules or campaign files.

### Border rank at most 47

```sh
dotnet run --project tools/Rank47/Certificate -- tools/Rank47/ExactBorder/border47.json tools/Rank47/Geometry/exact.json tools/Rank47/Corrections/reduced.json
```

The [verifier](tools/Rank47/Certificate/README.md) expands each certificate using arbitrary-precision integers and checks the coefficients. See the [derivation and controls](tools/Rank47/README.md) for the precise identities.

### Exact 48-product family

Reconstruct the [family](proofs/Family48/Family.md) and check the symbolic identity from the repository root.

```sh
cd proofs/Family48
dotnet run --file PencilFamily.cs -- Reference.json Rebuilt.json
dotnet run --file ConfirmFamily.cs -- Rebuilt.json Reference.json
cd ../..
```

## Run the search

```sh
git clone --recurse-submodules https://github.com/benaadams/MatrixSearch.git
cd MatrixSearch
dotnet run --file Build.cs
```

The [build app](Build.cs) compiles the managed search and research tools with .NET 11. On Windows and Linux it also builds the SAT worker and CUDA libraries, using Visual Studio C++ or the system GCC with CUDA 13.4. The GPU architecture is read from the driver, with `sm_120` as the fallback, and a [Dockerfile](docker/linux-cuda.Dockerfile) provides the Linux toolchain for x64 and arm64. Append `-- --managed-only` to skip CUDA. See the [build and run guide](docs/running.md) for prerequisites and a short test, or the [live portfolio](docs/rank-search.md#live-portfolio) for long runs and recovery.

For the managed development build and CPU tests, run these commands at the repository root.

```sh
dotnet run --file Build.cs -- --managed-only
dotnet test tests/MatrixSearch.Tests -c Release
```

The [development guide](docs/running.md#managed-checks-and-benchmarks) covers the full solution, the solver checks and the CPU benchmarks.

The repository includes [reference formulas](fixtures/), [proofs and verifiers](proofs/) and selected replay cases. Campaign databases, checkpoints and generated reports stay local under `results/`, `output/` and `tmp/`. The [research log](docs/research-log.md) records the outcomes and limitations of the runs.

## Further reading

- [Original theorems and certified discoveries](docs/theorems/README.md)
- [Known bounds and mathematical foundations](docs/known-bounds-and-foundations.md)
- [Research findings and exclusions](Matrix-search-eliminations.md)
- [Rank-47 certificates, finite-field searches and open questions](tools/Rank47/README.md)
- [Discovery experiments](tools/Discovery/README.md)
- [Related experiments](docs/running.md#related-experiments) and [sources](docs/running.md#sources)

## License

You can use the original MatrixSearch code under either the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option. The SPDX expression is `MIT OR Apache-2.0`. Third-party dependencies and [upstream repositories](docs/running.md#sources) retain their own licenses.
