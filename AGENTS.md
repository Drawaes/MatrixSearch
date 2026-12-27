# AGENTS.md — Contributor and Agent Guidelines for MatrixSearch

MatrixSearch investigates exact bilinear algorithms for $4 \times 4$ matrix multiplication ($\langle 4, 4, 4 \rangle$) over $\mathbb{Q}$ in the open rank interval $40 \le R \le 47$, combining `.NET 11` C# symbolic algebra, CUDA search kernels, and OR-Tools CP-SAT workers.

---

## 1. Build, layout, and verification workflow (`.NET 11`)

- **SDK and language settings:** [`global.json`](global.json) pins `.NET 11.0.100`, and [`Directory.Build.props`](Directory.Build.props) sets `TargetFramework=net11.0`, `LangVersion=15`, `Configuration=Release` by default, and `AppendTargetFrameworkToOutputPath=false` (so managed outputs build directly into `bin/`, `tools/LiveSat/bin/win-x64/`, etc.).
- **Build everything (managed + LiveSat + CUDA libraries on Windows and Linux):**
  ```sh
  dotnet run --file Build.cs
  ```
- **Managed-only build (CPU-only / cross-platform / no CUDA toolchain required):**
  ```sh
  dotnet run --file Build.cs -- --managed-only
  ```
- **Linux CUDA container (x64 or arm64):** `docker build -t matrixsearch -f docker/linux-cuda.Dockerfile docker`, then run the commands above inside it with `--gpus all` as shown in the [build guide](docs/running.md#build-and-test).
- **Zero-warning code-style gate:** All C# edits in `src/` and `tools/` must build cleanly with **0 warnings and 0 errors** under `-p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true` (enforced automatically by `Build.cs`).
- **File-based `.NET 11` C# verifiers:** Run standalone and `#:project`-backed C# research apps directly from the repository root with `dotnet run --file <path>.cs`:
  ```sh
  dotnet run --file tools/CheckMath.cs
  dotnet run --file tools/Rank47/Corrections/Profiles.cs
  dotnet run --file tools/Rank47/Corrections/Loops.cs
  dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
  dotnet run --file tools/Rank47/Corrections/Span.cs
  dotnet run --file tools/Rank47/Corrections/Planes.cs
  dotnet run --file tools/Rank47/Corrections/Intrinsic.cs -- --degree 10
  dotnet run --file tools/Rank47/Corrections/Jets.cs -- --export tmp/RankAffine.json
  ```
- **Core proof and runtime regression checks:**
  ```sh
  dotnet run --project tools/Rank47/Certificate -- tools/Rank47/ExactBorder/border47.json tools/Rank47/Geometry/exact.json tools/Rank47/Corrections/reduced.json
  dotnet run --project tools/ChecksQuotient -- --allocation
  dotnet run --project tools/ChecksDefect -- --loops
  dotnet run --project tools/ChecksDefect -- --independent
  ```

---

## 2. Mathematical rigor and repository hygiene

1. **Exact 4,096-entry rational verification is mandatory for rank claims.** Every claimed rational rank-$R$ algorithm must pass exact arbitrary-precision integer or rational (`BigInteger` / `Rational`) verification across all $16 \times 16 \times 16 = 4,096$ coordinates of $\operatorname{tr}(XYZ)$.
2. **Keep mathematical categories strictly separate:**
   - **Border rank** ($\underline{R}_{\mathbb{Q}}(T_4) \le 47$, $P(t) \equiv t^2 T_4 \pmod{t^3}$ before division, hence $t^{-2}P(t) = T_4 + O(t)$) does **not** establish ordinary rank $R_{\mathbb{Q}}(T_4) \le 47$.
   - **Finite-field identities** ($\mathbb{F}_2$, $\mathbb{F}_p$) require a verified exact lift to $\mathbb{Q}$ before implying anything in characteristic zero.
   - **Partial monomial identities** (e.g., $61$ of $64$ monomials in [`fixtures/partial.json`](fixtures/partial.json)) and **floating-point stationary points** are research diagnostics, not rank upper bounds.
   - **Local or restricted-family exclusions** (fixed binary reductions mod $4$, fixed starting blocks $(X, M, S)$, fixed parent replacement bounds, or specific $G$-invariant orbit layouts) must always state their exact hypotheses and never be overstated as unrestricted lower bounds on $R_{\mathbb{Q}}(T_4)$.
3. **Do not commit campaign state or scratch outputs.** Keep checkpoints, SQLite archives, temporary exports, and local proof dumps inside git-ignored directories (`results/`, `output/`, `tmp/`). Never overwrite or mutate an active live campaign directory during isolated testing; work on a separate copy.

---

## 3. Keeping documentation and theorem files up to date (Mandatory)

This repository is public. Whenever you prove a mathematical result, port a Python script to `.NET 11` C#, or modify search behavior, **you must update the documentation in the same change or follow-up documentation commit**:

1. **Separate genuine original discoveries from previously published results:**
   - **Original theorems and certified discoveries (`docs/theorems/*.md`):** Every genuine mathematical theorem, exact construction, or exhaustive structural obstruction established in this repository—and not previously covered in published literature—must be documented in **its own dedicated Markdown file** under [`docs/theorems/`](docs/theorems/README.md), added to the catalog table in [`docs/theorems/README.md`](docs/theorems/README.md), and cross-linked from relevant overview pages. Each theorem file must include:
     - Precise hypotheses, field/ring of validity ($\mathbb{Q}$, $\overline{\mathbb{Q}}$, $\mathbb{Z}_{(p)}$, $\mathbb{F}_p$, or arbitrary $\mathbb{F}$), and explicit scope limitations.
     - Complete proof or exact certificate structure.
     - Reproducible `.NET 11` C# verification command(s) runnable on CPU from a fresh checkout whenever possible.
   - **Previously established theorems and external bounds (`docs/known-bounds-and-foundations.md`):** Existing theorems, classical algebraic identities, and external rank or border-rank bounds from the research literature belong in the combined reference [`docs/known-bounds-and-foundations.md`](docs/known-bounds-and-foundations.md) with a **direct link to the published paper, arXiv/preprint URL, or upstream verification repository**.
2. **Use GitHub-compatible LaTeX math formatting:**
   - Format mathematical expressions using [GitHub's native MathJax syntax](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions):
     - Inline math with single dollar signs `$...$` (no space immediately after opening `$` or before closing `$`; avoid adjacent alphanumeric characters touching `$`).
     - Display equations with `$$` fenced on their own lines and surrounded by blank lines:
       ```markdown
       $$
       T_4 = \sum_{r=1}^{R} U_r \otimes V_r \otimes W_r.
       $$
       ```
     - Escape literal currency dollar signs as `\$` outside code spans, and avoid raw HTML tags or non-standard TeX packages inside `$...$` / `$$...$$`.
3. **Keep `.NET 11` C# commands primary after Python-to-C# ports:**
   - Whenever a Python research, audit, or proof-replay script is ported to `.NET 11` C# (e.g., under `tools/Rank47/Corrections/*.cs` or `proofs/`), update [`README.md`](README.md), [`proofs/README.md`](proofs/README.md), [`docs/theorems/`](docs/theorems/README.md), [`tools/Rank47/README.md`](tools/Rank47/README.md), and [`tools/Rank47/Corrections/README.md`](tools/Rank47/Corrections/README.md) so command blocks lead with `dotnet run --file ...` (retaining Python scripts only as optional independent cross-checks where useful).
4. **Sync operational docs with code changes:**
   - Changes to engine shares, floors, batch sizes, CP-SAT wire protocols, loop/orbit solvers, or CLI flags must be reflected in [`docs/rank-search.md`](docs/rank-search.md), [`docs/running.md`](docs/running.md), and [`tools/Rank47/README.md`](tools/Rank47/README.md).
