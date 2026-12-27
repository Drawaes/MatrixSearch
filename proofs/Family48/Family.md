# An exact 48-product family for 4×4 multiplication

Choose any nonzero rational number b. The 48 products in PencilFamily.json compute ordinary 4×4 matrix multiplication exactly. The family includes infinitely many inequivalent choices under the usual simultaneous changes of matrix bases, cyclic rotations, transpose with reversal, permutation of products and rescaling within products.

The product count matches the campaign reference. The formula is a change of basis of the campaign’s Laurent family at the same parameter. We make no claim of priority, a 47-product formula, optimality or a faster wall-clock implementation. The [rational 48-product construction by Dumas, Pernet and Sedoglavic](https://arxiv.org/abs/2506.13242) gives context for this benchmark. Reference.json contains the campaign coefficients.

## Use

Run with a .NET 11 SDK in the extracted directory.

    dotnet run --file Multiply.cs -c Release -- PencilFamily.json 2 1
    dotnet run --file Multiply.cs -c Release -- PencilFamily.json -3 5 left.json right.json

The first command checks 256 pairs of integer matrices at b=2. The second uses b=−3/5. Each input file contains a flat JSON array of 16 integers in row-major order. The program prints the product as a flat array and uses arbitrary-precision integer arithmetic. Parameter-dependent constant operations and exact divisions add work beyond the 48 multiplications between the two input-dependent linear forms.

## Coefficients

For each product and each of its 48 entries set vᵢ = Coefficients[i] × b^Powers[i]. Interpret consecutive groups of 16 entries as row-major 4×4 matrices A, B, C. Use entrywise dot products to compute

    X Y = (1/1024) Σ 〈A,X〉 〈B,Y〉 Cᵀ.

The 1024 divisor applies once to the entire sum. This expression also works over fields of odd characteristic when b is invertible. The formula uses b,1,1/b and dyadic constants. The integer program clears the denominators of all three factors before multiplying.

## Exact checks

    dotnet run --file PencilFamily.cs -c Release -- Reference.json Rebuilt.json
    dotnet run --file ConfirmFamily.cs -c Release -- Rebuilt.json Reference.json

The generator constructs the first 32 terms using the four-term groups described in Directions.md at a=1. The remaining 16 directions on B are fixed. The coefficients in the tail specify two more factors and a weight for each of those directions. To find these coefficients, contract B against functionals supported on w of the 16 terms. When the residual matrix has rank w, all active first factors belong to its column space and all active third factors belong to its row space. Intersections of those spaces in tests modulo 101 gave one line on each side per term. Interpolating candidate monomials gave the displayed tail. The proof of correctness is independent of those finite-field choices.

PencilFamily.cs sums coefficients of each power of b separately for all 4,096 entries of the multiplication tensor. ConfirmFamily.cs independently multiplies all 256 input basis pairs at seven distinct parameter values. Clearing denominators by multiplying by b³ gives polynomials of degree at most six. Seven evaluations therefore suffice. Deleting a term or corrupting a coefficient fails the second test.

## Equivalence to the campaign family

    dotnet run --file Conjugacy.cs -c Release -- Laurent.json PencilFamily.json

Laurent.json specifies each entry as (Minus/b + Center + b × Plus)/4 in the order used in RankLaurent.cs. At each of the three interfaces let G₀,G₁,G₂ be the matrices in Conjugacy.cs. Each is invertible for b ≠ 0. The first two are constant, and the determinant of G₂ is a nonzero constant times b³. For each product, replace the factor M on list i by Gᵢ M Gᵢ₊₁⁻¹, with indices modulo three. The checker multiplies through by Gᵢ₊₁ to avoid matrix inversion and compares each full weighted product to the corresponding one in PencilFamily.json after cyclic rotation. Multiplying all three factors by b clears negative powers. The entries of the resulting tensor products have degree at most seven because each factor has degree at most two and only one transformation matrix depends on b. Eight matching values prove the identities. Thus the two files give the same family in different coordinates.

## Inequivalence between parameters

At each interface, take the projective rows vᵀ from the rank-one factors u vᵀ on one list and projective columns w from the rank-one factors w zᵀ on the next. For two rows and two columns, collect each ratio

    (v₁ᵀw₁)(v₂ᵀw₂) / ((v₁ᵀw₂)(v₂ᵀw₁))

with all four entries nonzero. Simultaneous changes of basis cancel at the interface. Rescaling the lines cancels as well. Taking all ordered choices across the three interfaces accounts for permutation and transpose with reversal. The checker computes this invariant directly from each coefficient array.

For the reference the values are just 1 and −1. For the family, the C-to-A interface contains the rows and columns of the pairings in Directions.md. Use the first four p rows, indices 0 and 2, and the last four q columns, indices 1 and 3 within that block. The submatrix is [[1,1],[−1,b]], so the ratio is −b. This also follows immediately from the first 32 terms in PencilFamily.cs. Each equivalence class can realize only finitely many ratios. Since b varies over all nonzero rationals, there are infinitely many equivalence classes. In particular b=2 differs from the reference, and b=3 differs from both the reference and b=2. Equal lists of ratios alone would not establish equivalence.

The family keeps one complete list of 48 directions up to the coordinate change and cyclic rotation. The exclusion in Directions.md therefore limits how far one can compress it while retaining many directions on that list. A fresh parameter also need not be fresh modulo a small prime. For example 2 and −1 are identical modulo three.
