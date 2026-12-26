# Integer degeneration for 4 × 4 multiplication

[exact.json](exact.json) gives a border rank upper bound of 47 over the rationals. Each three consecutive rows form a product of three row-major 4 × 4 legs. Let F sum those outer products. The checked identity is

    F(X + tY + t²W) + t F(M + tD) + t² F(S) = t² T mod t³.

T has ones at (4i+j, 4j+k, 4k+i) for i,j,k from 0 through 3 and zeros elsewhere. The three groups contain 33, 9 and 5 products. Dividing by t² gives the multiplication tensor in the limit. Higher coefficients may be nonzero.

## Geometry

In joint.json, X has 78 rank-one and 21 rank-two legs. Each mode has seven distinct column directions and seven distinct row directions among rank-one legs. The nine rank-one legs of S use the same directions. The 24 rank-one legs of M bring each count to eight. Rank detection uses a residual threshold of 1e-8 on unit legs and direction matching uses 1e-7 up to sign.

Number column directions in first occurrence order starting at zero. For mode k choose columns k+1, k+2 (mod 3), 4 and 6. Scale them so directions k and 5 have projective coordinates (-1,1,-1,0) and (0,0,-1,1). Transform each leg A to B_k⁻¹ A B_(k+1) with cyclic indices. This preserves T by cancellation on contracted indices.

Keep the signs of entries with magnitude at least 0.2 times the leg maximum and zero the rest. The largest discarded ratio is 0.122773 and the smallest retained ratio is 0.222916. This specialization changes projective coordinates. The integer check establishes the identity independently of the numerical fit.

Y varies one leg each in X products 18–20 and 24–26 (zero-based). Its 96-column system has rank 96 and the solution has nine nonzeros. The constant system for W and D has rank 1230 in 2016 columns. Sparse elimination gives 207 nonzeros with absolute values at most 3.

## Reproduce

Run from this directory with .NET 10. The verifier reads only exact.json and expands every coefficient through degree two using checked integers. The last command regenerates exact.json from ../Remainder/joint.json after verification.

```powershell
dotnet build -c Release -p:UseSharedCompilation=false -p:RestoreSources="$pwd" -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true -warnaserror:IDE0005
dotnet bin/Release/net10.0/Geometry.dll --verify
dotnet bin/Release/net10.0/Geometry.dll
```
