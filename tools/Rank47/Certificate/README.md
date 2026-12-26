# Exact replay of the rank-47 family

Run from this directory with .NET 10 on CPU. Pass one or more paths relative to the working directory or absolute paths.

```powershell
dotnet build -c Release -p:UseSharedCompilation=false -p:RestoreSources="$pwd" -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true -warnaserror:IDE0005
dotnet bin/Release/net10.0/Certificate.dll --self-test | Tee-Object results.txt
dotnet bin/Release/net10.0/Certificate.dll ../Remainder/joint.json | Tee-Object -Append results.txt
```

Exit code 0 means every input has the exact target limit. Code 1 means at least one input fails the limit equations. Code 2 indicates a usage or input error and takes precedence. The tool continues with subsequent files after an input error. Each report includes the SHA-256 of the bytes parsed. See [results.txt](results.txt) for the recorded run.

The verifier reads X, Y and W with 99 rows each, M and D with 27 each and S with 15. Each row must contain 16 finite binary64 numbers. It rejects duplicate properties and ignores additional fields such as V and remainder. JSON numbers round to binary64 once. The verifier decodes those bits and uses a common power-of-two denominator and BigInteger numerators for all arithmetic.

F sums outer products of consecutive triples of rows. The verifier expands the residual

```text
t^-2 F(X + tY + t^2 W) + t^-1 F(M + tD) + F(S) - T
```

at all 4096 coordinates. T has ones at (4i+j, 4j+k, 4k+i) for i,j,k from 0 through 3 and zeros elsewhere. The exact limit requires zero coefficients at powers -2, -1 and 0. Positive powers through 4 affect finite evaluations. At each sampled t the verifier evaluates the 47 products directly and checks every residual against the Laurent sum by integer equality.

Each row gives the exact nonzero count, approximate Frobenius norm and approximate maximum absolute entry. The following line gives the exact signed value at the reported zero-based maximum coordinate and the exact squared Frobenius norm. Decimal summaries can overflow or underflow for extreme inputs. All equality checks use integers.
