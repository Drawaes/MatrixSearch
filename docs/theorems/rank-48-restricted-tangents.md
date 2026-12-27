# Restricted tangent spaces of the two rank-48 blocks

**Exact computational audit over $\mathbb Q$.** At the [reference decomposition](../../fixtures/rank48.json), one block consists of the 32 products with factor matrix ranks $(1,1,1)$ and the other consists of the 16 with ranks $(2,2,2)$. Each summand is a simple tensor in both cases. At the separate [Sixteenths seed](../../src/RankOrbitSeeds.json) the same rank profiles identify the two orbits of the stored projective group of order 32. We check both inputs directly.

## Statement

Fix the products outside a block $S$ **entry by entry**. Let $J_S$ be the Jacobian of the sum of products in $S$, and let $\mathfrak g_S$ be the subspace of the full 141-dimensional gauge tangent space supported inside $S$. Use the [first-order coplanarity map](rank-48-moduli-and-coplanarity-kernel.md#3-first-order-coplanarity) $\Phi$ on the 16 triples of first-leg vectors at the point under test.

| Moving products | Columns | Rank of $J_S$ | Gauge dimension | Intrinsic dimension | Rank of $\Phi$ | Quadratic pairs solved inside $S$ |
|---|---:|---:|---:|---:|---:|---:|
| 32 with rank-one factors | 1,536 | 1,471 | 64 | 1 | 1 | 1 of 1 |
| 16 with rank-two factors | 768 | 732 | 32 | 4 | 4 | 10 of 10 |

At each input the two images under $\Phi$ have combined rank five. At the reference this is the full image by [Theorem 4](rank-48-moduli-and-coplanarity-kernel.md#3-first-order-coplanarity). Each block admits all second-order corrections to its own intrinsic tangent directions with the complement frozen.

## Certificate

1. Reconstruct the target over $\mathbb Q$ at all 4,096 entries. Compute all three matrix ranks per product. For the signed seed also check group closure modulo signs, orbit membership, sizes and representative ranks. The action preserves matrix ranks.
2. Form $J_S$ with all $48$ scalar columns per moving product. Project the full gauge generators onto the complement of $S$. Subtract the projected rank from 141 to get $\dim\mathfrak g_S$. In each case this equals the dimension of the independent within-product rescalings.
3. Compute $48\lvert S\rvert-\operatorname{rk}J_S-\dim\mathfrak g_S$. Check that $\Phi$ kills gauge and compute its image on every dependency of $J_S$. The image dimension equals the intrinsic dimension in both rows, so independent images select a quotient basis. Reducing the two sets of images together gives rank five.
4. Let $B_{ij}$ be the coefficient of $s_i s_j$ in the tensor sum at the base point plus $\sum s_i d_i$ for those basis vectors. For every $i\le j$, solve $J_S z_{ij}=-B_{ij}$ by rational elimination and substitute the solution back into every coefficient. Cross terms between the two blocks vanish since the tensor sum is additive across disjoint products.

These are first- and second-order results. Higher-order compatibility, rational parametrization and a rank reduction all require further work.

## Verification scope

The public commands below check the full tangent quotient and the signed orbit structure. The restricted calculation in the table was performed separately by the procedure above. There is no dedicated replay for those rows in the checkout.

```sh
dotnet run --file tools/Rank47/Corrections/Span.cs
dotnet run --file tools/Rank47/Corrections/Loops.cs
```

**Caution.** The final `32-product H32 sub-tensor` line from [Span.cs](../../tools/Rank47/Corrections/Research/CurveAnalysis.cs) uses the union of the supports of three tangent vectors. That set contains 16 products of each rank profile. Its printed intrinsic dimension five is a result for the mixed set. The preceding full-space calculation of $\operatorname{rk}\Phi=5$ is independent of this selection.

For an independent check, use the factor coordinates in [the reference](../../fixtures/rank48.json) with zero-based slots 0–31 and 32–47 respectively. Use the three matrix ranks to identify the two blocks in [the signed seed](../../src/RankOrbitSeeds.json) after dividing its `Sixteenths` entries by 16. The [Jacobian construction](../../tools/Rank47/Corrections/Research/Deformations.cs) indexes an entry by $768a+16t+h$ for mode $a$, slot $t$ and coordinate $h$. For each block take all such columns with $t$ in that block before doing any elimination. Use the gauge projection and quadratic tests above on those columns only.
