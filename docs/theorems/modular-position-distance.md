# At least four changed positions on one leg

**Archived computational exclusion.** Consider the saved 47-product populations at the following rounds over the individual parents' fields $\mathbb F_3$ or $\mathbb F_5$. Hold the factor coordinates fixed. A position is one matrix entry on one leg **across all 47 products**. No exact repair changes at most three positions on each of the three legs. At least one leg needs four or more positions.

| Round | Choices reaching nonlinear tests | Unresolved after both checks |
|---:|---:|---:|
| 27,355,690 | 1,174,671 | 0 |
| 27,715,801 | 1,014,263 | 0 |
| 28,373,683 | 1,012,583 | 0 |
| 28,669,696 | 2,228,112 | 0 |
| 28,981,082 | 744,623 | 0 |

## Certificate structure

Each parent has $\binom{16}{3}^3=175{,}616{,}000$ choices of three position sets. The sets can differ across legs. Smaller changes are covered by allowing released entries to keep their values.

1. Reject choices leaving a deficient contraction unchanged. Solve the linear equations at tensor entries where only one leg can vary.
2. For entries with two varying indices, relax the mixed products to independent variables. Inconsistency in this larger space excludes the original equations.
3. Enforce the shared monomials through degree three for survivors. Substitute forced values and exhaust remaining branches over the finite field. A branch cut short by a resource limit counts as unresolved.
4. The independent traversal reorders and rescales terms and rechecks support and row conditions. For the last snapshot, 389,743 bilinear rejections and 354,880 polynomial rejections account for every survivor.

The [campaign tables](../../Matrix-search-eliminations.md#at-least-four-changed-positions-on-one-leg) summarize the traversals. Repeating them requires the original private parents and solver records. This is independent of the [product-count barrier](modular-product-distance.md). Changing one position can affect all 47 products. The four-position case itself remains open under this test.
