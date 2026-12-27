# At least 13 changed products for three modular snapshots

**Archived computational exclusion.** Fix one of the 24 saved 47-product parents in each of rounds 27,355,690, 27,715,801 and 28,373,683. Work in that parent's coordinates over its own field, $\mathbb F_3$ or $\mathbb F_5$. An exact completion must change **at least 13 weighted products**, allowing arbitrary replacements of the released products. Snapshots may share parents.

## Certificate structure

For each cyclic orientation let $U$ be the span of the parent's 47 paired factors and the 16 target slices on that pair of legs. The [paired-span enumeration](../../Matrix-search-eliminations.md#replacing-every-product-inside-a-fixed-space-of-paired-factors) and the archived one-direction tests exclude exact formulas with at most one new independent paired direction modulo $U$.

Release $k$ products and let $S$ be the target minus the retained terms. Its slices lie in $U$. Write $A$ for the matrix of replacement first factors and $P$ for the matrix of replacement pairs projected modulo $U$. Then

$$
AP^T=0,\qquad \operatorname{rk}P\ge2,\qquad \operatorname{rk}A\le k-2.
$$

Thus every ordinary unfolding of $S$ has rank at most $k-2$. For $k=12$ that limit is 10. A projected exterior flattening with three or five coordinates has rank at most $12\binom{2}{1}=24$ or $12\binom{4}{2}=72$, respectively, since each simple term contributes at most the indicated binomial coefficient.

Two traversals closed all twelve-slot choices for each snapshot. For example, at round 27,715,801 the final tests in the first traversal rejected $301{,}128+1{,}639{,}041+4{,}387=1{,}944{,}556$ sets. Releasing twelve slots includes all smaller repairs by putting some products back unchanged.

## Evidence and limits

The [archived traversal summary](../../Matrix-search-eliminations.md#at-least-13-changed-products) records the zero-open-case counts. The parent data, paired-span witnesses and exhaustive traversals are outside the public checkout. The proof depends on those computations. It gives no bound for another parent, another field or a changed basis. See the separate [coordinate distance](modular-position-distance.md).
