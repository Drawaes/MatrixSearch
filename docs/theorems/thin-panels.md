# Independent normal and transposed panels cost at least 49 products

**Self-contained proof over $\mathbb Q$.** Partition the left input into four $2\times2$ blocks. A panel selects a scalar linear combination $M$ of those blocks and their transposes. It applies either $M$ or $M^T$ to each of $d$ vectors formed linearly from the right input. Outputs may be recombined linearly. Charge each panel for the full map on an arbitrary matrix and $d$ independent vectors. Products are not shared between calls.

Any such implementation of ordinary $4\times4$ multiplication costs at least **49** bilinear scalar products.

## Cost of a width-$d$ panel

Adapt [Shitov's single-orientation argument, Theorem 2](https://www.researchgate.net/publication/413758894_Determining_the_tensor_rank_of_2_2_m_matrix_multiplication_with_GPT-56_Sol) to mixed orientations. A panel of length $r$ has block diagonal output map $R(M)=WD(M)B$, where $D$ is diagonal with $r$ nonzero linear forms. We can assume $D(I)=I$ and $D_{11}=D(E_{11})$ invertible. Indeed replace $M$ by $PMQ$ with generic invertible rational $P,Q$, undoing those basis changes on each input and output according to orientation. Invertible matrices and rank-one matrices each span the matrix space, so the finitely many required nonvanishing conditions hold simultaneously on a nonempty open set. Absorb $D(I)$ into $W$.

Write $U_1,U_2$ for the first and second vector coordinates across all calls in this panel, each of dimension $d$. Write $R_{ij}=R(E_{ij})$ and $D_{ij}=D(E_{ij})$. Since $WB=I$, the subspace $J=D_{11}BU_2$ has dimension $d$ and lies in $\ker W$. For $v\in U_2$ put $f=R_{12}v$ and $g=R_{21}v$. Both lie in $U_1$, and the following two vectors lie in $\ker W$.

$$
k=D_{12}Bv-D_{11}Bf,\qquad h=D_{21}Bv-D_{11}Bg.
$$

Suppose both are in $J$, say $k=D_{11}Bu$ and $h=D_{11}Bw$ with $u,w\in U_2$. Commute the diagonal matrices in $D_{21}D_{12}Bv=D_{12}D_{21}Bv$, cancel $D_{11}$ and apply $W$. This yields $R_{21}(f+u)=R_{12}(g+w)$. The second-coordinate components are the normal and transposed projections of $v$. They have disjoint supports and sum to $v$, so equality forces $v=0$. Hence $v\mapsto([k],[h])$ injects $U_2$ into two copies of $\ker W/J$. Thus $d\le2(r-3d)$ and $r\ge\lceil7d/2\rceil$.

## Total width

Restrict every left block to a scalar multiple of $E_{11}$. Set the second row of each right-input band to zero and retain the first output row of each band. The restricted target is a $2\times2$ matrix acting on four independent vectors. The preceding bound gives a cost of at least 14. Each restricted panel can now be implemented with one product per vector, since both orientations use the same scalar multiple of $E_{11}$. Therefore $\sum d\ge14$ and $\sum\lceil7d/2\rceil\ge49$. Shared-product constructions remain open.

## Archived companion exclusions

A separate 46-product map computes two ordinary and two transposed columns. In its supplied rational coordinates a length-at-most-47 ordinary formula can retain at most **23 weighted products**, or at most **24 distinct three-factor directions** with arbitrary nonzero weights and at most 14 from either half. After arbitrary invertible changes of basis on the three tensor legs the weaker limit is 41 weighted terms. The difference tensor requires at least ten terms, while sharing $s$ terms leaves at most $46+47-2s$.

The [archived argument](../../Matrix-search-eliminations.md#normal-and-transposed-panels) uses [Jeserigk's two-column result](https://github.com/Justus42/matmul-rank-n2m). The fixed-coordinate check enumerates all $2^{23}$ subsets of a half. For the reweighting test, kernel restrictions reduce 25 directions to cases with 23 forced weights. A projected exterior rank of at least 146 exceeds the 144 allowed by the remaining 24 products.

The companion claims require `Gap.md`, `FixedTerms.md`, `Weights.md` and data from the optional `Matrix-thin-panels.zip`. Run the finite checks in its extracted directory.

```sh
dotnet run --file Weights.cs -- companion46.json
dotnet run --file VerifyPanel.cs -- companion46.json
dotnet run --file VerifyWeights.cs -- companion46.json
```
