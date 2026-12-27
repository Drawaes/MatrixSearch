# The 64 support strata of the border compatibility equations

**Reproducible computational certificate over $\mathbb Q$.** Use the [fixed leading blocks and first-order complement](border-rank-47-and-degree-four-obstruction.md) of the original certificate. We impose the coefficient equations through order two only. Dimensions here are dimensions in the chosen parameter chart.

## Statement

After eliminating $W,D$, the 114 first-order coordinates split into $u\in\mathbb Q^{15}$ and $v\in\mathbb Q^{99}$ with $A(u)v=0$. There are six effective pairs in three groups. Subscripts refer to the zero-based coordinates $x$ of the original complement.

| Group | First pair | Second pair |
|---|---|---|
| 1 | $(x_8,x_{77})$ | $(x_{41}-x_{69},x_{99})$ |
| 2 | $(x_{13},x_{71})$ | $(x_{33}-x_{72},x_{101})$ |
| 3 | $(x_{14},x_{74})$ | $(x_{35}-x_{75},x_{97})$ |

A pair is active when at least one entry is nonzero. For $b$ active pairs in $g$ occupied groups,

$$
\operatorname{rk} A(u)=2b+g,\qquad
\dim\{(u,v)\text{ in this stratum}\}=102-g.
$$

| Occupied groups | Masks | First-order dimension | Including the 786 homogeneous directions |
|---:|---:|---:|---:|
| 0 | 1 | 102 | 888 |
| 1 | 9 | 101 | 887 |
| 2 | 27 | 100 | 886 |
| 3 | 27 | 99 | 885 |

## Proof and replay

[The elimination](../../tools/Rank47/Corrections/first.py) reduces 36 residual coordinates to 24 independent bilinear equations. It checks the three common directions $e_{41}+e_{69},e_{33}+e_{72},e_{35}+e_{75}$ and the following block structure.

Each group has four equations multiplying one shared linear form in $v$ by an invertible linear transform of the four pair coordinates. An occupied group therefore contributes one constraint. Each active pair contributes two more through multiplication by a $2\times2$ matrix of linear forms in $v$. The two rows are independent for a nonzero pair because all 27 forms across the three groups are independent. This gives $2b+g$ constraints in total.

The three common coordinates and $2b$ active entries vary freely subject to the open nonvanishing conditions. The remaining fiber has dimension $99-(2b+g)$. Adding gives $102-g$. Each occupied group admits three choices of active pairs, giving $\binom{3}{g}3^g$ masks. Each compatible point admits the 786-dimensional affine space of second-order solutions. The count describes support strata, without asserting that they are irreducible components.

From the repository root, run the symbolic check with standard-library Python.

```sh
cd tools/Rank47
python -B Corrections/first.py
```

The check also substitutes the full 888-parameter family and verifies every coefficient through order two. It gives no ordinary rank bound.
