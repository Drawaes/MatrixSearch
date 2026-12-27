# Two tight rank sums do not force the third

**Self-contained proof over any field.** There is a 64-product decomposition of $T_4$ whose sums of factor matrix ranks are $(64,64,65)$. This concerns the equality conditions in the [cross-flattening bound](../known-bounds-and-foundations.md).

Write $[A,B,C]=A\otimes B\otimes C$ and let $E_{ij}$ denote the matrix units, with indices starting at zero. In the schoolbook sum $\sum_{i,j,k}[E_{ij},E_{jk},E_{ki}]$, replace the three terms indexed by $(0,0,0),(1,0,0),(1,0,1)$ with

$$
\begin{aligned}
&[E_{00},E_{00},E_{00}+E_{01}+E_{11}]\\
+{} &[E_{10}-E_{00},E_{00},E_{01}+E_{11}]\\
+{} &[E_{10},E_{01}-E_{00},E_{11}].
\end{aligned}
$$

Expansion cancels the extra terms in pairs. All first and second factors have matrix rank one. The first replacement's third factor has a unit upper triangular $2\times2$ minor and two zero rows, hence rank two. Every other third factor has rank one.

The diagonal loop equations on a tight leg imply lower bounds on the other two ranks. The additional upper bounds used by the factored loop solver are part of that solver's parametrization.

## Independent check

The expansion above proves the identity symbolically. The example was also checked over $\mathbb Q$ by summing all 64 products at each of the 4,096 coordinates and computing the three rank sums by exact elimination. The public [loop check](../../tools/Rank47/Corrections/Loops.cs) concerns the separate 48-product saturated reference.
