# Two-factor retention at length 47

**Archived computational exclusion in characteristic zero.** Fix the 48 weighted products in the two-factor archive. A product retains a pair if two of its three factors have the directions of the corresponding factors of a single reference product. The third factor, including the overall coefficient, is arbitrary. Different products may choose different pairs and reuse labels.

Any exact 47-product formula for $T_4$ must contain **at least two products outside this family**. The same statement holds after a simultaneous invertible change of variables preserving $T_4$, by applying its inverse. This is a restriction on reuse of the given reference.

## Certificate

Suppose 46 products retain pairs. Choose one label per retained pair. At least two reference labels are unused. For each choice of two omitted labels, let $L$ be the sum of the three allowed linear spaces at every remaining label. A completion requires

$$
T_4\in L+x\otimes y\otimes z .
$$

The archived checker uses forms $Y$ alternating in the first two arguments, with $Y(u,L)=0$ for every $u$. Substituting $u=x$ gives $Y(x,T_4)=Y(x,x,y,z)=0$, a linear condition on $x$. Rotating the roles of the three factors gives subspaces $X,Y',Z$ containing the allowed factors. A final functional vanishes on $L+X\otimes Y'\otimes Z$ and evaluates nontrivially on $T_4$.

Seventeen checked symmetries reduce all $\binom{48}{2}=1,128$ omitted pairs to 51 representatives. The proof data contain 845 alternating forms in 85 systems. The independent integer replay checks all 51 final exclusions.

## Local replay

The optional `Matrix-free-product-proof.zip` supplies the reference, basis, witnesses and checker. From its extracted directory run

```sh
dotnet run --file VerifyPairs.cs -- RankOrbitSeeds.json basis.json witness pairs zeros
```

The [two-free-product extension](../../Matrix-search-eliminations.md#allowing-two-unrestricted-products) covers only 128 of 17,296 triples of omitted labels. It gives no general three-product requirement.
