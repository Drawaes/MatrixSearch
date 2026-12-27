# Infinitesimal rigidity of the three leading spaces in the fixed circuit chart

**Reproducible computational certificate over $\mathbb Q$.** At both the [original](../../tools/Rank47/ExactBorder/border47.json) and [reduced](../../tools/Rank47/Corrections/reduced.json) border points, the coupled Jacobian has rank **3,234**. The image of its kernel on the three leading spaces has dimension **39** and consists entirely of motions induced by the stabilizer of $T_4$.

## Hypotheses and calculation

Keep the internal 33-product configuration $X$ fixed in a moving frame. Write $F$ for the sum of simple tensors, $J(A,B)$ for the linear coefficient of $F(A+sB)$, and $Q(A,B)$ for its quadratic coefficient. Vary the three frames by $I+L_a$ and impose

$$
\begin{aligned}
J(X,Y)+F(M)&=0,\\
J(X,W)+Q(X,Y)+J(M,D)+F(S)&=
\bigotimes_{a=0}^2 (I+L_a)\,T_4 .
\end{aligned}
$$

[The exact solver](../../tools/Rank47/Corrections/coupled.py) linearizes at $L_a=0$ with 1,584 entries of $Y$, 432 of $M$, 2,016 of $(W,D)$, 240 of $S$ and 768 frame entries. For each leg let $V_a$ be the 11-dimensional span of the leading factors. The map to the tangent of the Grassmannian restricts $L_a$ to $V_a$ and projects modulo $V_a$.

First eliminate the frame action on $T_4$ alone. Project its kernel by this map and row-reduce to get the 39-dimensional stabilizer image. These directions solve the full linear system with all other variations zero. Next insert the frame columns into the full system after the factor columns. Each new dependency gives a frame motion admitting a compensating factor change. Reducing its projection against the stabilizer image adds zero dimensions at either point. Dependencies among the factor columns alone have zero frame motion.

This is a first-order result in a fixed-$X$ chart. Internal circuit changes, higher-order motion and solutions on other components remain open.

## Replay

Run from the repository root with standard-library Python. The coupled option also runs one finite refit as a control. Only the linearization enters this result.

```sh
cd tools/Rank47
python -B Corrections/deform.py --coupled 1 --original
python -B Corrections/deform.py --coupled 1
```

Both runs should print `rank=3234 stabilizer_motion=39 independent_motion=0`. See also the [support strata with fixed frames](border-compatibility-strata.md).
