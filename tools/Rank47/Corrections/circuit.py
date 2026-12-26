"""Exact two-parameter circuit in the fixed Geometry pivot frames."""

import json
from collections import Counter
from fractions import Fraction
from itertools import product

from exact import (HERE, Elimination, accumulate, add, check, columns, constant,
                   read, residual)
from lift import obstruction


class Laurent:
    """Sparse Laurent polynomials in P and Q. Return ordinary scalars for constants."""

    def __init__(self, terms):
        self.terms = terms

    @staticmethod
    def simplify(terms):
        if not terms or terms.keys() == {(0, 0)}:
            return terms.get((0, 0), 0)
        return Laurent(terms)

    def __eq__(self, other):
        return isinstance(other, Laurent) and self.terms == other.terms

    def __add__(self, other):
        result = self.terms.copy()
        if isinstance(other, Laurent):
            accumulate(result, 1, other.terms)
        else:
            add(result, (0, 0), other)
        return Laurent.simplify(result)

    __radd__ = __add__

    def __mul__(self, other):
        result = {}
        if isinstance(other, Laurent):
            for (i, j), v in self.terms.items():
                for (k, l), w in other.terms.items():
                    add(result, (i+k, j+l), v*w)
        else:
            accumulate(result, other, self.terms)
        return Laurent.simplify(result)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def inverse(self):
        # Division by P-Q, for instance, would lose the diagonal P=Q.
        check(len(self.terms) == 1, f"Exceptional locus at pivot {self.terms}")
        ((i, j), value), = self.terms.items()
        return Laurent({(-i, -j): Fraction(1, value)})


def triples(rows):
    """Compare multisets of individual simple tensors, allowing leg rescaling."""
    result = Counter()
    for r in range(0, len(rows), 3):
        a, b, c = rows[r:r+3]
        result[tuple((i, j, k, constant(a[i])*constant(b[j])*constant(c[k]))
                     for i, j, k in product(a, b, c))] += 1
    return result


def embed(rows):
    circuit = json.loads((HERE.parent / "Circuit" / "circuit.json").read_bytes())
    frames = []
    for mode, pivots in enumerate(circuit["pivots"]):
        frame = [rows[3*(term-6)+mode] for term in pivots]
        matrix = Elimination()
        for row in frame:
            matrix.insert({i: constant(p) for i, p in row.items()})
        check(len(matrix.pivots) == 11, "Dependent pivot vectors")
        frames.append(frame)
    result = [{} for _ in rows]
    for entry in circuit["entries"]:
        axis = entry["mode"]
        row = result[3*(entry["term"]-6)+axis]
        weight = Laurent.simplify({(entry["p"], entry["q"]): entry["sign"]})
        for i, p in frames[axis][entry["index"]].items():
            add(row, i, weight*constant(p))
    at_one = [{i: {(): v} for i, x in row.items()
               if (v := sum(x.terms.values()) if isinstance(x, Laurent) else x)}
              for row in result]
    check(at_one == rows, "The circuit does not specialize to Geometry")
    return [{i: {(): v} for i, v in row.items()} for row in result]


def family():
    model = read(HERE.parent / "Geometry" / "exact.json", cyclic=False)
    original = read()
    for name in "XMS":
        check(triples(model[name]) == triples(original[name]), f"Different starting {name}")
    model["X"] = embed(model["X"])
    # Keep M and S. Correct the existing Y rows first, then solve freely for W,D.
    for degree, bases, rows in ((1, model["X"], model["Y"]),
                                (2, model["X"] + model["M"], model["W"] + model["D"])):
        matrix = Elimination()
        for key, col in columns(bases):
            if degree == 2 or rows[key[0]]:
                matrix.insert(col, {key: 1})
        error = residual(model, [degree])[degree]
        rem, correction = matrix.reduce({k: constant(p) for k, p in error.items()})
        check(not rem, f"Inconsistent degree {degree}")
        for (r, j), value in correction.items():
            add(rows[r].setdefault(j, {}), (), value)
    check(not any(residual(model, range(3)).values()), "Invalid border family")
    check(constant(model["Y"][75][2]) == Laurent({(-1, 0): -1}) and
          constant(model["Y"][79][2]) == Laurent({(0, -1): -1}), "Unexpected first order")
    return model


if __name__ == "__main__":
    model = family()
    print("Geometry pivot frames: degrees 0, 1 and 2 hold for all nonzero P,Q.")
    obstruction(model, middle_row=17)
