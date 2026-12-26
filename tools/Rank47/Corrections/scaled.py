"""Check the q=4 scaled starts and the next binary digit, entirely on CPU."""

from itertools import product

from exact import TARGET, add, check, constant, read
from lift import PAIR, example
from search import OUTPUT


def evaluate(model, groups, t):
    # Put each outer power on the first leg. Any carrier gives the same tensor.
    error = {key: -4 for key in TARGET}
    for offset, group in enumerate(groups):
        for r in range(0, len(model[group[0]]), 3):
            legs = [{}, {}, {}]
            for axis, leg in enumerate(legs):
                for degree, name in enumerate(group):
                    power = degree + (offset if axis == 0 else 0)
                    for i, p in model[name][r+axis].items():
                        value = constant(p)
                        check(int(value) == value, "Nonintegral coefficient")
                        add(leg, i, int(value) * t**power)
            a, b, c = legs
            for i, j, k in product(a, b, c):
                add(error, (i, j, k), a[i]*b[j]*c[k])
    return error


def immovable(model, key):
    # At even t each evaluated leg mod 2 is its initial vector or zero.
    # Even before assigning the outer weights, no product has two odd
    # entries at this coordinate, so every partial derivative is even.
    for name in "XMS":
        rows = model[name]
        for r in range(0, len(rows), 3):
            odd = sum(constant(rows[r+a].get(i, {})) % 2 for a, i in enumerate(key))
            check(odd < 2, f"Nonzero binary derivative at {key}")


def main():
    reduced = read(OUTPUT)
    lifted = example(reduced)
    witness = (2, 11, 4)
    immovable(reduced, witness)
    for pos in PAIR:
        immovable(lifted, pos)
    for t in (2, -2):
        a = evaluate(reduced, ("XYW", "MD", "S"), t)
        b = evaluate(lifted, ("XYWZH", "MDEF", "SUV"), t)
        counts = [[sum(v % m != 0 for v in row.values()) for m in (8, 16, 32)]
                  for row in (a, b)]
        check(counts == [[0, 24, 117], [0, 0, 132]], "Unexpected scaled residual")
        check(a[witness] % 16 == 8, "Missing obstruction modulo 16")
        check((b.get(PAIR[0], 0) - b.get(PAIR[1], 0)) % 32 == 16,
              "Missing obstruction modulo 32")
        print(f"t={t:+d}, errors mod 8,16,32: reduced {counts[0]}, lifted {counts[1]}")
    print("Neither scaled start admits the next digit with all lower bits fixed.")


if __name__ == "__main__":
    main()
