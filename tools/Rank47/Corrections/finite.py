"""Optional CPU least-squares probe. A small residual is not a certificate."""

import argparse
from itertools import product

import numpy as np

from exact import TARGET, check, constant, orbit, read, reps, system
from first import compatible
from search import OUTPUT


def factors(rows):
    return np.array([[constant(row.get(i, {})) for i in range(16)] for row in rows],
                    dtype=float).reshape(-1, 3, 16)


def tensor(rows):
    return np.einsum("ri,rj,rk->ijk", *rows.transpose(1, 0, 2), optimize=True)


def objective(model, independent=False, first_order=False, expanded=False):
    first_order |= expanded
    independent |= first_order
    select = (lambda rows: rows) if independent else reps
    bases = select(model["X"] + model["M"])
    x = factors(bases)
    y = factors(select(model["Y"]))
    leading = len(y)
    start = factors(select(model["W"] + model["D"]))
    matrix, kernel = system(bases, cyclic=not independent)
    check(len(kernel) == (786 if independent else 262), "Unexpected kernel dimension")
    directions = np.zeros((len(kernel), len(bases), 16))
    for n, direction in enumerate(kernel):
        for (r, i), v in direction.items():
            directions[n, r, i] = v
    nonzeros = [(n, r, i, directions[n, r, i]) for n, r, i in zip(*directions.nonzero())]
    active, changes = compatible(model, matrix, kernel, expanded) if first_order else ([], {})
    size = len(kernel) + len(active)
    # Y/t has the same multiplier as W at fixed nonzero t.
    y_terms = [(len(kernel)+n, r, i, float(c)) for n, direction in enumerate(active)
               for (r, i), c in direction.items()]
    linear, quadratic = [], []
    for m, correction in changes.items():
        indices = tuple(len(kernel)+n for n in m)
        for (r, i), c in correction.items():
            (linear if len(m) == 1 else quadratic).append((*indices, r, i, float(c)))
    target = -tensor(factors(model["S"]))
    for pos in TARGET:
        target[pos] += 1

    if not independent:
        # Keep one equation per orbit, retaining the full Frobenius norm.
        i, j, k = np.array([p for p in product(range(16), repeat=3) if p == min(orbit(p))]).T
        scale = np.where((i == j) & (j == k), 1., np.sqrt(3.))

    def evaluate(z, t, derivative=False):
        slopes = start + (z[:len(kernel)] @ directions.reshape(len(kernel), -1)).reshape(start.shape)
        if first_order:
            flat = slopes.reshape(-1, 16)
            for n, r, index, c in y_terms:
                flat[r, index] += z[n]*c/t
            for n, r, index, c in linear:
                flat[r, index] += z[n]*c
            for n, m, r, index, c in quadratic:
                flat[r, index] += z[n]*z[m]*c
        legs = x.copy()
        legs[:leading] += t*y + t*t*slopes[:leading]
        legs[leading:] += t*slopes[leading:]
        value = tensor(legs[:leading]) / (t*t) + tensor(legs[leading:]) / t
        if independent:
            residual = (value - target).ravel()
        else:
            residual = (value[i, j, k] + value[j, k, i] + value[k, i, j] - target[i, j, k]) * scale
        if not derivative:
            return residual

        # The outer powers cancel the factors t² and t on differentiated legs.
        pairs = (legs[:, [1, 2, 0], :, None] * legs[:, [2, 0, 1], None, :]).reshape(-1, 256)
        if independent:
            # Place the differentiated leg in its own mode without symmetrizing.
            jac = np.zeros((size, 16, 16, 16))
            views = (jac, jac.transpose(0, 2, 3, 1), jac.transpose(0, 3, 1, 2))
            pairs = pairs.reshape(-1, 16, 16)
            for n, row, index, weight in nonzeros + linear:
                views[row % 3][n, index] += weight * pairs[row]
            for n, row, index, c in y_terms:
                views[row % 3][n, index] += (c/t) * pairs[row]
            for n, m, row, index, c in quadratic:
                views[row % 3][n, index] += (z[m]*c) * pairs[row]
                views[row % 3][m, index] += (z[n]*c) * pairs[row]
            return residual, jac.reshape(size, -1)
        jac = np.zeros((len(kernel), 16, 256))
        for n, row, index, weight in nonzeros:
            jac[n, index] += weight * pairs[row]
        jac = jac.reshape(len(kernel), 16, 16, 16)
        return residual, (jac[:, i, j, k] + jac[:, j, k, i] + jac[:, k, i, j]) * scale

    return evaluate, size


def fit(evaluate, size, t, initial=None, iterations=250):
    z = np.zeros(size) if initial is None else initial.copy()
    damping = 1e-3
    for _ in range(iterations):
        residual, jac = evaluate(z, t, True)
        gram, gradient = jac @ jac.T, jac @ residual
        loss = residual @ residual
        if loss < 1e-20 or np.linalg.norm(gradient) < 1e-12:
            break
        while damping < 1e10:
            step = np.linalg.solve(gram + damping*np.eye(size), -gradient)
            trial = evaluate(z + step, t)
            predicted = step @ (damping*step - gradient)
            if predicted > 0 and trial @ trial < loss:
                gain = (loss - trial @ trial) / predicted
                z += step
                damping = max(1e-11, damping * (0.4 if gain > 0.7 else 2 if gain < 0.25 else 1))
                break
            damping *= 5
        else:
            break
    return z, np.linalg.norm(evaluate(z, t))


def check_jacobian(evaluate, size):
    # Cancel h² and h⁴ in the central difference for a polynomial of degree <= 6.
    rng = np.random.default_rng(47)
    direction = rng.normal(size=size)
    point = rng.normal(0, 0.1, size)
    _, jac = evaluate(point, 0.5, True)

    def central(h):
        return (evaluate(point+h*direction, 0.5) - evaluate(point-h*direction, 0.5)) / (2*h)

    expected = (64*central(0.0625) - 20*central(0.125) + central(0.25))/45
    check(np.allclose(direction @ jac, expected, rtol=1e-10, atol=1e-11),
          "Jacobian check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--independent", action="store_true", help="release cyclic symmetry")
    parser.add_argument("--first-order", action="store_true", help="also vary 99 compatible Y coordinates")
    parser.add_argument("--expanded", action="store_true", help="vary all 102 compatible Y coordinates")
    parser.add_argument("--seed", type=int, help="start from a reproducible Gaussian perturbation")
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--q", nargs="+", type=int, choices=range(1, 9), default=range(1, 9))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    for name, model in (("reduced", read(OUTPUT)), ("original", read())):
        evaluate, size = objective(model, args.independent, args.first_order, args.expanded)
        check_jacobian(evaluate, size)
        for q, sign in product(args.q, (1, -1)):
            initial = None
            if args.seed is not None:
                # Matched --first-order and --expanded runs start at the
                # same point, including subsequent signs and models.
                initial = np.zeros(size)
                width = size-3 if args.expanded else size
                initial[:width] = rng.normal(0, 0.1, width)
            z, error = fit(evaluate, size, sign/q, initial, args.iterations)
            print(f"{name}  t={sign:+d}/{q}  residual={error:.10g}  "
                  f"parameter norm={np.linalg.norm(z):.6g}", flush=True)
