"""Optional CPU least-squares probe. A small residual is not a certificate."""

from itertools import product

import numpy as np

from exact import TARGET, check, constant, orbit, read, reps, system
from search import OUTPUT


def factors(rows):
    return np.array([[constant(row.get(i, {})) for i in range(16)] for row in rows],
                    dtype=float).reshape(-1, 3, 16)


def tensor(rows):
    return np.einsum("ri,rj,rk->ijk", *rows.transpose(1, 0, 2), optimize=True)


def objective(model):
    bases = reps(model["X"] + model["M"])
    x = factors(bases)
    y = factors(reps(model["Y"]))
    start = factors(reps(model["W"] + model["D"]))
    _, kernel = system(bases, cyclic=True)
    check(len(kernel) == 262, "Expected the full cyclic kernel")
    directions = np.zeros((len(kernel), len(bases), 16))
    for n, direction in enumerate(kernel):
        for (r, i), v in direction.items():
            directions[n, r, i] = v
    nonzeros = [(n, r, i, directions[n, r, i]) for n, r, i in zip(*directions.nonzero())]
    target = -tensor(factors(model["S"]))
    for pos in TARGET:
        target[pos] += 1

    # Keep one equation per orbit, retaining the full Frobenius norm.
    i, j, k = np.array([p for p in product(range(16), repeat=3) if p == min(orbit(p))]).T
    scale = np.where((i == j) & (j == k), 1., np.sqrt(3.))

    def evaluate(z, t, derivative=False):
        slopes = start + (z @ directions.reshape(len(kernel), -1)).reshape(start.shape)
        legs = x.copy()
        legs[:11] += t*y + t*t*slopes[:11]
        legs[11:] += t*slopes[11:]
        value = tensor(legs[:11]) / (t*t) + tensor(legs[11:]) / t
        residual = (value[i, j, k] + value[j, k, i] + value[k, i, j] - target[i, j, k]) * scale
        if not derivative:
            return residual

        # The outer powers cancel the factors t² and t on differentiated legs.
        pairs = (legs[:, [1, 2, 0], :, None] * legs[:, [2, 0, 1], None, :]).reshape(-1, 256)
        jac = np.zeros((len(kernel), 16, 256))
        for n, row, index, weight in nonzeros:
            jac[n, index] += weight * pairs[row]
        jac = jac.reshape(len(kernel), 16, 16, 16)
        return residual, (jac[:, i, j, k] + jac[:, j, k, i] + jac[:, k, i, j]) * scale

    return evaluate, len(kernel)


def fit(evaluate, size, t):
    z = np.zeros(size)
    damping = 1e-3
    for _ in range(250):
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
    # Central differences at two step sizes recover the derivative of a cubic.
    direction = np.random.default_rng(47).normal(size=size)
    _, jac = evaluate(np.zeros(size), 0.5, True)

    def central(h):
        return (evaluate(h*direction, 0.5) - evaluate(-h*direction, 0.5)) / (2*h)

    check(np.allclose(direction @ jac, (4*central(0.5) - central(1))/3, atol=1e-11),
          "Jacobian check failed")


if __name__ == "__main__":
    for name, model in (("reduced", read(OUTPUT)), ("original", read())):
        evaluate, size = objective(model)
        check_jacobian(evaluate, size)
        for q, sign in product(range(1, 9), (1, -1)):
            z, error = fit(evaluate, size, sign/q)
            print(f"{name}  t={sign:+d}/{q}  residual={error:.10g}  "
                  f"parameter norm={np.linalg.norm(z):.6g}", flush=True)
