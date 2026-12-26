"""Read-only comparison of residual weighting on saved rank 40..43 leaders."""

import argparse
import json
from pathlib import Path

import numpy as np


TARGET = np.zeros((16, 16, 16))
for i, j, k in np.ndindex(4, 4, 4):
    TARGET[4*i+j, 4*j+k, 4*k+i] = 1


def residual(f):
    return np.einsum("ri,rj,rk->ijk", *f, optimize=True) - TARGET


def dominant(error):
    projectors, shares = [], []
    for axis in range(3):
        u, s, _ = np.linalg.svd(np.moveaxis(error, axis, 0).reshape(16, -1), full_matrices=False)
        energy = np.cumsum(s*s) / (s @ s)
        count = min(8, np.searchsorted(energy, .75, side="right")+1)
        projectors.append(u[:, :count] @ u[:, :count].T)
        shares.append(energy[7])
    return projectors, min(shares)


def fit(start, projectors, mode, sweeps):
    f = start.copy()
    for step in range(sweeps):
        mu = 8 * max(0, 1 - step / (.75 * sweeps))
        # Amplify the dominant subspace on each axis. The combined squared
        # weight is at most 1+mu. The solved axis cancels from each subproblem.
        maps = [np.eye(16) + ((1+mu)**(1/6)-1)*p for p in projectors]
        for a in range(3):
            b, c = (a+1) % 3, (a+2) % 3
            design = f[b].T[:, None, :] * f[c].T[None, :, :]
            rhs = TARGET.transpose(b, c, a)
            if mode == "spectral" and mu:
                design = np.einsum("ij,kl,jlr->ikr", maps[b], maps[c], design, optimize=True)
                rhs = np.einsum("ij,kl,jlr->ikr", maps[b], maps[c], rhs, optimize=True)
            design = design.reshape(256, -1)
            rhs = rhs.reshape(256, 16)
            if mode == "entry" and mu:
                weights = np.sqrt(1 + mu * (design @ f[a] - rhs)**2)
                for j, w in enumerate(weights.T):
                    f[a, :, j] = np.linalg.lstsq(design*w[:, None], rhs[:, j]*w, rcond=None)[0]
            else:
                f[a] = np.linalg.lstsq(design, rhs, rcond=None)[0]
    return np.sum(residual(f)**2), np.linalg.norm(f, axis=2).prod(axis=0).sum()/8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sweeps", type=int, default=48)
    args = parser.parse_args()
    with args.checkpoint.open() as stream:
        checkpoint = json.load(stream)
    for rank in range(40, 44):
        index = checkpoint["Options"]["Ranks"].index(rank)
        leader = min(filter(None, checkpoint["Elites"][index]), key=lambda x: x["Loss"])
        f = np.array(leader["Factors"]).reshape(rank, 3, 16).transpose(1, 0, 2)
        error = residual(f)
        loss = np.sum(error**2)
        if leader["Rank"] != rank or not np.isclose(loss, leader["Loss"], atol=1e-10, rtol=1e-10):
            raise ValueError("Invalid leader")
        projections, share = dominant(error)
        entries = np.sort(error.ravel()**2)[-8:].sum()/loss
        print(f"r{rank} round {leader['Round']} loss {loss:.10g} top eight entries {entries:.2%} "
              f"minimum top eight mode share {share:.2%}")
        for mode in ("plain", "entry", "spectral"):
            final, ratio = fit(f, projections, mode, args.sweeps)
            print(f"  {mode} loss {final:.10g} norm ratio {ratio:.7g}", flush=True)


if __name__ == "__main__":
    main()
