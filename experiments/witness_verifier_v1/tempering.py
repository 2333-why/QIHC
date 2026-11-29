"""Fixed-budget p-bit heat bath with an ablation for neighbor replica exchange."""

import time

import numpy as np

from qihc.experiment_runtime.pbit_control import initial, seed
from qihc.generic.factor_search import encoding
from qihc.generic.feedback.search import Energy


def exchange_log_ratio(beta_left, beta_right, energy_left, energy_right):
    return (beta_left - beta_right) * (energy_left - energy_right)


def solve(model, cid, solver_seed, exchange):
    start = time.monotonic()
    # Four independent ladders, each containing eight temperatures.
    temperatures = np.tile(np.geomspace(0.05, 2.0, 8), 4)
    chains = len(temperatures)
    state = initial(model, seed(cid, solver_seed, "init"), chains)
    bits = np.asarray(state["bits"])
    xs = np.asarray(state["x"], dtype=int)
    kernel = Energy(model)
    _, _, energies = kernel.values(xs)
    sites = encoding(model)[0]
    best = state["best"]
    best_key = (best["violation"], kernel.sign * best["objective"])
    solution = best["x"]
    rng = np.random.default_rng(seed(cid, solver_seed, "tempered_bits"))
    swap_rng = np.random.default_rng(seed(cid, solver_seed, "tempered_swaps"))
    swaps = accepted = attempts = 0
    for step in range(640 if sites else 0):
        bit = int(rng.integers(len(sites)))
        var, weight = sites[bit]
        proposed = xs.copy()
        proposed[:, var] += (1 - 2 * bits[:, bit]) * weight
        f, residual, new_energy = kernel.values(proposed)
        flip = rng.random(chains) < 1 / (
            1 + np.exp(np.clip((new_energy - energies) / temperatures, -700, 700))
        )
        xs[flip] = proposed[flip]
        bits[flip, bit] ^= 1
        energies[flip] = new_energy[flip]
        attempts += chains
        changed = np.flatnonzero(flip)
        if len(changed):
            v = residual[changed].sum(axis=1)
            costs = kernel.sign * f[changed]
            j = np.lexsort((costs, v))[0]
            if (v[j], costs[j]) < best_key:
                best_key = (v[j], costs[j])
                solution = xs[changed[j]].tolist()
        if exchange and (step + 1) % 32 == 0:
            parity = ((step + 1) // 32 - 1) % 2
            a = np.asarray(
                [base + i for base in (0, 8, 16, 24) for i in range(parity, 7, 2)]
            )
            b = a + 1
            lr = exchange_log_ratio(
                1 / temperatures[a], 1 / temperatures[b], energies[a], energies[b]
            )
            take = np.log(
                np.maximum(swap_rng.random(len(a)), np.finfo(float).tiny)
            ) < np.minimum(0, lr)
            swaps += len(a)
            accepted += int(take.sum())
            ia, ib = a[take], b[take]
            for array in (xs, bits, energies):
                array[ia], array[ib] = array[ib].copy(), array[ia].copy()
    return dict(
        x=solution,
        heat_bath_attempts=attempts,
        swap_attempts=swaps,
        accepted_swaps=accepted,
        episode_seconds=time.monotonic() - start,
    )
