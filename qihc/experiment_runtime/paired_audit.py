"""Verify graph-level paired reports using only arrays and an explicit random seed."""

import numpy as np


def check_equal(observed, reported, where):
    if isinstance(observed, dict):
        if not isinstance(reported, dict) or set(observed) != set(reported):
            raise ValueError("Fields at " + where)
        for k, v in observed.items():
            check_equal(v, reported[k], where + "/" + str(k))
    elif observed is None or reported is None:
        if observed is not reported:
            raise ValueError("Expected an empty result at " + where)
    else:
        if np.shape(observed) != np.shape(reported) or not np.allclose(
            observed, reported, atol=1e-10, rtol=0
        ):
            raise ValueError("Value at " + where)


def draw_rows(strata, generator, count, batch=40):
    blocks = np.array([strata[k] for k in sorted(strata)], np.int64)
    if (
        blocks.ndim != 2
        or not blocks.size
        or sorted(blocks.ravel().tolist()) != list(range(blocks.size))
    ):
        raise ValueError("Not a partition")
    for i in range(0, count, batch):
        n = min(batch, count - i)
        draws = generator.integers(blocks.shape[1], size=(n, *blocks.shape))
        yield np.take_along_axis(blocks[None], draws, axis=2).reshape(n, -1)


def recalculate(diff, strata, seed, draws=10000):
    if not diff or draws <= 0:
        raise ValueError("No comparisons")
    n = sum(map(len, strata.values()))
    for v in diff.values():
        if v.ndim != 2 or v.shape[0] != n or v.shape[1] < 1 or not np.isfinite(v).all():
            raise ValueError("Invalid per-trial differences")
    rng = np.random.default_rng(seed)
    reduced = np.column_stack([v.sum(1) / v.shape[1] for v in diff.values()])
    simulated = np.concatenate(
        [reduced[idx].mean(1) for idx in draw_rows(strata, rng, draws)]
    )
    ci = np.quantile(simulated, [0.025, 0.975], axis=0)
    extreme = np.ones(len(diff))
    observed = np.abs(reduced.sum(0))
    for i in range(0, draws, 40):
        flips = 2 * rng.integers(2, size=(min(40, draws - i), n)) - 1
        extreme += (np.abs(flips @ reduced) >= observed - 1e-11).sum(0)
    p = extreme / (1 + draws)
    ix = np.argsort(p)
    holm = np.empty_like(p)
    holm[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(len(ix), 0, -1)))
    return {
        k: dict(
            delta=reduced[:, j].mean(),
            ci=ci[:, j],
            trials=a.size,
            wins=(a > 1e-11).sum(),
            losses=(a < -1e-11).sum(),
            graphs_won=(reduced[:, j] > 1e-11).sum(),
            graphs_lost=(reduced[:, j] < -1e-11).sum(),
            p=p[j],
            holm=holm[j],
        )
        for j, (k, a) in enumerate(diff.items())
    }
