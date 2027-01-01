"""Rebuild the workload from base pairs, not the solver's graph-construction module."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import zipfile

import numpy as np

ARMS = ("heat0", "cyclic0", "heat2", "cyclic2", "heat3", "cyclic3")
KS = (128, 4096)
SEEDS = (3203, 3313, 3433)
DATA = "e201db228a906370a951801ee1f1d1ba663a246b6b3335556b26d0ef4ad40e2d"
PAIRS = [
    ("heat3", "heat0"),
    ("heat3", "heat2"),
    ("heat3", "cyclic0"),
    ("heat3", "cyclic3"),
    ("cyclic3", "cyclic0"),
]
TESTS = (
    "profile",
    "triangle",
    "plain_cyclic",
    "matched_cyclic",
    "profile_cyclic",
    "growth",
)


def need(condition, text):
    if not condition:
        raise ValueError(text)


def key(*values):
    h = hashlib.sha256("|".join(map(str, values)).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def rebuild(name, g, k, pairs=None):
    n = g["n"] * k
    tag = f"E005-1.145:{name}:{k}"
    relabel = (
        np.random.default_rng(key("shuffle", tag)).permutation(n).reshape(g["n"], k)
    )
    e = g["edges"] if pairs is None else pairs
    left = np.zeros((len(e), k), np.int32)
    right = left.copy()
    for a, (i, j) in enumerate(e):
        perm = np.random.default_rng(key("wire", tag, i, j)).permutation(k)
        left[a] = relabel[i]
        right[a] = relabel[j, perm]
    return left.ravel(), right.ravel()


def validate(r, x, y, n, name, k, buf):
    need(len(buf) * 8 == n == int(r["n"]) and int(r["m"]) == len(x), "payload length")
    need(
        int(r["stream"]) == (key("trial", "E005-1.145", name, k, r["seed"]) or 1),
        "seed assignment",
    )
    answer = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")
    v = int(np.count_nonzero(answer[x] ^ answer[y]))
    need(v == int(r["value"]), "true cut")
    need(0 <= float(r["last_ms"]) <= 500 == int(r["budget"]), "late decision")
    need(
        v >= int(r["decoded_warm"])
        and (float(r["warm_ms"]) > 500 or int(r["decoded_warm"]) >= int(r["warm"])),
        "incumbent",
    )
    counts = [int(r["n" + str(j)]) for j in range(4)]
    core = int(r["core_vertices"])
    need(core + sum(counts) == n and int(r["core_edges"]) <= len(x), "elimination")
    if r["arm"][-1] == "0":
        need(core == n and int(r["core_edges"]) == len(x), "original size")
    if r["arm"][-1] != "3":
        need(counts[-1] == int(r["odd_created"]) == 0, "triangle absent")
    need(
        core > 0
        or (
            int(r["core_edges"]) == 0
            and (float(r["ready_ms"]) > 500 or 2 * v == int(r["offset"]))
        ),
        "empty core exact",
    )
    return v


def contrasts(small, large, cells, draws=10000):
    delta = [large[x] - large[y] for x, y in PAIRS]
    delta.append(delta[0] - (small["heat3"] - small["heat0"]))
    effects = np.stack([z.sum(1) / z.shape[1] for z in delta], axis=1)
    ix = np.array([cells[k] for k in sorted(cells)])
    rng = np.random.default_rng(145)
    vals = []
    for i in range(0, draws, 50):
        choices = rng.integers(0, ix.shape[1], (min(50, draws - i), *ix.shape))
        sample = np.take_along_axis(ix[None], choices, axis=2).reshape(len(choices), -1)
        vals.append(effects[sample].mean(1))
    limits = np.quantile(np.vstack(vals), [0.025, 0.975], axis=0)
    counts = np.ones(len(delta))
    for i in range(0, draws, 50):
        signs = 2 * rng.integers(2, size=(min(50, draws - i), effects.shape[0])) - 1
        counts += (abs(signs @ effects) >= abs(effects.sum(0)) - 1e-11).sum(0)
    p = counts / (draws + 1)
    holm = {}
    threshold = 0
    for j, index in enumerate(np.argsort(p)):
        threshold = min(1, max(threshold, p[index] * (len(p) - j)))
        holm[index] = threshold
    return {
        key: dict(
            delta=float(effects[:, i].mean()),
            ci=limits[:, i].tolist(),
            wins=int((delta[i] > 1e-11).sum()),
            losses=int((delta[i] < -1e-11).sum()),
            trials=delta[i].size,
            p=p[i],
            holm=holm[i],
            graphs_won=int((effects[:, i] > 1e-11).sum()),
            graphs_lost=int((effects[:, i] < -1e-11).sum()),
        )
        for i, key in enumerate(TESTS)
    }


def audit(path):
    with zipfile.ZipFile(path) as z:
        inventory = {l[66:]: l[:64] for l in z.read("SHA256SUMS").decode().splitlines()}
        need(
            len(z.namelist()) == len(inventory) + 1
            and set(z.namelist()) == set(inventory) | {"SHA256SUMS"},
            "file list",
        )
        for f, h in inventory.items():
            sha = hashlib.sha256()
            with z.open(f) as file:
                for part in iter(lambda: file.read(2**20), b""):
                    sha.update(part)
            need(sha.hexdigest() == h, "checksum " + f)
        need(inventory["graphs.json"] == DATA, "graph source")
        rep = json.loads(z.read("summary.json"))
        graphs = json.loads(z.read("graphs.json"))
        need(len(graphs) == 576, "panel")
        ledger = list(csv.DictReader(StringIO(z.read("timings.csv").decode())))
        need(len(ledger) == 20736, "complete timings")
        cells = defaultdict(list)
        rates = {k: {m: np.zeros((576, 3)) for m in ARMS} for k in KS}
        with z.open("answers.bin") as bits:
            index = 0
            pos = 0
            for i, (name, g) in enumerate(sorted(graphs.items())):
                cells[(g["n"], g["density"], g["wording"])].append(i)
                for k in KS:
                    n = g["n"] * k
                    left, right = rebuild(name, g, k)
                    cores = {}
                    for j, seed in enumerate(SEEDS):
                        methods = set()
                        warm = set()
                        for step in range(6):
                            r = ledger[index]
                            index += 1
                            m = r["arm"]
                            need(
                                (
                                    r["graph"],
                                    int(r["k"]),
                                    int(r["seed"]),
                                    int(r["position"]),
                                )
                                == (name, k, seed, step)
                                and int(r["offset_bytes"]) == pos,
                                "record order",
                            )
                            methods.add(m)
                            warm.add(r["warm"])
                            pos += n // 8
                            value = validate(
                                r, left, right, n, name, k, bits.read(n // 8)
                            )
                            a = (
                                r["core_vertices"],
                                r["core_edges"],
                                r["offset"],
                                r["scale"],
                            )
                            need(
                                a == cores.setdefault(m[-1], a), "equivalent reduction"
                            )
                            rates[k][m][i, j] = 100 * value / len(left)
                        need(methods == set(ARMS) and len(warm) == 1, "matching")
                if (i + 1) % 96 == 0:
                    print("CHECK", i + 1, index, flush=True)
            need(not bits.read(1), "unassigned bytes")
        for k in KS:
            for a in ARMS:
                need(
                    abs(rates[k][a].mean() - rep["totals"][str(k)][a]["percent"])
                    < 1e-10,
                    "rate",
                )
        for test, values in contrasts(rates[128], rates[4096], cells).items():
            need(
                all(
                    np.allclose(v, rep["tests"][test][key], rtol=0, atol=1e-10)
                    for key, v in values.items()
                ),
                "contrast " + test,
            )
        print("CONFIRMED", len(graphs), len(ledger), pos, len(TESTS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    audit(p.parse_args().path)
