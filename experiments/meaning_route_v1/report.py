"""One estimated relative bit chooses either a trajectory or only its final reader."""

from collections import Counter
import csv
import gzip
import hashlib
import json
import shutil
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np

from experiments.chain_scale_v1.report import paired, cell_list
from experiments.meaning_factor_v1.study import infer
from experiments.meaning_factor_v1.report import COSTS
from . import design as d, study as s, decode as gpu
from .design import (
    ROOT,
    QUERY,
    SEEDS,
    TESTS,
    K,
    TAGS,
    N,
    digest,
    load,
    need,
    sealed,
    worker_lock,
    value_digest,
)

PLAN = "25af37ea7cf34ff6dbd0cd3543969faab8bef35d933a4564012407b39d06813f"
REPORT = ROOT / "report.json"
OUT = ROOT / "release"
ZIP = ROOT / "pbit_route.zip"
READERS = (*d.OUTS, *("base_" + a for a in d.OUTS), "blind", "first", "reverse")
CONTRASTS = ("fixed", "halves", "late", "blind_bound", "direct4", "sample")
DIAGNOSTICS = (
    "known",
    "fixed",
    "halves",
    "late",
    "blind_bound",
    "sample",
    "fixed_0",
    "fixed_1",
    "fixed_2",
)
SYSTEMS = (*READERS, *DIAGNOSTICS)


def hashfile(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(cases):
    r = load(gpu.SOURCES)
    cfg = gpu.protocol()
    need(
        r["panel"] == s.META
        and r["ready"]["cfg"] == cfg
        and digest(gpu.RAW) == r["payload"],
        "binding",
    )
    raw = json.loads(gzip.decompress(gpu.RAW.read_bytes()))
    need(set(raw) == set(TAGS) == set(r["ready"]["hashes"]), "tags")
    for t, row in raw.items():
        gpu.parent.check(row, cases)
        old = dict(settings=cfg, tag=t, choices=row, hash=value_digest(row))
        need(value_digest(old) == r["ready"]["hashes"][t], "sealed tag")
    return raw


def linguistic(gs):
    man, graphs, ports, cases = d.inputs()
    need(gs == graphs and digest(d.LOCK) == s.META, "graphs")
    saved = source(cases)
    by_id = {c["id"]: c for c in cases}
    pairs = {}
    with (OUT / "queries.csv").open("w", encoding="utf8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "graph",
                "opposite",
                "request",
                "order",
                "query",
                "question",
                "prompt",
                "left",
                "right",
                "tokens",
                "base_left",
                "base_right",
                "fresh_left",
                "fresh_right",
            ]
        )
        for name, slot in d.prior.slots(gs):
            pair = []
            for t in (0, 1):
                c = d.example(name, gs[name], slot, t, ports[name]["changed"])
                i = c["id"]
                need(by_id[i] == c, "example")
                raw = {tag: saved[tag][i] for tag in TAGS}
                guess = infer(c, raw)
                need(
                    set(guess) == set(READERS) and set(guess.values()) <= {0, 1},
                    "readers",
                )
                cost = {}
                for mode in QUERY:
                    prompt, options = d.query(c, mode)
                    q = raw["fresh"][mode]["tokens"]
                    need(q == raw["base"][mode]["tokens"], "token counts")
                    w.writerow(
                        [
                            name,
                            t,
                            i,
                            c["order"],
                            mode,
                            c["question"],
                            prompt,
                            *options,
                            q,
                            *raw["base"][mode]["logits"],
                            *raw["fresh"][mode]["logits"],
                        ]
                    )
                    cost[mode] = q
                pair.append(
                    (guess, {a: sum(cost[k] for k in l) for a, l in COSTS.items()})
                )
            need(pair[0][1] == pair[1][1], "equal lengths")
            pairs[name] = pair
    return pairs


def compare(counts, choices, m, b):
    # counts[d,t,v,h,j] is the score under j of the saved half h with
    # transitions d and a sample (0) or full (1) record chosen using t.
    need(counts.shape == (3, 2, 2, 2, 2) and 0 < b < m and len(choices) == 2, "axes")

    def best(d, t, v=1):
        a = counts[d, t, v]
        return a[0] if a[0, t] >= a[1, t] else a[1]

    def value(x, y, t):
        return x if x[t] >= y[t] else y

    def split(a, t):
        return sum(
            int(value(counts[0, a, 1, h], counts[1, a, 1, 1 - h], a)[t]) for h in (0, 1)
        )

    def single(bits, v=1):
        return 2 * sum(int(best(a, a, v)[t]) for t, a in enumerate(bits))

    scores = {k: single([g[k] for g in choices]) for k in READERS}
    est = [g["factor4"] for g in choices]
    known = single((0, 1))
    fixed = [2 * sum(int(best(z, t)[t]) for t in (0, 1)) for z in range(3)]
    scores.update(
        known=known,
        blind_bound=4 * m - 2 * b,
        sample=single(est, 0),
        fixed=max(fixed),
        halves=sum(split(t, t) for t in (0, 1)),
        late=sum(split(est[t], t) for t in (0, 1)),
        fixed_0=fixed[0],
        fixed_1=fixed[1],
        fixed_2=fixed[2],
    )
    need(
        0 <= min(scores.values()) <= max(scores.values()) <= 4 * m
        and scores["blind"] <= scores["blind_bound"]
        and scores["late"] <= scores["halves"],
        "thresholds",
    )
    if est == [0, 1]:
        need(
            scores["late"] == scores["halves"] and scores["factor4"] == scores["known"],
            "correct meanings",
        )
    return scores


def record_trials(gs, ports, hashes, pairs):
    data = []
    with (
        (OUT / "trials.csv").open("w", encoding="utf8", newline="") as trial_file,
        (OUT / "vectors.csv").open("w", encoding="utf8", newline="") as vf,
        (OUT / "answers.bin").open("wb") as out,
        (OUT / "scores.bin").open("wb") as records,
    ):
        gen = csv.writer(vf, lineterminator="\n")
        gen.writerow(
            [
                "graph",
                "seed",
                "law",
                "reader",
                "complete",
                "half",
                "row",
                "lane",
                "same",
                "opposite",
                "offset",
            ]
        )
        writer = None
        for i, (name, g) in enumerate(sorted(gs.items())):
            n, e = s.signed(name, g, ports[name])
            h = s.lift.base.filekey(e)
            need(h == hashes[name]["graph"], "recreated lift")
            b = int((e[:, 2] < 0).sum())
            for seed in SEEDS:
                p = s.path(name, seed)
                need(digest(p) == hashes[name]["files"][str(seed)], "stored result")
                trace, bits, values = s.read(p, s.nonce(PLAN, name, seed, n, h), n, e)
                row = dict(
                    graph=name,
                    seed=seed,
                    stream=s.lift.seed_for(name, K, seed),
                    n=n,
                    m=len(e),
                    b=b,
                    k=K,
                    rows=trace.shape[1],
                    offset=records.tell(),
                )
                records.write(trace.astype("<i4", copy=False).tobytes())
                scores = compare(values, [v[0] for v in pairs[name]], len(e), b)
                row.update({k + "_4": scores[k] for k in SYSTEMS})
                if writer is None:
                    writer = csv.DictWriter(
                        trial_file, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                data.append(row)
                for law in range(3):
                    _, locations = s.events(trace[law], b)
                    for t, v, l in np.ndindex(2, 2, 2):
                        gen.writerow(
                            [
                                name,
                                seed,
                                law,
                                t,
                                v,
                                l,
                                *locations[t, v, l],
                                *values[law, t, v, l],
                                out.tell(),
                            ]
                        )
                        out.write(bits[law, t, v, l].tobytes())
            if (i + 1) % 48 == 0:
                print("RECOUNTED", i + 1, flush=True)
    return data


def summary(gs, pairs, data):
    names = sorted(gs)
    coord = {(q["graph"], q["seed"]): q for q in data}
    cells = cell_list(gs)
    need(
        len(names) == N
        and len(coord) == len(data) == 3 * N
        and len(set(cells)) == 24
        and set(Counter(cells).values()) == {24},
        "strata",
    )

    def col(k):
        return np.array([[coord[g, t][k] for t in SEEDS] for g in names], np.int64)

    scores = {a: col(a + "_4") for a in SYSTEMS}
    m = col("m")
    proposed = scores["factor4"]
    gaps = [proposed - scores[x] for x in CONTRASTS]
    rates = [25 * arr / m for arr in gaps]
    yes = {}
    for a in READERS:
        y = np.array(
            [[row[0][a] == t for t, row in enumerate(pairs[name])] for name in names]
        )
        yes[a] = dict(
            hits=int(y.sum()), both=int(y.all(1).sum()), neither=int((~y).all(1).sum())
        )
    cost = {}
    for a, q in COSTS.items():
        inp = sum(row[1][a] for name in names for row in pairs[name])
        cost[a] = dict(prompt=inp, output=2 * N * len(q), mean=inp / (2 * N) + len(q))
    detail = {}
    for i, test in enumerate(TESTS):
        v = gaps[i]
        detail[test] = dict(
            all=int((v.min(1) > 0).sum()),
            any=int((v.max(1) > 0).sum()),
            tied=int((v == 0).all(1).sum()),
            edges=float(v.mean() / 4),
            size={
                str(n * K): float(rates[i][col("n") == n * K].mean())
                for n in (15, 21, 27)
            },
        )
    return dict(
        graphs=len(gs),
        requests=2 * N,
        trials=len(data),
        runs=3 * len(data),
        answers=len(data) * 24,
        block_steps=int((col("rows") - 1).sum() * 24),
        totals={name: float(np.mean(25 * v / m)) for name, v in scores.items()},
        tests=paired(cells, rates, names=TESTS, seed=156),
        detail=detail,
        language=yes,
        cost=cost,
    )


NOTE = """# When the convention changes which states are visited

Inputs in graphs.json and ports.json use sorted edge indices starting at
zero. For a changed edge, its two ports differ in type. The cycle list
exhibits one cycle with an odd number of changed edges. When the rule bit
is one, a changed edge earns a point for equal switches. In every other
case an edge earns a point for different switches.

Each vertex i has k=8191 copies. Before relabeling, copy j has index i*k+j.
For each edge u<v, use NumPy default_rng(seed).permutation(k) to wire
u's copies to v's. The seed is the little endian integer of SHA-256
of wire|E005-1.145:NAME:8191|u|v masked to the low 31 bits. Then apply a
permutation over all vertices seeded from shuffle|E005-1.145:NAME:8191.
Substitute the graph key and decimal vertex numbers.

Queries.csv records each prompt. Each query costs its input length plus
one output token. For each checkpoint subtract left from right. In query
choice, XOR a positive margin with the order column. In direct2 compare
the margins d11 and d10, in direct4 compare d11+d00 and d10+d01.
In factor2 XOR the signs of P1 and Q1, in factor4 XOR the signs of
P1-P0 and Q1-Q0. A zero difference is nonpositive. Reader factor4 on
the continued checkpoint was fixed as primary before evaluating these
questions. The base_ prefix denotes the unadapted model.

Trials.csv has one row per graph and seed. A column with suffix _4
stores four times the mean number of satisfied links on the two original
requests, averaging both allocations where applicable. A single physical
trajectory is counted only once for each graph, seed and law. A trial
contains three laws (0 for same, 1 for opposite, 2 for the mean objective),
with identical draws and identical initial states. No label affects
the vertices that may be sampled together. Each trajectory has 8 lanes.

Scores.bin stores signed little-endian int32 values from the offset in
trials.csv, in C order with shape (3, rows, 2, 2, 8). Axes are trajectory
law, step, reader, record and lane. Step zero is the initial state. For
each subsequent visited color the records give the sampled value (0)
and the best possible conditional value (1) under each reader. Vectors.csv
lists the winner over steps for each half of four lanes. Row -1 denotes
the all-zero incumbent. On ties retain the earlier step then earlier lane.
Answers.bin holds every winning assignment from its byte offset, little
bit first, with zero padding. Both original scores are in vectors.csv.

For early control, choose the trajectory law and reader by the same
language decision. Use the best completion across halves. A sample-only
control keeps stochastic states alone. Fixed permits either true reader
on one shared law and takes the best paired total over all three laws.
Halves and late split the lanes between laws 0 and 1, using one half of
each, then average over both complementary allocations. Halves chooses
the true reader and late keeps the model's reader. Ties across laws
prefer law 0. Blind predicts zero. Blind_bound is the theoretical bound
on one common assignment. The tests in summary.json resample the 576
templates as units and adjust six paired contrasts together.
"""
FILES = (
    "graphs.json",
    "ports.json",
    "queries.csv",
    "trials.csv",
    "vectors.csv",
    "answers.bin",
    "scores.bin",
)


def export(stats):
    sealed(OUT / "summary.json", stats)
    (OUT / "README.md").write_text(NOTE, encoding="utf8", newline="\n")
    names = (*FILES, "README.md", "summary.json")
    (OUT / "SHA256SUMS").write_text(
        "".join(hashfile(OUT / f) + "  " + f + "\n" for f in names),
        encoding="ascii",
        newline="\n",
    )
    temp = ZIP.with_suffix(".part")
    with ZipFile(temp, "w") as z:
        for f in (*names, "SHA256SUMS"):
            info = ZipInfo(f, date_time=(2027, 1, 2, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            with (OUT / f).open("rb") as inp, z.open(info, "w") as dest:
                shutil.copyfileobj(inp, dest, 1024 * 1024)
    if ZIP.exists():
        need(hashfile(ZIP) == hashfile(temp), "old archive")
        temp.unlink()
    else:
        temp.replace(ZIP)
    print("DATA", ZIP.name, hashfile(ZIP), ZIP.stat().st_size, flush=True)


def score():
    plan, graphs, ports = s.plan()
    frozen = load(s.FROZEN)
    need(
        plan == load(s.PLAN)
        and digest(s.PLAN) == PLAN == frozen["plan"]
        and set(frozen["records"]) == set(graphs),
        "frozen panel",
    )
    OUT.mkdir(exist_ok=True)
    sealed(OUT / "graphs.json", graphs)
    sealed(OUT / "ports.json", ports)
    need(
        digest(OUT / "graphs.json") == d.PIN
        and digest(OUT / "ports.json") == digest(d.CABLES),
        "release",
    )
    pairs = linguistic(graphs)
    data = record_trials(graphs, ports, frozen["records"], pairs)
    stats = summary(graphs, pairs, data)
    report = dict(
        plan=PLAN,
        freeze=digest(s.FROZEN),
        sources=digest(gpu.SOURCES),
        checks={f: hashfile(OUT / f) for f in FILES},
        results=stats,
    )
    print("REPORT", sealed(REPORT, report), flush=True)
    export(stats)


if __name__ == "__main__":
    with worker_lock(ROOT / "run.lock"):
        score()
