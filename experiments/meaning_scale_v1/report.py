"""Join two locked experiments. Score the same original edges for all switch settings."""

from collections import Counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import csv
import shutil

import numpy as np

from experiments.chain_scale_v1.report import cell_list, paired
from experiments.chain_witness_v1.audit import integrity, rows
from experiments.meaning_factor_v1.audit import optimum, interpret
from . import study as s
from .study import (
    ROOT,
    N,
    TESTS,
    SWEEPS,
    ARMS,
    SEEDS,
    K,
    FACTOR,
    need,
    digest,
    load,
    value_digest,
    worker_lock,
    lift,
    base,
    restore,
    objective,
)

PLAN = "1c963963884935c020a29642fb15c5acb3cd2a95081d5e090ed52581abd5d91e"
LINK = FACTOR / "pbit_factor.zip"
ARCHIVE = ROOT / "pbit_coupled.zip"
REPORT = ROOT / "report.json"
OUT = ROOT / "tables"
DATA = OUT / "trials.csv"
TRACES = OUT / "records.csv"
BITS = OUT / "answers.bin"
VIEWS = (
    "factor4",
    "direct4",
    "factor2",
    "direct2",
    "pair",
    "base_factor4",
    "base_direct4",
    "base_factor2",
    "base_direct2",
    "base_pair",
    "blind",
    "first",
    "reverse",
)


def frozen():
    gs, p = s.state()
    need(p == load(s.PLAN) and digest(s.PLAN) == PLAN, "plan")
    seal = load(s.FROZEN)
    need(
        load(s.REPLAY) == dict(frozen=digest(s.FROZEN), trials=N * 3)
        and seal["plan"] == PLAN
        and set(seal["items"]) == set(gs),
        "dual reconstruction",
    )
    return gs, seal["items"]


def instructions(graphs):
    pairs = {}
    with ZipFile(LINK) as z:
        need(integrity(z)["graphs.json"] == s.PIN, "factor archive")
        for r in rows(z, "requests"):
            raw = r["question"]
            h, t, first, words, e = interpret(raw)
            name = r["graph"]
            need(
                e == graphs[name]["edges"]
                and t == int(r["opposite"])
                and h == int(r["group"]),
                "request",
            )
            need((name, t) not in pairs, "paired ID")
            pairs[name, t] = (
                h,
                int(r["optimum"]),
                {m: int(r[m + "_bit"]) for m in VIEWS},
            )
    need(
        len(pairs) == 2 * N and all(pairs[k, 0][:2] == pairs[k, 1][:2] for k in graphs),
        "pairing",
    )
    return pairs


def groups(name, g, h):
    # Use the very same shuffle as the construction, without examining any assignments.
    perm = np.random.default_rng(
        base.rng_seed("shuffle", f"E005-1.145:{name}:{K}")
    ).permutation(g["n"] * K)
    bits = np.zeros(len(perm), np.uint8)
    bits[perm] = np.repeat(np.array([h >> i & 1 for i in range(g["n"])], np.uint8), K)
    return bits


def metric(name, g, pairs, e):
    h, small, _ = pairs[name, 0]
    internal = [(i, j) for i, j in g["edges"] if not (((h >> i) ^ (h >> j)) & 1)]
    cross = len(g["edges"]) - len(internal)
    inside = optimum(g["n"], internal)[0]
    need(optimum(g["n"], g["edges"])[0] == small, "base optimum")
    switched = groups(name, g, h)
    need(objective(switched, e) == cross * K and cross % 2, "crossing groups")
    # Double the mean of the two scores so all comparisons stay integral.
    fixed = dict(
        vertices=len(switched),
        m=len(e),
        group=h,
        b=cross,
        small=small,
        within=inside,
        ignore2=2 * len(e) - K * cross,
        copy2=2 * K * small,
    )
    need(2 * small >= 2 * inside + cross and inside <= len(internal), "small upper")
    return switched, fixed


def collect(gs, ledger, questions):
    OUT.mkdir(parents=True, exist_ok=True)
    scored = []
    with (
        DATA.open("w", encoding="utf-8", newline="") as f,
        TRACES.open("w", encoding="utf8", newline="") as history,
        BITS.open("wb") as dest,
    ):
        w = None
        trace = csv.writer(history, lineterminator="\n")
        trace.writerow(["graph", "seed", "sweep", *ARMS])
        for i, (name, g) in enumerate(sorted(gs.items())):
            n, e = lift.make(name, g, K)
            sha = base.filekey(e)
            need(ledger[name]["edges"] == sha, "inputs")
            switches, meta = metric(name, g, questions, e)
            for seed in SEEDS:
                stream = lift.seed_for(name, K, seed)
                file = s.record(name, seed)
                need(
                    digest(file) == ledger[name]["records"][str(seed)], "sealed answer"
                )
                r = s.load_row(
                    file, n, e, value_digest([PLAN, name, seed, n, sha, stream]), stream
                )
                v = np.asarray(r["history"], np.int64)
                row = dict(
                    graph=name,
                    seed=seed,
                    stream=stream,
                    k=K,
                    n=n,
                    m=len(e),
                    **{k: v for k, v in meta.items() if k not in ("vertices", "m")},
                    **r["stats"],
                    offset_bytes=dest.tell(),
                )
                for j, method in enumerate(ARMS):
                    row[method] = int(v[-1, j])
                    row[method + "_sum"] = int(v[:, j].sum())
                    raw = bytes.fromhex(r["masks"][j])
                    need(len(raw) * 8 == n, "vector")
                    dest.write(raw)
                shown = restore(r["masks"][2], n)
                other = objective(shown ^ switches, e)
                cross = shown[e[:, 0]] ^ shown[e[:, 1]]
                boundary = switches[e[:, 0]] ^ switches[e[:, 1]]
                u = int((cross & boundary).sum())
                need(other == row["complete"] + K * row["b"] - 2 * u, "gain identity")
                row.update(toggled=other, crossed_boundary=u)
                for a in VIEWS:
                    correct = 0
                    for t in (0, 1):
                        bit = questions[name, t][2][a]
                        need(bit in (0, 1), "choice")
                        correct += int(bit == t)
                    row[a + "_2"] = correct * row["complete"] + (2 - correct) * other
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    w.writeheader()
                w.writerow(row)
                trace.writerows([name, seed, j, *a] for j, a in enumerate(v, 1))
                scored.append(row)
            if (i + 1) % 48 == 0:
                print("RESCORED", i + 1, flush=True)
    return scored


def strict(gap):
    minimum = gap.min(1)
    maximum = gap.max(1)
    return dict(
        wins=int((gap > 0).sum()),
        ties=int((gap == 0).sum()),
        losses=int((gap < 0).sum()),
        all_seeds=int((minimum > 0).sum()),
        any_seed=int((maximum > 0).sum()),
        all_tied=int(np.all(gap == 0, axis=1).sum()),
        nonnegative=int((minimum >= 0).sum()),
        mean_edges=float(gap.mean()),
        positive_median_minimum=(
            float(np.median(minimum[minimum > 0])) if (minimum > 0).any() else None
        ),
    )


def summary(gs, data):
    ix = {(q["graph"], q["seed"]): q for q in data}
    names = sorted(gs)
    cells = cell_list(gs)
    need(
        len(data) == len(ix) == N * 3
        and len(set(cells)) == 24
        and set(Counter(cells).values()) == {24},
        "strata",
    )

    def col(field):
        return np.array(
            [[ix[name, seed][field] for seed in SEEDS] for name in names], np.int64
        )

    m = col("m")
    ignore = col("ignore2")
    copy = col("copy2")
    both = np.maximum(ignore, copy)
    f = col("factor4_2")
    o = col("order")
    comp = col("complete")
    q = col("direct4_2")
    integral = (col("complete_sum") - col("order_sum")) / SWEEPS
    differences = [
        (f - ignore) / 2,
        (f - copy) / 2,
        (f - both) / 2,
        (f - q) / 2,
        comp - o,
        integral,
    ]
    rates = [100 * v / m for v in differences]
    stats = paired(cells, rates, names=TESTS, seed=155)
    ceilings = dict(blind_bound=ignore / 2, copy=copy / 2, both=both / 2)
    totals = {
        a: float((100 * col(a) / m).mean()) for a in (*ARMS, "warm", "start", "toggled")
    }
    totals.update({a: float((100 * v / m).mean()) for a, v in ceilings.items()})
    totals.update({a: float((50 * col(a + "_2") / m).mean()) for a in VIEWS})
    counts = {a: strict(v) for a, v in zip(TESTS, differences, strict=True)}
    counts.update(
        three=strict((f - np.maximum(2 * o, both)) / 2),
        physical_over_copy=strict(comp - copy / 2),
        physical_over_both=strict(comp - both / 2),
        final_sample=strict(comp - col("sample")),
    )
    brackets = {}
    for n in (15, 21, 27):
        mask = np.array([gs[g]["n"] == n for g in names])
        brackets[str(K * n)] = {
            name: float(e[mask].mean()) for name, e in zip(TESTS, rates, strict=True)
        }
    small = col("small")[:, 0]
    exact = 2 * col("within")[:, 0] + col("b")[:, 0]
    edges = m[:, 0] // K
    base_info = dict(
        known=float((100 * small / edges).mean()),
        blind=float((50 * exact / edges).mean()),
        blind_upper=float((50 * (2 * edges - col("b")[:, 0]) / edges).mean()),
        exact_tight=int((exact == 2 * edges - col("b")[:, 0]).sum()),
    )
    return dict(
        graphs=N,
        templates=len(gs),
        trials=len(ix),
        sweeps=len(ix) * SWEEPS,
        totals=totals,
        tests=stats,
        counts=counts,
        sizes=brackets,
        small=base_info,
        empty=int((col("vertices")[:, 0] == 0).sum()),
    )


NOTE = """# A common solution for paired display rules

Use with pbit_factor.zip. Its SHA-256 is given in factor.sha256. Order by
graph, seed, and method (sample, order, complete). For each of 1,728 trials
answers.bin stores the three final display vectors, in little bit order.
The first vector starts at offset_bytes in trials.csv. Each uses n/8 bytes.
Records.csv lists the three running best scores after every sweep.

A template vertex i expands to k=8192 copies. Use the first 31 low bits of
the little-endian value of SHA-256 of a string as a NumPy default_rng seed.
For an edge i<j connect copies of i to a permutation of copies of j using
wire|E005-1.145:NAME:8192|i|j as that string. Relabel i*k+copy by indexing
the permutation generated from shuffle|E005-1.145:NAME:8192. Replace NAME
with the graph key and i,j with decimal vertex numbers in those strings.

Group encodes the original type-Q mask. Switches equal complete with this
group flipped whenever the predicted bit is one. To score those switches
flip the group if the true bit is one, then count all cut edges. No further
search is permitted. The *_2 fields give the sum over the two questions.
Toggled counts the cut when prediction and truth differ. Vertices and edges
are residual sizes, n and m are original lifted sizes. The restricted bounds
ignore2 and copy2 are twice the respective per-pair upper bounds for one
common switch assignment and for copying optimal template solutions.
The blind entry uses the saved assignment with a fixed predicted bit.
The blind_bound entry is the upper bound for any word-order invariant rule.

Scores in totals are percentages of all lifted edges, averaged over graphs
and starts. In counts the margin unit is one edge. For integral it is the
average edge margin across 128 end-of-sweep records. Each stratified test
resamples whole templates and keeps the three starts and both rules together.
"""
FILES = (DATA, TRACES, BITS)


def export():
    gs, ledger = frozen()
    code = digest(LINK)
    pairs = instructions(gs)
    stats = summary(gs, collect(gs, ledger, pairs))
    need(code == digest(LINK), "changed language data")
    checks = {p.name: digest(p) for p in FILES}
    result = dict(
        factor=code,
        plan=PLAN,
        freeze=digest(s.FROZEN),
        replay=digest(s.REPLAY),
        checks=checks,
        results=stats,
    )
    print("RESULT", base.seal(REPORT, result), flush=True)
    (OUT / "factor.sha256").write_text(
        code + "  pbit_factor.zip\n", encoding="ascii", newline="\n"
    )
    (OUT / "README.md").write_text(NOTE, encoding="utf-8", newline="\n")
    base.seal(OUT / "summary.json", stats)
    files = (*FILES, OUT / "factor.sha256", OUT / "README.md", OUT / "summary.json")
    (OUT / "SHA256SUMS").write_text(
        "".join(digest(p) + "  " + p.name + "\n" for p in files),
        encoding="ascii",
        newline="\n",
    )
    tmp = ARCHIVE.with_suffix(".part")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for p in (*files, OUT / "SHA256SUMS"):
            entry = ZipInfo(p.name, date_time=(2027, 1, 2, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            with p.open("rb") as src, z.open(entry, "w") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
    if ARCHIVE.exists():
        need(digest(tmp) == digest(ARCHIVE), "archive changed")
        tmp.unlink()
    else:
        tmp.replace(ARCHIVE)
    print("ARCHIVE", digest(ARCHIVE), ARCHIVE.stat().st_size, flush=True)


if __name__ == "__main__":
    with worker_lock(ROOT / "study.lock"):
        export()
