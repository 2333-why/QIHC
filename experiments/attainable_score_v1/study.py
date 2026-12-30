"""Classify failures by the best written rank attained by any original optimum."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np

from experiments.contract_feedback_v1.report import canonical
from qihc.generic.bounded import objective, violations
from qihc.experiment_runtime.storage import save, worker_lock
from . import sources as src
from .sources import trace, named, ROOT, SEEDS, digest, value_digest, load, require
from .enumerate_sets import enumerate_set

ARMS = ("raw", "late", "local", "full")
STATES = ("invalid", "hit", "strict", "equal", "open")
sealed = trace.prior.sealed


def ranks(m, x):
    scale = 1 if m["objective"]["sense"] == "min" else -1
    raw = np.column_stack((violations(m, x).sum(axis=1), scale * objective(m, x)))
    require(
        np.isfinite(raw).all()
        and (np.abs(raw) < 2**52).all()
        and np.array_equal(raw, np.rint(raw)),
        "integer scores",
    )
    return raw.astype(np.int64)


def lowest(scores):
    i = np.lexsort((scores[:, 1], scores[:, 0]))[0]
    return scores[i].tolist()


def category(hit, out, target):
    if hit:
        require(out >= target, "true optimum quality")
        return "hit"
    if out < target:
        return "strict"
    if out == target:
        return "equal"
    return "open"


def measure(m, pool, x, goals, threshold, need_min):
    n = len(m["variables"])
    a = trace.decode(pool, n)
    pos = np.flatnonzero(pool == x)
    require(len(pos) > 0, "chosen decision")
    true = np.isin(pool, goals, kind="sort")
    scores = ranks(m, a)
    best = lowest(scores)
    current = scores[pos[0]].tolist()
    require(current >= best and (not need_min or current == best), "minimum invariant")
    hit = int(true[pos[0]])
    kind = category(hit, current, threshold)
    common = lowest(scores[true]) if true.any() else None
    require(common is None or common >= threshold, "subset")
    return dict(
        code=x,
        rank=current,
        best=best,
        available=common,
        hit=hit,
        seen=int(true.any()),
        state=kind,
    )


def reference_set(c, r, panel, counts):
    t = enumerate_set(c, r, named.old.relation if panel == "Named" else None)
    n = len(r["gold"]["variables"])
    require(0 < len(t) == len(set(t)), "distinct true decisions")
    if panel == "New":
        require(counts[c["id"]] == len(t), "external exhaustive count")
    require(sum(v << j for j, v in enumerate(r["x"])) in t, "known optimum")
    pop = trace.decode(np.asarray(t, np.uint32), n)
    require(
        (violations(r["gold"], pop) == 0).all()
        and (objective(r["gold"], pop) == r["optimum"]).all(),
        "true optimum check",
    )
    return t


def analyze(panel, tag, c, ref, goals, baseline, hash_id):
    raw, repaired, history = src.read_trace(panel, tag, c, hash_id)
    out = dict(
        id=c["id"],
        panel=panel,
        tag=tag,
        family=c["family"],
        n=len(ref["gold"]["variables"]),
        cluster=c["graph"] if panel == "Paired" else c["id"],
        count=len(goals),
        arms={},
    )
    require((raw is None) == (repaired is None), "parse")
    ideals = np.array(goals, np.uint32)
    tables = {}
    for key, m in (("raw", raw), ("post", repaired)):
        if m is None:
            tables[key] = (None, 0, 0)
        else:
            best = lowest(ranks(m, trace.decode(ideals, out["n"])))
            tables[key] = (
                best,
                int(canonical(m) == canonical(ref["gold"])),
                int(trace.prior.block(m) is not None),
            )
    for k in ARMS:
        m = raw if k == "raw" else repaired
        target, exact, block = tables["raw" if k == "raw" else "post"]
        records = []
        for j in range(3):
            if m is None:
                z = dict(hit=0, seen=0, state="invalid")
            else:
                pid, x = src.pick(panel, history, k, j)
                a = trace.unpack(history["pools"][pid])
                protected = k == "late" or (k in ("raw", "full") and block)
                z = measure(m, a, x, ideals, target, protected)
                if exact:
                    require(z["state"] not in ("strict", "equal"), "exact rank")
                    if protected:
                        require(z["seen"] == z["hit"], "aligned record")
            arm = baseline["arms"]["raw" if k == "late" else k]
            require(
                arm["oracle"][j] == z["seen"]
                and arm["corrected" if k == "late" else "online"][j] == z["hit"],
                "previous score",
            )
            records.append(z)
        out["arms"][k] = dict(target=target, exact=exact, block=block, runs=records)
    return out


def one(args):
    panel, tag, c, refs, goals, prior, h, plan = args
    path = ROOT / "cases" / panel / tag / (c["id"] + ".json")
    meta = dict(
        source=h,
        goals=value_digest(goals),
        lock=plan,
        case=c["id"],
        tag=tag,
        panel=panel,
    )
    if path.is_file():
        z = load(path)
        require(
            z["binding"] == meta and value_digest(z["result"]) == z["hash"],
            "result resume",
        )
        return z["result"]
    r = analyze(panel, tag, c, refs, goals, prior, h)
    save(path, dict(binding=meta, result=r, hash=value_digest(r)))
    return r


def summarize(rows):
    out = {}
    for arm in ARMS:
        pos = [v for r in rows for v in r["arms"][arm]["runs"]]
        group = Counter(x["state"] for x in pos)
        misses = Counter(x["state"] for x in pos if x["seen"] and not x["hit"])
        require(set(group) <= set(STATES) and len(pos) == 3 * len(rows), "denominator")
        out[arm] = dict(
            n=len(pos),
            **{k: group[k] for k in STATES},
            misses=dict(misses),
            seen=sum(x["seen"] for x in pos),
            not_minimum=sum(x.get("best") != x.get("rank") for x in pos),
            strict_row=sum(
                x["state"] == "strict" and x["rank"][0] < r["arms"][arm]["target"][0]
                for r in rows
                for x in r["arms"][arm]["runs"]
            ),
        )
    cross = Counter(
        a["state"] + "_" + b["state"]
        for r in rows
        for a, b in zip(
            r["arms"]["raw"]["runs"], r["arms"]["full"]["runs"], strict=True
        )
    )
    return dict(arms=out, raw_to_full=dict(sorted(cross.items())))


def run():
    with worker_lock(ROOT / "run.lock"):
        plan = sealed(
            ROOT / "manifest.json",
            dict(
                code=src.revision(),
                sources=src.PINS,
                seeds=list(SEEDS),
                arms=list(ARMS),
            ),
        )
        counts = src.new_counts()
        summary = {}
        combined = []
        opt_hash = {}
        for panel in ("New", "Paired", "Named"):
            cs, refs, rows, hashes = src.source(panel)
            masks = {
                c["id"]: reference_set(c, refs[c["id"]], panel, counts) for c in cs
            }
            if panel == "Paired":
                src.check_paired(cs, masks)
            opt_hash[panel] = sealed(ROOT / (panel + "_optima.json"), masks)
            print("OPTIMA", panel, len(cs), sum(map(len, masks.values())), flush=True)
            with ProcessPoolExecutor(3) as pool:
                for tag, group in rows.items():
                    tasks = [
                        (
                            panel,
                            tag,
                            c,
                            refs[c["id"]],
                            masks[c["id"]],
                            group[c["id"]],
                            hashes[tag][c["id"]],
                            plan,
                        )
                        for c in cs
                    ]
                    cases = list(pool.map(one, tasks, chunksize=3))
                    name = panel + "/" + tag
                    summary[name] = summarize(cases)
                    combined.extend(cases)
                    print("RANKED", name, len(cases), flush=True)
        require(len(combined) == 4080, "full population")
        report = dict(
            manifest=plan,
            rows=sealed(ROOT / "rows.json", combined),
            optima=opt_hash,
            results=summary,
        )
        print(
            "COMPLETE", sealed(ROOT / "report.json", report), report["rows"], flush=True
        )


def status():
    print(
        "cases",
        len(list((ROOT / "cases").glob("*/*/*.json"))),
        "report",
        (ROOT / "report.json").is_file(),
    )


if __name__ == "__main__":
    dict(run=run, status=status)[sys.argv[1]]()
