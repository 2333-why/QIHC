"""E005-1.129: read-only replay of all four E005-1.88 checkpoints.

Replay verifies both pre-existing endpoints, adds the local baseline under
the same repaired program, and ranks each fixed draft archive. Only the
scoring stage opens a reference file. No LLM or fitted solver is loaded.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from experiments.named_relations_v1 import common as old, replay as saved, vote
from experiments.feedback_timing_v1 import study as trace
from experiments.paired_graphs_v1.study import contrast
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from qihc.generic.bounded import violations, objective
from qihc.experiment_runtime.storage import (
    digest,
    load,
    value_digest,
    save,
    worker_lock,
)

require = old.require
sealed = saved.old.sealed
OUT = old.BASE / "results/E005-1.129_named_selection"
PRIOR = "b8ced8692bd35b2ef31c46562cfd27199ac559c4a116e716d9e57798eb140379"
REPORTS = {
    "fresh": "6de34ca07343a4d2ee64dc8f1d1a5c970bcdb3565eb7f21bbcfac4a6f8d0586c",
    "sft": "f52edac383e1d072b32a5bb6915b19eed7e54b97ceb3693851244ed2c046b4bc",
    "gemma": "793eead6d143fb91ba27351f98a2673e96131435d256ff2625e88a4fba260e0a",
    "qwen25": "21b1925eb10c05c90a54ad179e65928f87ef81c54b3b9db41c2ba461f92804ff",
}
ARMS = ("raw", "full", "local")
TESTS = ("feedback", "guidance", "upper", "late")


def inputs():
    require(digest(old.MAN) == PRIOR, "manifest")
    _, cs = old.inputs()
    records = {}
    for tag, h in REPORTS.items():
        path = old.OUT / "reports" / (tag + ".json")
        require(digest(path) == h, "source report")
        pred, binding = saved.prediction(tag, cs)
        f = old.folder(tag, "decisions") / "frozen.json"
        require(digest(f) == load(path)["parent"], "old decision seal")
        dec = load(f)
        require(
            dec["binding"] == binding and set(dec["hashes"]) == set(pred["hashes"]),
            "old binding",
        )
        records[tag] = {i: (h, dec["hashes"][i]) for i, h in pred["hashes"].items()}
    info = dict(
        source=PRIOR,
        reports=REPORTS,
        inputs=value_digest(records),
        code=value_digest(
            [
                trace.version(),
                digest(Path(__file__)),
                digest(Path(__file__).with_name("run.sh")),
                digest(Path(__file__).parents[1] / "paired_graphs_v1/study.py"),
                old.code("vote", "replay"),
            ]
        ),
        seeds=list(old.SEEDS),
        tests=list(TESTS),
    )
    return cs, records, info


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        cs, _, info = inputs()
        print("READY", len(cs), len(REPORTS), sealed(OUT / "manifest.json", info))


def setup():
    cs, records, info = inputs()
    f = OUT / "manifest.json"
    require(info == load(f), "version")
    return cs, records, digest(f)


def observe(cid, raw, full, endpoints):
    rec = dict(pools={}, seeds=[])
    if raw is None:
        require(
            full is None
            and all(endpoints[k] == [None] * 3 for k in ("raw", "overlap")),
            "failed parse",
        )
        return rec
    n = len(raw["variables"])
    same = raw == full
    for j, s in enumerate(old.SEEDS):
        raw_end = endpoints["raw"][j]
        corrected = endpoints["overlap"][j]
        a = trace.trace(raw, cid, s, True, raw_end)
        if same:
            require(raw_end == corrected, "unchanged program")
        b = a if same else trace.trace(full, cid, s, True, corrected)
        local = saved.old.policy(full, cid, s, False)[1]
        c = trace.trace(full, cid, s, False, local)
        late = trace.rank(full, trace.decode(a, n), raw_end)
        row = {}
        for arm, x, v in zip(ARMS, (raw_end, corrected, local), (a, b, c), strict=True):
            key = ("raw" if arm == "full" and same else arm) + "." + str(s)
            if key not in rec["pools"]:
                rec["pools"][key] = trace.pack(v)
            row[arm] = dict(pool=key, answer=int(trace.encode([x])[0]))
        row["raw"]["reranked"] = late
        rec["seeds"].append(row)
    return rec


def file(t, c):
    return OUT / "traces" / t / (c["id"] + ".json")


def one(args):
    tag, c, key, hashes = args
    f = file(tag, c)
    bind = dict(tag=tag, id=c["id"], key=key, hashes=list(hashes))
    if f.exists():
        z = load(f)
        require(z["binding"] == bind and value_digest(z["data"]) == z["hash"], "resume")
        return digest(f)
    p = old.file(tag, c)
    d = old.file(tag, c, "decisions")
    require((digest(p), digest(d)) == hashes, "source changed")
    r, z = load(p), load(d)
    require(
        r["id"] == c["id"] == z["meta"]["id"] and z["meta"]["parent"] == hashes[0],
        "prediction link",
    )
    raw = r["value"]["model"]
    full = vote.project(c["question"], raw)[1]
    require(value_digest(full) == z["overlap"], "row correction")
    data = observe(c["id"], raw, full, z["out"])
    data.update(
        valid=raw is not None,
        changed=raw != full,
        prompt=r["prompt_tokens"],
        tokens=r["completion_tokens"],
    )
    save(f, dict(binding=bind, data=data, hash=value_digest(data)))
    return digest(f)


def replay():
    with worker_lock(OUT / "trace.lock"):
        cs, records, key = setup()
        hashes = {}
        with ProcessPoolExecutor(3) as workers:
            for tag in REPORTS:
                jobs = [(tag, c, key, records[tag][c["id"]]) for c in cs]
                hashes[tag] = {}
                for i, (c, h) in enumerate(
                    zip(cs, workers.map(one, jobs, chunksize=2), strict=True), 1
                ):
                    hashes[tag][c["id"]] = h
                    if i % 60 == 0:
                        print("TRACE", tag, i, flush=True)
        print("SEALED", sealed(OUT / "frozen.json", dict(key=key, hashes=hashes)))


def direct_score(x, pairs, task, optimum):
    """Independent scoring from names and selected bits."""
    require(task in old.COUNT, "task")
    sizes = x.sum(1)
    count = np.zeros(len(x), np.int32)
    for a, b in pairs:
        count += x[:, a] & x[:, b]
    if task == "MVC":
        # count edges among the excluded vertices instead
        excluded = 1 - x
        feasible = np.ones(len(x), dtype=bool)
        for a, b in pairs:
            feasible &= (excluded[:, a] & excluded[:, b]) == 0
    elif task == "MIS":
        feasible = count == 0
    else:
        feasible = count * 2 == sizes * (sizes - 1)
    return feasible, feasible & (sizes == optimum)


def evaluate(c, ref, z):
    n, edges, _ = old.relation(c["question"])
    val = ref["optimum"]
    require(len(z["seeds"]) == (3 if z["valid"] else 0), "seed completeness")
    arms = {a: dict(online=[], oracle=[], feasible=[]) for a in ARMS}
    arms["raw"]["corrected"] = []
    if not z["valid"]:
        for block in arms.values():
            for k in block:
                block[k] = [0] * 3
        return arms
    for t in z["seeds"]:
        for arm, item in t.items():
            codes = trace.unpack(z["pools"][item["pool"]])
            choices = dict(online=item["answer"])
            if arm == "raw":
                choices["corrected"] = item["reranked"]
            obs = trace.outcomes(ref, codes, choices)
            x = trace.decode(codes, n)
            ok, hit = direct_score(x, edges, c["family"], val)
            require(
                np.array_equal(ok, violations(ref["gold"], x).sum(1) == 0),
                "all feasible",
            )
            require(
                np.array_equal(x.sum(1), objective(ref["gold"], x)), "all objectives"
            )
            require(
                obs["oracle"] == hit.any() and obs["feasible"] == ok.any(), "oracle"
            )
            for k, v in choices.items():
                where = codes == v
                require(
                    where.any()
                    and obs[k] == hit[where].all()
                    and obs[k + "_feasible"] == ok[where].all(),
                    "independent selection",
                )
                arms[arm][k].append(obs[k])
            arms[arm]["oracle"].append(obs["oracle"])
            arms[arm]["feasible"].append(obs["online_feasible"])
    return arms


def mark(args):
    tag, c, ref, key, hashes, seal, prev = args
    f = file(tag, c)
    require(digest(f) == seal, "changed trace")
    rec = load(f)
    require(
        rec["binding"] == dict(tag=tag, id=c["id"], key=key, hashes=list(hashes)),
        "trace id",
    )
    z = rec["data"]
    require(value_digest(z) == rec["hash"], "trace hash")
    arms = evaluate(c, ref, z)
    for k, a in (("raw", "raw"), ("overlap", "full")):
        require(
            arms[a]["online"] == prev["hits"][k]
            and arms[a]["feasible"] == prev["feasible"][k],
            "original endpoint flags",
        )
    return dict(
        id=c["id"],
        tag=tag,
        family=c["family"],
        valid=int(z["valid"]),
        changed=int(z["changed"]),
        prompt=z["prompt"],
        tokens=z["tokens"],
        arms=arms,
    )


def test_family(rows):
    tests = {}
    values = [contrast(r) for r in rows]
    for metric in TESTS:
        x = np.asarray([p[metric] for p in values], dtype=int)
        require(x.shape == (len(rows), 3), "paired observations")
        tests[metric] = dict(total=int(x.sum()), **paired(rows, x.mean(axis=1)))
    holm(list(tests.values()))
    return tests


def totals(rows):
    d = dict(n=len(rows), arms={})
    for k in ("valid", "changed", "prompt", "tokens"):
        d[k] = sum(r[k] for r in rows)
    for arm in ARMS:
        d["arms"][arm] = {
            k: sum(sum(r["arms"][arm][k]) for r in rows) for k in rows[0]["arms"][arm]
        }
    return d


def score():
    with worker_lock(OUT / "score.lock"):
        cs, records, key = setup()
        f = OUT / "frozen.json"
        z = load(f)
        require(z["key"] == key and set(z["hashes"]) == set(REPORTS), "complete seal")
        for t in REPORTS:
            require(set(z["hashes"][t]) == set(records[t]), "case coverage")
        p = old.OUT / "references.json"
        require(digest(p) == load(old.MAN)["references"], "reference link")
        refs = load(p)
        result = dict(manifest=key, frozen=digest(f), overall={}, by_task={})
        allrows = []
        with ProcessPoolExecutor(3) as workers:
            for t in REPORTS:
                prior = {
                    a["id"]: a
                    for a in load(old.OUT / "reports" / (t + ".json"))["rows"]
                }
                jobs = [
                    (t, c, refs[i], key, records[t][i], z["hashes"][t][i], prior[i])
                    for c in cs
                    for i in (c["id"],)
                ]
                rows = list(workers.map(mark, jobs, chunksize=3))
                result["overall"][t] = totals(rows)
                result["by_task"][t] = {
                    k: totals([r for r in rows if r["family"] == k]) for k in old.COUNT
                }
                if t == "fresh":
                    result["tests"] = test_family(rows)
                allrows.extend(rows)
                print("SCORED", t, len(rows), flush=True)
        result["rows"] = sealed(OUT / "rows.json", allrows)
        print("RESULT", sealed(OUT / "report.json", result), result["rows"])
        print(result["overall"]["fresh"])
        for k, v in result["tests"].items():
            print(k, v["total"], v["delta"], v["holm"])


def status():
    print(
        "TRACES", {t: len(list((OUT / "traces" / t).glob("r*.json"))) for t in REPORTS}
    )
    for name in ("manifest", "frozen", "rows", "report"):
        print(name, (OUT / (name + ".json")).is_file())


if __name__ == "__main__":
    dict(prepare=prepare, status=status, replay=replay, score=score)[sys.argv[1]]()
