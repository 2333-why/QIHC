"""Recover a preference invariant to label order and replay frozen candidates."""

from concurrent.futures import ProcessPoolExecutor
import math
import sys
import numpy as np

from experiments.semantic_check_v1 import query, study as core
from experiments.binary_language_v1 import frozen
from experiments.contract_feedback_v1.report import canonical
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from qihc.experiment_runtime.storage import save
from . import decode, design as d
from .design import (
    OUT,
    MAN,
    LANES,
    digest,
    load,
    require,
    worker_lock,
    sealed,
    value_digest,
    SEEDS,
)

ARMS = ("structural", "direct", "incumbent", "exchange", "late")


def choices(original, swap, scores):
    require(original in ("pair", "star") and len(scores) == 2, "two orders")
    for s in scores:
        require(len(s) == 2 and all(math.isfinite(v) for v in s), "finite scores")
    margins = [a - b for a, b in scores]
    contrast = (margins[0] - margins[1]) / 2

    def pick(j):
        return "pair" if ((margins[j] >= 0) != bool(j)) else "star"

    return dict(
        structural=original,
        direct=pick(int(swap)),
        incumbent=pick(int(original == "star")),
        exchange=("pair" if contrast > 0 else "star") if contrast else original,
    )


def cost(arm, original, swap, answers):
    if not answers or arm == "structural":
        return 0, 0
    if arm == "direct":
        used = [answers[int(swap)]]
    elif arm == "incumbent":
        used = [answers[int(original == "star")]]
    else:
        require(arm in ("exchange", "late"), "arm")
        used = answers
    return sum(x["prompt"] for x in used), sum(x["generated"] for x in used)


def setup():
    meta, cs = d.inputs()
    keys = []
    files = {}
    for k in LANES:
        part = d.subset(cs, k)
        f = d.folder(k) / "probes/frozen.json"
        obj = load(f)
        refs, key = frozen.manifest(d.folder(k), d.config(k), part)
        require(
            key == obj["key"] and refs.keys() == obj["hashes"].keys(),
            "probe identities",
        )
        keys.append(dict(**key, probes=digest(f)))
        files.update({i: (ph, obj["hashes"][i]) for i, ph in refs.items()})
    require(len(files) == len(cs), "lane union")
    return meta, cs, files, dict(manifest=digest(MAN), lanes=keys)


def models(c, files, code):
    ph, qh = files
    pred, m, z, prompts = decode.plan(c, ph)
    f = decode.probe(c)
    require(digest(f) == qh, "response hash")
    info = load(f)
    answers = info["responses"]
    require(
        info["binding"] == decode.binding(c, ph, code, prompts)
        and len(answers) == len(prompts),
        "probe binding",
    )
    programs = dict.fromkeys(ARMS[:-1], m)
    rule = dict.fromkeys(programs)
    if z:
        require(all(a["generated"] == 1 and a["prompt"] > 0 for a in answers), "cost")
        rule = choices(z["current"], c["swap"], [a["scores"] for a in answers])
        for k, t in rule.items():
            programs[k] = query.change(m, z, t)
    return programs, rule, answers, pred


def path(c):
    return OUT / "decisions" / (c["id"] + ".json")


def replay(programs, g):
    # The previous trajectory routine uses its 'witness' slot for the late score.
    # Only the role of that slot is reused. No witness answers enter this study.
    z = dict(programs)
    z["witness"] = z.pop("exchange")
    data = core.evaluate(z, g)
    for obj in [data["keys"], *data["seeds"]]:
        obj["exchange"] = obj.pop("witness")
    return data


def bound(c, files, key):
    return dict(id=c["id"], files=list(files), version=key)


def decide(args):
    c, files, key, code = args
    f = path(c)
    b = bound(c, files, key)
    if f.is_file():
        r = load(f)
        require(
            r["binding"] == b and value_digest(r["data"]) == r["hash"],
            "decision resume",
        )
    else:
        programs, _, _, _ = models(c, files, code)
        data = replay(programs, c["graph"])
        save(f, dict(binding=b, data=data, hash=value_digest(data)))
    return digest(f)


def run():
    with worker_lock(OUT / "run.lock"):
        h, cs, files, key = setup()
        args = [(c, files[c["id"]], key, h["code"]) for c in cs]
        hashes = {}
        with ProcessPoolExecutor(3) as pool:
            for c, v in zip(cs, pool.map(decide, args, chunksize=2), strict=True):
                hashes[c["id"]] = v
                if len(hashes) % 24 == 0:
                    print("REPLAY", len(hashes), flush=True)
        print(
            "FROZEN",
            sealed(OUT / "decisions/frozen.json", dict(key=key, hashes=hashes)),
        )


def mark(args):
    c, files, key, code, sha, ref = args
    f = path(c)
    require(digest(f) == sha, "frozen decision")
    item = load(f)
    data = item["data"]
    programs, rule, answers, pred = models(c, files, code)
    valid = int(programs["structural"] is not None)
    require(
        item["binding"] == bound(c, files, key)
        and value_digest(data) == item["hash"]
        and data["keys"] == {k: value_digest(v) for k, v in programs.items()}
        and len(data["seeds"]) == valid * len(SEEDS),
        "program binding",
    )
    pools = {k: core.timing.unpack(v) for k, v in data["pools"].items()}
    arms = {}
    for arm in ARMS:
        a = "exchange" if arm == "late" else arm
        inp, out = cost(arm, rule["structural"], c["swap"], answers)
        u = dict(
            match=int(canonical(programs[a]) == canonical(ref["gold"])),
            interpretation=rule[a],
            extras=inp,
            generated=out,
            hits=[],
            covered=[],
            feasible=[],
            decision=[],
        )
        for i in range(len(SEEDS)):
            decision = None
            y = dict(x=0, x_feasible=0, oracle=0)
            if valid:
                po = data["seeds"][i][arm]
                decision = po["answer"]
                y = core.timing.outcomes(ref, pools[po["pool"]], dict(x=decision))
            u["hits"].append(y["x"])
            u["covered"].append(y["oracle"])
            u["feasible"].append(y["x_feasible"])
            u["decision"].append(decision)
        arms[arm] = u
    return dict(
        **{
            k: c[k]
            for k in ("id", "graph", "template", "lane", "style", "family", "swap")
        },
        valid=valid,
        eligible=int(bool(answers)),
        answers=answers,
        objective=ref["optimum"],
        prompt=pred["prompt_tokens"],
        tokens=pred["completion_tokens"],
        arms=arms,
    )


def totals(rows):
    fields = ("valid", "eligible", "prompt", "tokens")
    out = {k: sum(r[k] for r in rows) for k in fields}
    out.update(n=len(rows), arms={})
    for arm in ARMS:
        out["arms"][arm] = {
            k: sum(int(np.sum(r["arms"][arm][k])) for r in rows)
            for k in ("hits", "covered", "feasible", "match", "extras", "generated")
        }
    return out


def compare(rows, key):
    units = sorted({r[key] for r in rows})
    require(len(units) == {"graph": 72, "template": 12}[key], "sampling units")
    tests = {}
    for name, (arm, other, metric) in d.TESTS.items():
        mats = []
        for u in units:
            x = [
                np.atleast_1d(r["arms"][arm][metric])
                - np.atleast_1d(r["arms"][other][metric])
                for r in rows
                if r[key] == u
            ]
            mats.append(np.concatenate(x))
        a = np.array(mats)
        require(
            a.shape
            == (len(units), 288 * (1 if metric == "match" else 3) // len(units)),
            "unit balance",
        )
        stat = paired([dict(id=str(i)) for i in units], a.mean(axis=1))
        tests[name] = dict(
            total=int(a.sum()),
            wins=int((a > 0).sum()),
            losses=int((a < 0).sum()),
            **stat,
        )
    holm(list(tests.values()))
    return tests


def score():
    with worker_lock(OUT / "score.lock"):
        h, cs, files, key = setup()
        f = OUT / "decisions/frozen.json"
        z = load(f)
        require(
            z["key"] == key and files.keys() == z["hashes"].keys(), "decision identity"
        )
        require(digest(OUT / "references.json") == h["refs"], "reference hash")
        refs = load(OUT / "references.json")
        items = [
            (c, files[c["id"]], key, h["code"], z["hashes"][c["id"]], refs[c["id"]])
            for c in cs
        ]
        with ProcessPoolExecutor(3) as pool:
            rows = list(pool.map(mark, items, chunksize=2))
        tests = compare(rows, "graph")
        require(list(tests) == h["tests"], "fixed tests")
        report = dict(
            **key,
            decisions=digest(f),
            rows=sealed(OUT / "rows.json", rows),
            overall=totals(rows),
            tests=tests,
            wording=compare(rows, "template"),
            by_style={
                s: totals([r for r in rows if r["style"] == s]) for s in d.STYLES
            },
            by_task={
                s: totals([r for r in rows if r["family"] == s]) for s in d.old.TYPES
            },
        )
        print("RESULT", sealed(OUT / "report.json", report))
        print(report["overall"])
        for name, r in tests.items():
            print(name, r["total"], r["delta"], r["holm"])


def status():
    def progress(folder):
        return (len(list(folder.glob("nh*.json"))), (folder / "frozen.json").is_file())

    for lane in LANES:
        a = d.folder(lane)
        print(
            lane,
            "predictions",
            *progress(a / "predictions"),
            "probes",
            *progress(a / "probes"),
        )
    print(
        "decisions",
        *progress(OUT / "decisions"),
        "report",
        (OUT / "report.json").is_file(),
    )


if __name__ == "__main__":
    dict(replay=run, score=score, status=status)[sys.argv[1]]()
