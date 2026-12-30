"""Freeze both new searches and reranking before opening original optima."""

from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np

from qihc.experiment_runtime.storage import save
from experiments.contract_feedback_v1.report import canonical
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from . import query, decode, design as d
from .design import (
    OUT,
    MAN,
    prev,
    frozen,
    load,
    digest,
    value_digest,
    worker_lock,
    require,
    sealed,
    SEEDS,
)

timing = prev.timing
replay = prev.replay
ARMS = ("structural", "witness", "direct")


def setup():
    h, cs = d.inputs()
    files, key = frozen.manifest(OUT, d.config(), cs)
    pf = OUT / "probes/frozen.json"
    a = load(pf)
    require(a["key"] == key and set(files) == set(a["hashes"]), "probe files")
    return (
        h,
        cs,
        files,
        a["hashes"],
        dict(key=key, probes=digest(pf), manifest=digest(MAN)),
    )


def models(c, ph, ah):
    p, base, z, questions = decode.plan(c, ph)
    f = decode.probe_file(c)
    require(digest(f) == ah, "probe hash")
    data = load(f)
    b = data["binding"]
    require(
        b
        == dict(
            id=c["id"],
            prediction=ph,
            code=load(MAN)["code"],
            questions=value_digest(questions),
        ),
        "probe binding",
    )
    responses = data["responses"]
    require(set(questions) == set(responses), "probe completeness")
    programs = dict.fromkeys(ARMS, base)
    choices = {}
    for k, a in responses.items():
        require(
            a["tokens"] == 1
            and a["answer"] == d.LABELS[k][int(a["logits"][1] > a["logits"][0])],
            "answer",
        )
        choice = query.choose(k, a["answer"], z, c["swap"])
        choices[k] = choice
        programs[k] = query.change(base, z, choice)
    return p, programs, z, responses, choices


def traced(m, g, s):
    f = replay.block(m)
    end = (
        replay.finish(m, f, g, s, False)
        if f is not None
        else replay.policy(m, g, s, False)[0]
    )
    return end, timing.trace(m, g, s, True, end)


def evaluate(programs, g):
    base = programs["structural"]
    keys = {k: value_digest(v) for k, v in programs.items()}
    if base is None:
        return dict(keys=keys, pools={}, seeds=[])
    n = len(base["variables"])
    pools = {}
    seeds = []
    for s in SEEDS:
        chosen = {}
        memo = {}
        for k, m in programs.items():
            tag = keys[k]
            if tag not in memo:
                end, codes = traced(m, g, s)
                u = tag + "." + str(s)
                pools[u] = timing.pack(codes)
                memo[tag] = (
                    end,
                    codes,
                    dict(pool=u, answer=int(timing.encode([end])[0])),
                )
            chosen[k] = memo[tag][2]
        end, states, _ = memo[keys["structural"]]
        late = timing.rank(programs["witness"], timing.decode(states, n), end)
        chosen["late"] = dict(pool=chosen["structural"]["pool"], answer=late)
        seeds.append(chosen)
    return dict(keys=keys, pools=pools, seeds=seeds)


def path(c):
    return OUT / "decisions" / (c["id"] + ".json")


def decide(args):
    c, a, b, key = args
    p = path(c)
    bind = dict(id=c["id"], prediction=a, answer=b, version=key)
    if p.exists():
        z = load(p)
        require(z["binding"] == bind and z["hash"] == value_digest(z["data"]), "resume")
    else:
        _, programs, _, _, _ = models(c, a, b)
        data = evaluate(programs, c["graph"])
        save(p, dict(binding=bind, hash=value_digest(data), data=data))
    return digest(p)


def run():
    with worker_lock(OUT / "run.lock"):
        _, cs, files, answers, key = setup()
        tasks = [(c, files[c["id"]], answers[c["id"]], key) for c in cs]
        hashes = {}
        with ProcessPoolExecutor(3) as pool:
            for j, (c, v) in enumerate(
                zip(cs, pool.map(decide, tasks, chunksize=2), strict=True), 1
            ):
                hashes[c["id"]] = v
                if j % 24 == 0:
                    print("REPLAY", j, flush=True)
        print(
            "FROZEN",
            sealed(OUT / "decisions/frozen.json", dict(key=key, hashes=hashes)),
        )


def mark(args):
    c, ph, ah, key, ch, ref = args
    require(digest(path(c)) == ch, "changed trajectory")
    p, programs, z, answers, choices = models(c, ph, ah)
    row = load(path(c))
    data = row["data"]
    require(
        row["binding"] == dict(id=c["id"], prediction=ph, answer=ah, version=key)
        and row["hash"] == value_digest(data)
        and data["keys"] == {k: value_digest(m) for k, m in programs.items()},
        "record binding",
    )
    require(
        len(data["seeds"]) == (len(SEEDS) if programs["structural"] else 0), "seeds"
    )
    result = {}
    for k in (*ARMS, "late"):
        a = "witness" if k == "late" else k
        y = dict(
            hits=[],
            covered=[],
            feasible=[],
            decision=[],
            match=int(canonical(programs[a]) == canonical(ref["gold"])),
            extras=answers.get(a, {}).get("prompt", 0),
            generated=answers.get(a, {}).get("tokens", 0),
            interpretation=choices.get(a, z["current"] if z else None),
        )
        for i in range(len(SEEDS)):
            if not data["seeds"]:
                w = dict(x=0, x_feasible=0, oracle=0)
                code = None
            else:
                pick = data["seeds"][i][k]
                code = pick["answer"]
                w = timing.outcomes(
                    ref, timing.unpack(data["pools"][pick["pool"]]), dict(x=code)
                )
            y["hits"].append(w["x"])
            y["feasible"].append(w["x_feasible"])
            y["covered"].append(w["oracle"])
            y["decision"].append(code)
        result[k] = y
    return dict(
        id=c["id"],
        graph=c["graph"],
        family=c["family"],
        template=c["template"],
        valid=int(programs["structural"] is not None),
        eligible=int(z is not None),
        swap=c["swap"],
        prompt=p["prompt_tokens"],
        tokens=p["completion_tokens"],
        off=z["off"] if z else [],
        answers=answers,
        current=z["current"] if z else None,
        arms=result,
        objective=ref["optimum"],
    )


def compare(rows, key):
    pairs = dict(
        hit=("structural", "hits"),
        match=("structural", "match"),
        direct=("direct", "hits"),
        late=("late", "hits"),
    )
    out = {}
    units = sorted({r[key] for r in rows})
    for k, (other, metric) in pairs.items():
        diffs = []
        for u in units:
            vals = []
            for r in rows:
                if r[key] == u:
                    a, b = [
                        np.atleast_1d(r["arms"][t][metric]) for t in ("witness", other)
                    ]
                    vals.extend((a - b).tolist())
            diffs.append(vals)
        mat = np.asarray(diffs, dtype=int)
        require(
            mat.shape
            == (len(units), len(rows) * (1 if metric == "match" else 3) // len(units)),
            "cluster shape",
        )
        test = paired([dict(id=str(u)) for u in units], mat.mean(axis=1))
        out[k] = dict(
            total=int(mat.sum()),
            wins=int((mat > 0).sum()),
            losses=int((mat < 0).sum()),
            **test,
        )
    holm(list(out.values()))
    return out


def totals(rows):
    a = {k: sum(r[k] for r in rows) for k in ("valid", "eligible", "prompt", "tokens")}
    a.update(n=len(rows), arms={})
    for k in (*ARMS, "late"):
        x = [r["arms"][k] for r in rows]
        a["arms"][k] = {
            j: sum(int(np.sum(i[j])) for i in x)
            for j in ("match", "hits", "covered", "feasible", "extras", "generated")
        }
    return a


def report():
    with worker_lock(OUT / "score.lock"):
        h, cs, files, ans, key = setup()
        f = OUT / "decisions/frozen.json"
        z = load(f)
        require(key == z["key"] and set(files) == set(z["hashes"]), "lock")
        require(digest(OUT / "references.json") == h["refs"], "changed reference")
        refs = load(OUT / "references.json")
        tasks = [
            (c, files[c["id"]], ans[c["id"]], key, z["hashes"][c["id"]], refs[c["id"]])
            for c in cs
        ]
        with ProcessPoolExecutor(3) as pool:
            rows = list(pool.map(mark, tasks, chunksize=3))
        tests = compare(rows, "graph")
        require(list(tests) == h["tests"], "locked tests")
        body = dict(
            **key,
            decisions=digest(f),
            rows=sealed(OUT / "rows.json", rows),
            overall=totals(rows),
            by_task={t: totals([r for r in rows if r["family"] == t]) for t in d.TYPES},
            tests=tests,
            wording=compare(rows, "template"),
        )
        print("RESULT", sealed(OUT / "report.json", body), body["rows"])
        print(body["overall"])
        for k, v in tests.items():
            print(k, v["total"], v["delta"], v["holm"])


def status():
    for s in ("predictions", "probes", "decisions"):
        print(
            s,
            len(list((OUT / s).glob("nu*.json"))),
            (OUT / s / "frozen.json").is_file(),
        )
    print("report", (OUT / "report.json").is_file())


if __name__ == "__main__":
    dict(replay=run, score=report, status=status)[sys.argv[1]]()
