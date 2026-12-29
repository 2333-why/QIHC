"""E005-1.123. Replay without references, then score the sealed archives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import zlib, base64
import numpy as np

from experiments.blind_transfer_v1 import common as base, replay as prior
from experiments.contract_feedback_v1.projection import project
from experiments.contract_feedback_v1.archive import require
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from .observe import trace, encode, decode, rank, outcomes

ROOT = base.BASE / "results"
OUT = ROOT / "E005-1.123_timing"
MAN = "82a6882d6ac1fe79f2c5f3285c369782d551327c4492825df38de1b772c16fcb"
PINS = {
    "q32": "5f0f6dd5836c49c7e860921dcd89ffc6453402f5deb94ef8606df83ee1a60d78",
    "sft": "eeb7451cd8b1557c194ff201704140bb69c39d289f3fa52aefb3af9112bb4dea",
    "llama": "92c5487f71eac2104d86f7612e2dccbce8f080257f6d265419ed4212ffd73f5c",
    "s17": "17e5286c043328c85e9e6a99e99430f24c1ddba795ddafb168e461d8d1144bef",
    "s29": "734fe1a22623c1ae53327482ccaebb5337c2b2c818dd47c9c6b566412a091893",
    "s43": "89aa9548871d77723edaa891bff7882dd753383d854089d3184d892f57961388",
}
PANELS = {
    "q32": ["q32"],
    "sft": ["sft"],
    "llama": ["llama"],
    "q4": ["s17", "s29", "s43"],
}
ARMS = {
    "raw": ("raw", True),
    "full": ("post", True),
    "raw_local": ("raw", False),
    "local": ("post", False),
}
SELECTORS = ("online", "draft", "corrected")
NWORKERS = 3


def files(tag):
    if tag == "llama":
        r = ROOT / "E005-1.101_llama/guided"
        return r / "predictions", r / "decisions", r / "report.json"
    r = base.OUT if tag in ("q32", "sft") else ROOT / "E005-1.78_student" / tag[1:]
    a = {"sft": "sft", "q32": "fresh"}.get(tag, "guided")
    return r / "predictions" / a, r / "decisions" / a, r / "reports" / (a + ".json")


def inputs():
    require(digest(base.MAN) == MAN, "input revision")
    _, cs = base.inputs()
    cs = [c for c in cs if c["dataset"] == "novel"]
    require(len(cs) == len(set(c["id"] for c in cs)) == 432, "question set")
    return cs


def header(tag, cs):
    p, d, r = files(tag)
    require(digest(r) == PINS[tag], "report changed " + tag)
    meta = load(r)
    bound = meta.get("bound", meta)
    pm = p / "frozen.json"
    dm = d / "frozen.json"
    require(
        digest(dm) == bound.get("decisions", bound.get("source")), "decision manifest"
    )
    pp, dd = load(pm), load(dm)
    bind = dd.get("binding", dd.get("lock"))
    require(
        bind["solver"] == prior.version() and bind["seeds"] == list(base.SEEDS),
        "solver revision",
    )
    require(
        digest(pm) in (bind.get("predictions"), bind.get("tables"), bind.get("source")),
        "inference manifest",
    )
    require(
        set(dd["hashes"]) == set(pp["hashes"])
        and set(c["id"] for c in cs) <= set(dd["hashes"]),
        "hash coverage",
    )
    return pp, dd, dict(source=MAN, pred=digest(pm), dec=digest(dm), report=digest(r))


def version():
    here = Path(__file__).parent
    repo = here.parents[1]
    return value_digest(
        [
            prior.version(),
            {f: digest(here / (f + ".py")) for f in ("observe", "study")},
            {
                f: digest(repo / ("experiments/" + f + ".py"))
                for f in (
                    "local_probes_v1/control",
                    "decision_audit_v1/policies",
                    "paper_v1/score",
                    "feedback_routing_v1/score",
                )
            },
        ]
    )


def prepare(cs):
    h = {t: header(t, cs)[2] for t in PINS}
    v = dict(code=version(), inputs=h, ids=value_digest([c["id"] for c in cs]))
    print("READY", prior.sealed(OUT / "ready.json", v), flush=True)
    return value_digest(v)


def pack(z):
    return base64.b64encode(
        zlib.compress(z.astype("<u4", copy=False).tobytes(), 3)
    ).decode("ascii")


def unpack(s):
    z = np.frombuffer(zlib.decompress(base64.b64decode(s, validate=True)), dtype="<u4")
    require(z.size in (2048, 2640), "pool size")
    return z


def capture(c, m, decision):
    cid = c["id"]
    y, kind = project(c["question"], m)
    require(
        decision["kind"] == kind and decision["model"] == value_digest(y), "projection"
    )
    n = len(c["variable_names"])
    require(m is None or len(m["variables"]) == n, "variable order")
    pools, choices = {}, {}
    for arm, (phase, guided) in ARMS.items():
        a = m if phase == "raw" else y
        choices[arm] = []
        for j, s in enumerate(base.SEEDS):
            end = decision["out"][arm][j]
            if a is None:
                require(end is None, "invalid program")
                choices[arm].append(None)
                continue
            key = arm + "." + str(s)
            if phase == "post" and y == m:
                raw = choices["raw" if guided else "raw_local"][j]
                require(raw["online"] == int(encode([end])[0]), "identical program")
                choices[arm].append(raw)
                continue
            z = trace(a, cid, s, guided, end)
            pools[key] = pack(z)
            x = decode(z, n)
            first = rank(m, x, end)
            second = rank(y, x, end) if m != y else first
            choices[arm].append(
                dict(
                    pool=key,
                    online=int(encode([end])[0]),
                    draft=first,
                    corrected=second,
                )
            )
    return dict(
        id=cid, kind=kind, family=c["family"], n=n, choices=choices, pools=pools
    )


def record(tag, c):
    return OUT / tag / "traces" / (c["id"] + ".json")


def one(a):
    tag, c, v, h1, h2 = a
    f = record(tag, c)
    cid = c["id"]
    p, d, _ = files(tag)
    p, d = p / (cid + ".json"), d / (cid + ".json")
    key = dict(plan=v, prediction=h1, decision=h2)
    require(digest(p) == h1 and digest(d) == h2, "prediction/decision drift")
    if f.is_file():
        r = load(f)
        require(r["binding"] == key and r["id"] == cid, "resume")
        require(value_digest(r["data"]) == r["hash"], "trace integrity")
        return digest(f)
    row, decision = load(p), load(d)
    require(
        row["case_id"] == decision["case"] == cid and decision["prediction"] == h1,
        "id or link",
    )
    data = capture(c, row["value"]["model"], decision)
    save(f, dict(id=cid, binding=key, data=data, hash=value_digest(data)))
    return digest(f)


def replay(cs, v):
    hashes = {}
    with ProcessPoolExecutor(NWORKERS) as pool:
        for tag in PINS:
            ph, dh, _ = header(tag, cs)
            tasks = [
                (tag, c, v, ph["hashes"][c["id"]], dh["hashes"][c["id"]]) for c in cs
            ]
            hs = {}
            for i, (c, h) in enumerate(
                zip(cs, pool.map(one, tasks, chunksize=2), strict=True), 1
            ):
                hs[c["id"]] = h
                if i % 72 == 0:
                    print("REPLAY", tag, i, flush=True)
            hashes[tag] = hs
            print(
                "LOCK",
                tag,
                prior.sealed(OUT / tag / "frozen.json", dict(plan=v, hashes=hs)),
                flush=True,
            )
    print(
        "FROZEN",
        prior.sealed(OUT / "frozen.json", dict(plan=v, hashes=hashes)),
        flush=True,
    )


def mark(a):
    tag, c, h, ref, old = a
    f = record(tag, c)
    require(digest(f) == h, "archive changed")
    data = load(f)["data"]
    require(
        data["id"] == old["id"] == c["id"] and data["kind"] == old["kind"],
        "audit alignment",
    )
    pools = data.pop("pools")
    output = {}
    for arm, items in data.pop("choices").items():
        scored = []
        for j, z in enumerate(items):
            if z is None:
                obs = {
                    k: 0
                    for k in [
                        "size",
                        "unique",
                        "oracle",
                        "feasible",
                        *SELECTORS,
                        *[a + "_feasible" for a in SELECTORS],
                    ]
                }
            else:
                obs = outcomes(
                    ref, unpack(pools[z["pool"]]), {k: z[k] for k in SELECTORS}
                )
            require(
                obs["online"] == old["hits"][arm][j]
                and obs["online_feasible"] == old["feasible"][arm][j],
                "score drift",
            )
            require(
                obs["online"] <= obs["oracle"]
                and obs["corrected"] <= obs["oracle"]
                and obs["draft"] <= obs["oracle"],
                "oracle",
            )
            scored.append(obs)
        require(len(scored) == 3, "search seeds")
        output[arm] = {k: [v[k] for v in scored] for k in scored[0]}
    return dict(**data, arms=output)


def assemble(rows, tags, arm, field):
    return np.hstack(
        [np.asarray([v["arms"][arm][field] for v in rows[t]], dtype=int) for t in tags]
    )


def contrast(cs, a, b):
    require(a.shape == b.shape and len(cs) == len(a), "paired dimensions")
    require(np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all(), "binary outcome")
    diff = a - b
    return dict(
        left=int(a.sum()),
        right=int(b.sum()),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        per_seed=diff.sum(0).tolist(),
        **paired([{"id": c["id"]} for c in cs], diff.mean(1)),
    )


def summarize(cs, rows):
    require(set(rows) == set(PINS), "missing snapshot")
    for tag in rows:
        require([r["id"] for r in rows[tag]] == [c["id"] for c in cs], "pair order")
    primary, other = [], []
    panels = {}
    for name, tags in PANELS.items():

        def col(arm, k):
            return assemble(rows, tags, arm, k)

        full = col("full", "online")
        controls = {
            "without_feedback": col("raw", "oracle"),
            "without_guidance": col("local", "oracle"),
            "late": col("raw", "corrected"),
        }
        if name == "q32":
            controls["without_continuation"] = assemble(rows, ["sft"], "full", "oracle")
        tests = {k: contrast(cs, full, z) for k, z in controls.items()}
        (primary if name == "q32" else other).extend(tests.values())
        totals = {}
        for arm in ARMS:
            totals[arm] = {
                k: int(col(arm, k).sum()) for k in rows[tags[0]][0]["arms"][arm]
            }

        def split(field):
            out = {}
            for t in tags:
                for r in rows[t]:
                    u = out.setdefault(
                        str(r[field]),
                        dict(
                            n=0,
                            early_only=0,
                            oracle_only=0,
                            raw=0,
                            early=0,
                            upper=0,
                            late=0,
                        ),
                    )
                    m = r["arms"]
                    y = np.array(m["full"]["online"])
                    z = np.array(m["raw"]["oracle"])
                    u["n"] += 3
                    u["raw"] += sum(m["raw"]["online"])
                    u["early"] += int(y.sum())
                    u["upper"] += int(z.sum())
                    u["late"] += sum(m["raw"]["corrected"])
                    u["early_only"] += int((y > z).sum())
                    u["oracle_only"] += int((y < z).sum())
            return out

        panels[name] = dict(
            totals=totals,
            tests=tests,
            n=full.size,
            kind=split("kind"),
            family=split("family"),
            size=split("n"),
        )
    require(len(primary) == 4 and len(other) == 9, "multiplicity")
    holm(primary)
    holm(other)
    return panels


def score(cs, v):
    snap = OUT / "frozen.json"
    frozen = load(snap)
    require(
        frozen["plan"] == v and set(frozen["hashes"]) == set(PINS), "plan or panels"
    )
    for tag, hs in frozen["hashes"].items():
        require(set(hs) == {c["id"] for c in cs}, "incomplete archives")
        require(
            load(OUT / tag / "frozen.json") == dict(plan=v, hashes=hs), "nested lock"
        )
    p = base.OUT / "references.json"
    require(digest(p) == load(base.MAN)["references"], "reference drift")
    refs = load(p)
    rows = {}
    with ProcessPoolExecutor(NWORKERS) as proc:
        for t, hs in frozen["hashes"].items():
            header(t, cs)
            old = {r["id"]: r for r in load(files(t)[2])["rows"]}
            tasks = [(t, c, hs[c["id"]], refs[c["id"]], old[c["id"]]) for c in cs]
            rows[t] = list(proc.map(mark, tasks, chunksize=4))
            print("SCORED", t, len(rows[t]), flush=True)
    summary = summarize(cs, rows)
    h = prior.sealed(OUT / "rows.json", rows)
    report = dict(plan=v, archive=digest(snap), rows=h, panels=summary)
    print("REPORT", prior.sealed(OUT / "report.json", report), h)
    for t, x in summary.items():
        for k, r in x["tests"].items():
            print(
                t,
                k,
                r["left"],
                r["right"],
                r["wins"],
                r["losses"],
                round(100 * r["delta"], 3),
                r["holm"],
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("status", "prepare", "replay", "score"))
    opt = ap.parse_args()
    if opt.action == "status":
        for t in PINS:
            print(
                t,
                len(list((OUT / t / "traces").glob("*.json"))),
                (OUT / t / "frozen.json").exists(),
            )
        print("scored", (OUT / "report.json").exists())
        return
    with worker_lock(OUT / "worker.lock"):
        cs = inputs()
        v = prepare(cs)
        if opt.action == "replay":
            replay(cs, v)
        elif opt.action == "score":
            score(cs, v)


if __name__ == "__main__":
    main()
