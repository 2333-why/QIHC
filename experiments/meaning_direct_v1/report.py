"""Join constrained direct answers to the separately frozen predictions and measured tokens."""

import gzip
import json
from collections import Counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from experiments.chain_scale_v1.report import cell_list, paired
from experiments.chain_witness_v1.audit import integrity, rows
from experiments.meaning_pair_v1.report import table
from experiments.meaning_factor_v1 import report as links
from . import design as d, decode as gen
from .design import (
    TESTS,
    TAGS,
    MODES,
    ROOT,
    LOCK,
    N,
    load,
    digest,
    value_digest,
    sealed,
    need,
    worker_lock,
)

PANEL = "eca213d553dc386c89942bdaf2869d60e08e8b106a1e202fe30892e7f09f67f3"
ARCHIVE = ROOT / "pbit_direct.zip"
REPORT = ROOT / "report.json"
TABLES = ROOT / "tables"
BRIDGES = dict(
    immediate="factor2",
    reason="factor4",
    base_immediate="base_factor2",
    base_reason="base_factor4",
)


def unseal():
    meta = load(gen.SOURCES)
    man, spec = d.manifest()
    need(
        digest(LOCK) == PANEL == meta["panel"]
        and digest(gen.PAYLOAD) == meta["payload"],
        "frozen answers",
    )
    data = json.loads(gzip.decompress(gen.PAYLOAD.read_bytes()))
    results = {}
    for j in (0, 1):
        cfg = gen.setup(j)
        files = {}
        block = data[str(j)]
        for tag, mode, batch in gen.batches(spec, j):
            for k in batch:
                rel = f"{tag}/{mode}/{k}.json"
                row = block[rel]
                d.verify(row, spec[k], mode)
                files[rel] = value_digest(
                    dict(
                        config=cfg,
                        tag=tag,
                        mode=mode,
                        id=k,
                        answer=row,
                        hash=value_digest(row),
                    )
                )
                method = mode if tag == "fresh" else "base_" + mode
                need((method, k) not in results, "duplicate answer")
                results[method, k] = row
        need(
            set(files) == set(block)
            and value_digest(dict(config=cfg, files=files)) == meta["jobs"][str(j)],
            "answers match shard",
        )
    need(len(results) == N * 2 * 4, "all responses")
    return spec, results


def grade(spec, results):
    gs, cs = d.inputs()
    with ZipFile(links.OUTPUT) as z:
        checks = integrity(z)
        need(checks["graphs.json"] == load(d.source.LOCK)["graphs"], "same graphs")
        wanted = {r["request"]: r for r in rows(z, "requests")}
        outcomes = {}
        for r in rows(z, "decisions"):
            k = r["request"], int(r["seed"])
            need(k not in outcomes, "duplicate upstream seed")
            outcomes[k] = r
        need(len(wanted) == N * 2 and len(outcomes) == N * 2 * 16, "paired evidence")
        targets = {g: set(a) for g, a in json.loads(z.read("optima.json")).items()}
    prompts = []
    decisions = []
    for c in sorted(cs, key=lambda v: v["id"]):
        k = c["id"]
        g = c["graph"]
        G = gs[g]
        r = wanted[k]
        need(c["question"] == r["question"] and g == r["graph"], "input")
        t = int(r["opposite"])
        h = int(r["group"])
        opt = int(r["optimum"])
        m = len(G["edges"])
        need(
            spec[k]["cost"] == int(r["factor4_prompt"]) + int(r["factor4_output"]),
            "per-request ceiling",
        )
        prompts.append(
            dict(
                request=k,
                graph=g,
                immediate=d.prompt(c, False),
                reason=d.prompt(c, True),
            )
        )
        for arm, view in BRIDGES.items():
            v = results[arm, k]
            direct = sum(x << j for j, x in enumerate(v["decision"]))
            state = direct ^ (h if t else 0)
            cut = d.source.prev.cut(state, G["edges"])
            hit = int(state in targets[g])
            need(cut <= opt and hit == int(cut == opt), "direct hit")
            counterpart = view.removeprefix("base_")
            u = [outcomes[k, z] for z in d.source.SEEDS]
            sig = [int(a[view + "_hit"]) for a in u]
            val = [int(a[view + "_score"]) for a in u]
            usage = int(r[counterpart + "_prompt"]) + int(r[counterpart + "_output"])
            need(
                usage <= v["cost"]
                and (not arm.endswith("reason") or usage == v["cost"]),
                "pair cost",
            )
            row = dict(
                graph=g,
                request=k,
                opposite=t,
                n=G["n"],
                m=m,
                method=arm,
                ceiling=v["cost"],
                prompt=v["prompt"],
                output=v["output"],
                prefix=v["prefix"],
                at_limit=v["at_limit"],
                mask=direct,
                cut=cut,
                optimum=opt,
                hit=hit,
                solver=view,
                solver_tokens=usage,
                solver_hits=sum(sig),
                solver_edges=sum(val),
            )
            decisions.append(row)
    return gs, prompts, decisions


def statistics(graphs, data):
    index = {(r["graph"], r["opposite"], r["method"]): r for r in data}
    need(len(data) == len(index) == N * 2 * len(TESTS), "complete inputs")
    names = sorted(graphs)
    cells = cell_list(graphs)
    need(
        len(set(cells)) == 24 and set(Counter(cells).values()) == {24}, "paired design"
    )
    delta = []
    totals = {}
    for arm in TESTS:

        def field(k):
            return np.array([[index[g, t, arm][k] for t in (0, 1)] for g in names])

        y = field("hit")
        z = field("solver_hits")
        total = field("prompt") + field("output")
        cost = field("solver_tokens")
        m = field("m")
        need(
            np.all((total <= field("ceiling")) & (field("cut") <= field("optimum"))),
            "admissibility",
        )
        delta.append(100 * (z / 16 - y))
        totals[arm] = dict(
            hits=int(y.sum()),
            both=int(np.prod(y, axis=1).sum()),
            percent=float(100 * y.mean()),
            edges=float((100 * field("cut") / m).mean()),
            solver_hits=int(z.sum()),
            solver_percent=float(100 * z.mean() / 16),
            solver_edges=float((100 * field("solver_edges") / (m * 16)).mean()),
            prompt=int(field("prompt").sum()),
            output=int(field("output").sum()),
            tokens=int(total.sum()),
            mean=float(total.mean()),
            at_limit=int(field("at_limit").sum()),
            budget=int(field("ceiling").sum()),
            solver_tokens=int(cost.sum()),
            solver_mean=float(cost.mean()),
            solver_saving=float(100 * (1 - cost.sum() / total.sum())),
            by_meaning=y.sum(0).tolist(),
            by_size=[int(y[field("n") == n].sum()) for n in (15, 21, 27)],
        )
    tests = paired(cells, delta, names=TESTS, seed=154)
    return dict(
        graphs=len(graphs),
        requests=2 * N,
        valid_responses=len(data),
        totals=totals,
        tests=tests,
    )


NOTE = """# Direct switch assignments

Use pbit_factor.zip for the paired questions, groups, graphs, optimum sets,
word queries and program-independent displays. Identical request IDs identify
the same question. Prompts.csv contains the direct request for immediate
or reasoned decoding. In answers.csv each of the 1152 questions has four
outputs. Unprefixed responses use the continued writer. The base_ prefix
removes its adapter. Same left-to-right order for every output, with bit i
of the integer in column mask giving setting i. At binary positions use the
higher of the 0 and 1 token scores (ties select 0). Every bracket and comma
is supplied by the grammar and included in output usage.

Immediate uses the model's non-thinking template. Reasoned decoding reserves
room for the closing marker and a full binary array. It can close earlier.
Column prefix counts the tokens before the closing marker, including two
opening tokens. Total output is prefix plus 2n+3 tokens in this mode. For the
immediate answer output is 2n+1. The ceiling is the paired factor4 total on
that exact request. No solver or reference scores enter direct generation.

For each checkpoint, compare factor2 to immediate and factor4 to reason.
Solver_hits and solver_edges are sums over the 16 stored seeds. A single
direct answer has one score and contributes once. Compute the gap between
the two success rates within request, average over each pair of requests
and resample graph IDs within the 24 strata. Rates and token savings are
in percent, with solver_saving measured against the direct response.
"""


def main():
    with worker_lock(ROOT / "report.lock"):
        spec, data = unseal()
        gs, prompts, decisions = grade(spec, data)
        result = statistics(gs, decisions)
        TABLES.mkdir(exist_ok=True)
        table(TABLES / "prompts.csv", prompts)
        table(TABLES / "answers.csv", decisions)
        (TABLES / "README.md").write_text(NOTE, encoding="utf-8", newline="\n")
        prev = digest(links.OUTPUT)
        sealed(TABLES / "summary.json", dict(factor=prev, **result))
        files = ("prompts.csv", "answers.csv", "summary.json", "README.md")
        hashes = {k: digest(TABLES / k) for k in files}
        rep = dict(
            panel=PANEL,
            source=digest(gen.SOURCES),
            factor=prev,
            hashes=hashes,
            results=result,
        )
        print("REPORT", sealed(REPORT, rep))
        body = "".join(hashes[k] + "  " + k + "\n" for k in files)
        tmp = ARCHIVE.with_suffix(".part")
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for f in (*files, "SHA256SUMS"):
                buf = body.encode() if f == "SHA256SUMS" else (TABLES / f).read_bytes()
                z.writestr(
                    ZipInfo(f, date_time=(2027, 1, 2, 0, 0, 0)),
                    buf,
                    compress_type=ZIP_DEFLATED,
                )
        if ARCHIVE.exists():
            need(digest(ARCHIVE) == digest(tmp), "immutable export")
            tmp.unlink()
        else:
            tmp.replace(ARCHIVE)
        print("ARCHIVE", digest(ARCHIVE), ARCHIVE.stat().st_size)


if __name__ == "__main__":
    main()
