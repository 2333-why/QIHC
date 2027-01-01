"""Compute paired hits using the new language judgments and unchanged graph archive."""

from collections import Counter
import gzip
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import numpy as np

from experiments.chain_scale_v1.report import paired
from experiments.meaning_pair_v1.report import table
from experiments.meaning_scope_v1 import crossed as cx, report as scope
from . import design as d, decode as gpu, tokens
from .design import digest, load, sealed, value_digest, need, TAGS, ROOT

PANEL = "f0e493018c4543047de96d50adcb8d6be194a6cef7530e62df8b4b391e0ef641"
TARGET = ROOT / "tables"
REPORT = ROOT / "report.json"
OUTPUT = ROOT / "pbit_policy.zip"
ARMS = ("state", "full", "rule", "short")
DEN = 1152 * 16 * 12288


def payload(meta, cs):
    src = load(gpu.SOURCES)
    need(
        digest(d.LOCK) == PANEL == src["panel"] and digest(gpu.RAW) == src["payload"],
        "bindings",
    )
    data = json.loads(gzip.decompress(gpu.RAW.read_bytes()))
    inputs = json.loads(gzip.decompress(tokens.TARGET.read_bytes()))
    need(set(src["files"]) == set(data) == set(TAGS), "all networks")
    for lane, tags in d.LANES.items():
        vocab, tab = inputs[str(lane)]
        for tag in tags:
            r = data[tag]
            f = src["files"][tag]
            need(
                f["spec"] == gpu.bind(lane, tag)
                and value_digest(r) == f["entries"]
                and set(r["table"]) == set(tab)
                and set(r["lookup"]) == {c["id"] for c in cs},
                "score binding",
            )
            need(
                dict(
                    model=meta["models"][str(lane)]["model"],
                    **d.prev.spec((vocab, r["lookup"], tab)),
                )
                == meta["models"][str(lane)],
                "token ledger",
            )
            need(
                all(
                    r["table"][h][0] == len(v[0]) and value_digest(v[0]) == h
                    for h, v in tab.items()
                ),
                "lengths",
            )
    return data


def parse(txt):
    # Parse only the two explicitly supplied map rows. No policy labels.
    pattern = r"Plan ([AB]) maps zero to ([a-z]+) and one to ([a-z]+)\."
    rows = re.findall(pattern, txt)
    need(len(rows) == 2 and set(k for k, _, _ in rows) == {"A", "B"}, "tables")
    m = {k: [a, b] for k, a, b in rows}
    need(m["A"] == m["B"][::-1] and len(set(m["A"])) == 2, "opposites")
    return m


def decide(txt, values):
    m = parse(txt)

    def gap(k):
        _, l, r = values[k]
        return r - l

    def fees(*keys):
        return sum(values[k][0] for k in keys), len(keys)

    # The table reader consumes only the choice, never the true plan.
    both = "full_yes", "full_no"
    cut = "rule_yes", "rule_no"
    bits = {
        "full": int(gap(both[0]) > gap(both[1])),
        "rule": int(gap(cut[0]) > gap(cut[1])),
        "short": int(gap(cut[0]) > 0),
    }
    order = sorted(m["A"])
    state = int(gap("state1") > gap("state0"))
    result = {"state": (order[state], -1, *fees("state1", "state0"))}
    for arm, keys in (("full", both), ("rule", cut), ("short", cut[:1])):
        plan = bits[arm]
        result[arm] = (m["AB"[plan]][1], plan, *fees(*keys))
    return result


def responses(cs, raw):
    queries = []
    decisions = []
    local = {}
    for c in cs:
        key = c["id"]
        for k in d.MODES:
            prompt, labels = d.ask(c, k)
            row = dict(id=key, query=k, prompt=prompt, left=labels[0], right=labels[1])
            for t in TAGS:
                h = raw[t]["lookup"][key][k]
                n, a, b = raw[t]["table"][h]
                (
                    row[t + "_input"],
                    row[t + "_tokens"],
                    row[t + "_left"],
                    row[t + "_right"],
                ) = (h, n, a, b)
            queries.append(row)
        for t in TAGS:
            r = raw[t]
            obs = {k: r["table"][r["lookup"][key][k]] for k in d.MODES}
            for arm, (word, plan, n, cost) in decide(c["tables"], obs).items():
                decisions.append(
                    dict(
                        id=key,
                        tag=t,
                        arm=arm,
                        state_at_one=word,
                        plan=plan,
                        prompt=n,
                        completion=cost,
                    )
                )
                local[tuple(c["settings"]), arm + "_" + t] = (word, n, cost)
    return queries, decisions, local


def panel(cs, local):
    ids = {tuple(r["settings"]): r["id"] for r in cs}
    rows = []
    layout = []
    for i, (p, q) in enumerate(d.grid()):
        # The last choice on Q varies fastest. Put truth 0 first for the
        # subsequent objective calculation irrespective of presentation order.
        f, w, x, o, y, _ = p
        a = x ^ y
        b = q[2] ^ q[4]
        truth = a ^ b
        names = d.old.NAMES[w]
        rows.append(dict(pair=i // 2, style=f, p=ids[p], q=ids[q], truth=truth))
        layout.append((i // 2, truth, p, q, names[a], names[b]))
    need(
        len(layout) == 12288 and len({(i, t) for i, t, *_ in layout}) == 12288,
        "truth coverage",
    )
    info, preds = {}, {}
    for tag in TAGS:
        for arm in ARMS:
            k = arm + "_" + tag
            a = preds[k] = np.zeros((6144, 2), int)
            counts = Counter()
            for i, t, p, q, pc, qc in layout:
                x, xn, xm = local[p, k]
                y, yn, ym = local[q, k]
                v = a[i, t] = int(x != y)
                counts["prompt"] += xn + yn
                counts["completion"] += xm + ym
                counts["p"] += int(x == pc)
                counts["q"] += int(y == qc)
                counts["correct"] += int(v == t)
            counts["patterns"] = np.bincount(
                2 * a[:, 0] + a[:, 1], minlength=4
            ).tolist()
            counts["cost"] = (counts["prompt"] + counts["completion"]) / 12288
            info[k] = dict(counts)
    return rows, preds, info


def graph_data():
    r = scope.replica
    need(digest(scope.NUMERIC) == d.PARENT, "unchanged archive")
    with ZipFile(scope.NUMERIC) as z:
        r.integrity(z)
        graphs = json.loads(z.read("settings.json"))
        proof = json.loads(z.read("optima.json"))
        strata = r.certify(graphs, proof)
        h, fees = r.records(z, graphs, proof)
    return h, strata, (fees["fresh"]["prompt"] + fees["fresh"]["completion"]) / 1152


def evaluate(preds, info, h, strata, writer):
    mat = scope.utility(h)
    graph = cx.scores(h)
    for k, a in mat.items():
        need(np.array_equal(a.ravel(), 2 * graph[k].sum(0)), "graph accounting")
    total, pergraph = {}, {}

    def add(k, which, bits):
        a, b = bits.T
        total[k] = mat[which][a, b].reshape(32, 192)
        pergraph[k] = cx.crossed(graph[which], bits, 32)

    for k, bits in preds.items():
        add(k, "early", bits)
    for k in mat:
        if k != "early":
            add(k, k, preds["rule_fresh"])
    delta, blocks = {}, {}
    for name in d.TESTS:
        if "_" in name:
            rhs = "state_" + name.split("_")[1]
            lhs = name
        else:
            lhs, rhs = "rule_fresh", name
        delta[name] = 3 * (total[lhs] - total[rhs])
        blocks[name] = pergraph[lhs] - pergraph[rhs]
    tests = paired([0] * 32, list(delta.values()), list(d.TESTS), seed=163)
    for k, v in tests.items():
        v["delta"] *= 100 / (6 * 36864)
        v["ci"] = [w * 100 / (6 * 36864) for w in v["ci"]]
    crossed = cx.summaries(blocks, strata, tests)
    hits = {k: float(v.sum() * 0.5) for k, v in total.items()}
    return dict(
        styles=32,
        pairs=6144,
        requests=12288,
        local=3072,
        graphs=1152,
        seeds=16,
        denominator=DEN,
        reader=info,
        writer=writer,
        tokens={k: writer + m["cost"] for k, m in info.items()},
        totals=hits,
        percent={k: v * 100 / DEN for k, v in hits.items()},
        tests=tests,
        crossed=crossed,
    )


NOTE = """# Which switch plan is in effect?

Each local question has two explicit tables and two notes. A request pairs a
P question with a Q question. Each pair of requests swaps only the Q notes.
Neither reader sees its counterfactual. In questions.json settings are style,
lexicon, index of the output of plan A at setting one, first plan in the
notes, active plan and role. P and A have index zero. The bank and
manifest use UTF-8. decisions.csv contains the submitted local decisions.
The compiler looks up the state at setting one under a selected plan.
Inequality of the two returned words gives the predicted relative bit.

In queries.csv, use the gap between the right and left logits. State asks
for the two outputs. Choose the later word if state1 exceeds state0.
Full and rule choose B if the gap for the active question is greater than
that for the excluded question. Rule hides both tables. Short asks only the
active question with the tables hidden, choosing B on a positive gap.
Tokens.json.gz carries all three vocabularies and the token sequences with
both label IDs, keyed by the input digest. Prompts with the same token IDs
are charged repeatedly. Each query charges one output token.

Use pbit_replication.zip for the fixed graph objectives and decisions.
Order the two choices in each pair by true relation 0 then 1. The pattern
counts are 00,01,10,11. Each pattern selects two returns per graph and seed.
Reference, split and common-direction scores follow the replication.
Six controls reuse rule_fresh. Compare four rule and four full readers to
state, then compare rule_fresh to late, split and adaptive. The graphs_won
and graphs_lost fields count groups of expressions. Each group contains
192 pairs. Use paired two-sided flips and bootstrap over 32 groups,
10000 draws, seed 163 and Holm over the eleven primary comparisons.
Crossed gives sensitivity to resampling graphs and expressions together.
"""


def package(stats):
    files = {p.name: p for p in (d.BANK, d.LOCK, gpu.SOURCES, tokens.TARGET)}
    for f in (
        "requests.csv",
        "queries.csv",
        "decisions.csv",
        "summary.json",
        "README.md",
    ):
        files[f] = TARGET / f
    checks = {k: digest(f) for k, f in files.items()}
    result = dict(
        panel=PANEL,
        parent=d.PARENT,
        checks=checks,
        analysis=digest(Path(__file__)),
        results=stats,
    )
    print("REPORT", sealed(REPORT, result))
    sha = "".join(f"{h}  {k}\n" for k, h in checks.items())
    tmp = OUTPUT.with_suffix(".part")
    with ZipFile(tmp, "w") as w:
        for k in (*files, "SHA256SUMS"):
            data = files[k].read_bytes() if k in files else sha.encode("ascii")
            w.writestr(
                ZipInfo(k, (2027, 1, 2, 0, 0, 0)), data, compress_type=ZIP_DEFLATED
            )
    if OUTPUT.exists():
        need(digest(OUTPUT) == digest(tmp), "preserve evidence")
        tmp.unlink()
    else:
        tmp.replace(OUTPUT)
    print("RELEASE", digest(OUTPUT), OUTPUT.stat().st_size)


def main():
    with d.worker_lock(ROOT / "score.lock"):
        meta, cs = d.inputs()
        raw = payload(meta, cs)
        queries, decisions, local = responses(cs, raw)
        requests, pred, info = panel(cs, local)
        stats = evaluate(pred, info, *graph_data())
        TARGET.mkdir(exist_ok=True)
        for k, v in (
            ("requests", requests),
            ("queries", queries),
            ("decisions", decisions),
        ):
            table(TARGET / (k + ".csv"), v)
        sealed(TARGET / "summary.json", stats)
        (TARGET / "README.md").write_text(NOTE, encoding="utf-8", newline="\n")
        package(stats)


if __name__ == "__main__":
    main()
