"""Cross the locked response panel with the frozen 1.159 graph decisions."""

import gzip
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from experiments.chain_scale_v1.report import paired
from experiments.meaning_pair_v1.report import table
from experiments.meaning_replication_v1 import audit as replica
from experiments.meaning_replication_v1.design import ROOT as PRIOR
from . import design as d, decode as g
from .design import ROOT, TAGS, QUERY, digest, value_digest, load, need, sealed

PANEL = "4a0a1def1e0d7dfba959457f21f762a08b5f64dc1126bbb0f1da8ee49afd411a"
NUMERIC = PRIOR / "pbit_replication.zip"
ARMS = dict(direct=QUERY[:4], both=QUERY[4:8], only=QUERY[8:])
N = 1152 * 16
DEN = N * d.COUNT
OUT = ROOT / "tables"
REPORT = ROOT / "report.json"
RELEASE = ROOT / "pbit_scope.zip"


def ordered(obj, cs):
    # The transfer used sorted JSON keys. Recover the generator's iteration
    # order to check both original byte digests without changing any values.
    lookup, tab = obj["lookup"], obj["table"]
    need(
        set(obj) == {"lookup", "table"}
        and set(lookup) == {c["id"] for c in cs}
        and all(set(row) == set(QUERY) for row in lookup.values())
        and {h for row in lookup.values() for h in row.values()} == set(tab),
        "coverage",
    )
    return dict(
        lookup={c["id"]: {k: lookup[c["id"]][k] for k in QUERY} for c in cs},
        table={k: tab[k] for k in sorted(tab, key=lambda h: (tab[h][0], h))},
    )


def raw_outputs(meta, cs):
    src = load(g.SOURCES)
    need(
        digest(d.LOCK) == PANEL == src["panel"] and digest(g.RAW) == src["payload"],
        "source",
    )
    raw = json.loads(gzip.decompress(g.RAW.read_bytes()))
    need(set(src["files"]) == set(raw) == set(TAGS), "network set")
    for lane, tags in d.LANES.items():
        model = meta["models"][str(lane)]
        for tag in tags:
            info = src["files"][tag]
            rows = ordered(raw[tag], cs)
            need(
                info["protocol"] == g.binding(lane, tag)
                and len(info["frozen"]) == 64
                and value_digest(rows) == info["entries"]
                and value_digest(rows["lookup"]) == model["lookup"]
                and len(rows["table"]) == model["distinct"] == 52224,
                "panel binding",
            )
            for h, r in rows["table"].items():
                need(
                    len(h) == 64
                    and len(r) == 3
                    and type(r[0]) is int
                    and 0 < r[0] <= model["max_tokens"]
                    and all(map(math.isfinite, r[1:])),
                    "measured tokens and logits",
                )
    return raw


def decisions(gap):
    out = {"direct": (-1, -1, int(gap["d11"] + gap["d00"] > gap["d10"] + gap["d01"]))}
    for arm, prefix in (("both", ""), ("only", "only")):
        p, q = [int(gap[prefix + i + "1"] > gap[prefix + i + "0"]) for i in "PQ"]
        out[arm] = (p, q, p ^ q)
    return out


def queries(cs, raw):
    records = {}
    choices = []
    prompt_map = []
    for c in cs:
        key = c["id"]
        ref = dict(id=key)
        for k in QUERY:
            text, labels = d.ask(c, k)
            pid = value_digest([text, list(labels)])
            row = dict(query=pid, prompt=text, left=labels[0], right=labels[1])
            for tag in TAGS:
                h = raw[tag]["lookup"][key][k]
                a, b, e = raw[tag]["table"][h]
                (
                    row[tag + "_input"],
                    row[tag + "_length"],
                    row[tag + "_left"],
                    row[tag + "_right"],
                ) = (h, a, b, e)
            need(row == records.setdefault(pid, row), "same prompt")
            ref[k] = pid
        prompt_map.append(ref)
        for tag in TAGS:
            obs = {k: raw[tag]["table"][raw[tag]["lookup"][key][k]] for k in QUERY}
            gap = {k: r[2] - r[1] for k, r in obs.items()}
            for arm, (p, q, y) in decisions(gap).items():
                choices.append(
                    dict(
                        id=key,
                        tag=tag,
                        arm=arm,
                        p=p,
                        q=q,
                        choice=y,
                        prompt=sum(obs[k][0] for k in ARMS[arm]),
                        completion=4,
                    )
                )
    need(len(records) == 52224, "distinct prompts")
    return list(records.values()), prompt_map, choices


def reader(cs, choices):
    n = len(cs)
    need(n == 6144 and len(choices) == n * len(TAGS) * len(ARMS), "decision panel")
    t = np.array([c["truth"] for c in cs])
    names = [d.old.NAMES[c["settings"][1]] for c in cs]
    p = np.array(
        [c["settings"][-1] ^ int(a > b) for c, (a, b) in zip(cs, names, strict=True)]
    )
    q = p ^ t
    need(
        all(
            c["settings"][0] == i // 192
            and c["settings"][1] == (i // 32) % 6
            and t[i] == i % 2
            for i, c in enumerate(cs)
        ),
        "cross",
    )
    idx = np.arange(n)
    views, metrics = {}, {}
    for tag in TAGS:
        for k in ARMS:
            rows = [r for r in choices if r["tag"] == tag and r["arm"] == k]
            need([r["id"] for r in rows] == [c["id"] for c in cs], "order")
            a, b, y = np.asarray([[r[i] for i in ("p", "q", "choice")] for r in rows]).T
            u = views[k + "_" + tag] = y.reshape(32, 96, 2)
            cost = sum(r["prompt"] + r["completion"] for r in rows)
            m = metrics[k + "_" + tag] = dict(
                cost=cost / n,
                correct=int((y == t).sum()),
                counts=np.bincount(
                    (u[:, :, 0] * 2 + u[:, :, 1]).ravel(), minlength=4
                ).tolist(),
                ties=int((u[:, :, 0] == u[:, :, 1]).sum()),
            )
            if k == "direct":
                continue
            need(np.array_equal(a ^ b, y), "parity")
            okp, okq = a == p, b == q
            m.update(
                p=int(okp.sum()),
                q=int(okq.sum()),
                joint=int((okp & okq).sum()),
                flip_p=int((a != a[idx ^ 1]).sum()),
                flip_q=int((b != b[idx ^ 3]).sum()),
            )
            if k == "only":
                need(not (m["flip_p"] or m["flip_q"]), "unrelated clause")
                x, z, w = [v.reshape(32, 6, 32).sum(2) for v in (okp, okq, y == t)]
                need(
                    np.array_equal(w * 32, x * z + (32 - x) * (32 - z)),
                    "conditional product",
                )
        m = metrics["both_" + tag]["cost"]
        need(metrics["only_" + tag]["cost"] < m, "lower input cost")
    return metrics, views


def frozen():
    need(digest(NUMERIC) == d.PARENT, "1.159")
    with ZipFile(NUMERIC) as z:
        replica.integrity(z)
        graphs = json.loads(z.read("settings.json"))
        proof = json.loads(z.read("optima.json"))
        replica.certify(graphs, proof)
        h, fees = replica.records(z, graphs, proof)
    return h, (fees["fresh"]["prompt"] + fees["fresh"]["completion"]) / 1152


def utility(h):
    # Each cell is twice a count to represent the balanced split exactly.
    scores = {
        k: np.zeros((2, 2), np.int64)
        for k in ("early", "sft", "raw", "sample", "late", "adaptive", "split")
    }
    for a, b in np.ndindex(2, 2):

        def hits(k, l, writer="fresh"):
            u = h[writer]
            return u[k][..., 0] + u[l][..., 1]

        def common(i):
            def field(j):
                return "early" + str(i) if i == j else f"late{i}{j}"

            return hits(field(a), field(b))

        def split(i):
            return hits(f"split{i}{a}", f"split{i}{b}")

        for name in ("early", "sft", "raw", "sample"):
            stem = "early" if name == "sft" else name
            scores[name][a, b] = (
                2
                * hits(
                    stem + str(a), stem + str(b), "sft" if name == "sft" else "fresh"
                ).sum()
            )
        scores["late"][a, b] = 2 * common(0).sum()
        scores["adaptive"][a, b] = 2 * np.maximum(common(0), common(1)).sum()
        scores["split"][a, b] = (split(0) + split(1)).sum()
        if a == b:
            need(scores["early"][a, b] <= scores["adaptive"][a, b], "common direction")
    return scores


def summarize(reader_stats, views, h, fee):
    matrices = utility(h)
    totals = {}
    for name, bits in views.items():
        totals[name] = matrices["early"][bits[..., 0], bits[..., 1]]
    ref = views["only_fresh"]
    for k, mat in matrices.items():
        if k != "early":
            totals[k] = mat[ref[..., 0], ref[..., 1]]
    diff = {}
    for k in d.TESTS:
        tag = k.split("_")[1] if "_" in k else "fresh"
        # A factor of three makes the average over 96 pairs dyadic. This
        # preserves exact sign-flip ties even with integer half-split counts.
        diff[k] = 3 * (totals["only_" + tag] - totals[k])
    tests = paired([0] * 32, list(diff.values()), list(d.TESTS), seed=162)
    lo = {}
    for k, stat in tests.items():
        scale = 100 / (3 * 4 * N)
        stat["delta"] *= scale
        stat["ci"] = [v * scale for v in stat["ci"]]
        v = diff[k].mean(1) * scale
        lo[k] = [float((v.sum() - v.max()) / 31), float((v.sum() - v.min()) / 31)]
    hits = {k: float(v.sum() / 2) for k, v in totals.items()}
    return dict(
        styles=32,
        pairs=3072,
        requests=d.COUNT,
        graphs=1152,
        seeds=16,
        denominator=DEN,
        writer=fee,
        reader=reader_stats,
        totals=hits,
        percent={k: v * 100 / DEN for k, v in hits.items()},
        utility={k: (v / 2).tolist() for k, v in matrices.items()},
        tests=tests,
        without_one_style=lo,
        tokens={k: fee + r["cost"] for k, r in reader_stats.items()},
    )


NOTE = """# Display-rule scope study

Use pbit_replication.zip for the unchanged programs, optimum certificates
and returned masks. Read questions.json in consecutive pairs. Truth 0 and 1
refer to equal or opposite displays at a common setting. Settings give the
template pair, word pair, two first settings, order of the lines and index of
P's display at one. The indices of words use the order in the protocol.

Map identifiers in prompts.csv to queries.csv. For each model use right minus
left logit. For direct, compare d11 + d00 against d01 + d10. For both, take
the exclusive or of P1 > P0 and Q1 > Q0. For only, do this with the four
columns prefixed by only. Each method pays for the entire input and one
output token on every call, even for matching input hashes. Changes to
the irrelevant mapping leave the setting and relevant words unchanged.
Flip counts include both directions of each such swap.

Utility gives paired optimal hits for predictions (row, column) on a
truth-0 and truth-1 request. For each graph and seed, use the chosen
field of answers.csv and the objective of the actual request. A blank
answer contributes zero. For adaptive take the larger of the two common
direction totals before aggregating over graphs and seeds. For split take
the mean over the two schedules. All systems use the same continued
writer except the SFT ablation. The last six controls use only_fresh.

Tests compare only to both and direct within each reader, then only_fresh
to late, split and adaptive. Template pairs are the 32 units, each contains
96 pairs of requests. The graph and seed panel stays fixed. In each test
graphs_won and graphs_lost count template pairs and trials counts request
pairs. Intervals are pointwise, p uses two-sided flips. Seed 162,
10000 replicates, Holm correction across all eleven tests.
"""


def package(meta):
    paths = {v.name: v for v in (d.LOCK, d.QUESTIONS, g.SOURCES)}
    for name in (
        "queries.csv",
        "prompts.csv",
        "decisions.csv",
        "summary.json",
        "README.md",
    ):
        paths[name] = OUT / name
    checks = {k: digest(p) for k, p in paths.items()}
    result = dict(
        panel=PANEL,
        parent=d.PARENT,
        checks=checks,
        analysis=digest(Path(__file__)),
        results=meta,
    )
    print("REPORT", sealed(REPORT, result))
    part = RELEASE.with_suffix(".part")
    lines = "".join(f"{h}  {name}\n" for name, h in checks.items())
    with ZipFile(part, "w", ZIP_DEFLATED) as z:
        for name in (*paths, "SHA256SUMS"):
            data = lines.encode() if name == "SHA256SUMS" else paths[name].read_bytes()
            z.writestr(
                ZipInfo(name, date_time=(2027, 1, 2, 0, 0, 0)),
                data,
                compress_type=ZIP_DEFLATED,
            )
    if RELEASE.exists():
        need(digest(RELEASE) == digest(part), "preserve archive")
        part.unlink()
    else:
        part.replace(RELEASE)
    print("RELEASE", digest(RELEASE), RELEASE.stat().st_size)


def main():
    with d.worker_lock(ROOT / "score.lock"):
        meta, cs = d.inputs()
        raw = raw_outputs(meta, cs)
        rows, mapping, choices = queries(cs, raw)
        metrics, views = reader(cs, choices)
        h, fee = frozen()
        stats = summarize(metrics, views, h, fee)
        OUT.mkdir(exist_ok=True)
        for name, rs in (
            ("queries", rows),
            ("prompts", mapping),
            ("decisions", choices),
        ):
            table(OUT / (name + ".csv"), rs)
        sealed(OUT / "summary.json", stats)
        (OUT / "README.md").write_text(NOTE, encoding="utf-8", newline="\n")
        package(stats)


if __name__ == "__main__":
    main()
