"""Read sealed prospective cuts. Export program coefficients and prefix fingerprints."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import sys

import numpy as np

from .export import dumps, locked, seal
from .verify import check
from experiments.prospective_cuts_v1 import study as s

PANEL = "7855f3dc91f5db3020e5c8dde48b50708c45d00be1432e11cbd4780fcdb322da"
STEMS = (
    "prospective_graphs",
    "prospective_programs",
    "prospective_paths",
    "prospective_tests",
)


def fingerprint(values):
    return hashlib.sha256(np.asarray(values, dtype="<u4").tobytes()).hexdigest()


def signatures(m, graph, seed, trial):
    """Include the free samples as well as both 1,792-point paid sequences."""
    if not m:
        check(not trial["paid"], "absent path")
        return ("", "", "")
    n = len(m["variables"])
    raw = s.reach.t.unpack(trial["paid"]["raw"])
    fixed = s.reach.t.unpack(trial["paid"]["native"])
    expected = s.reach.observe.decode(np.array([trial["end"]["raw"]]), n)[0]
    z = s.reach.observe.trace(m, graph, seed, True, expected.tolist())
    check(
        len(z) == 2640 and np.array_equal(s.reach.old.select_paid(z), raw),
        "recorded path",
    )
    return fingerprint(raw[:1792]), fingerprint(fixed[:1792]), fingerprint(z[:-256])


def extract(task):
    job, expected, item, tokens = task
    tag, c, _ = job
    graph = c["graph"]
    check(
        item["writer"] == tag and item["id"] == c["id"] and item["graph"] == graph,
        "identity",
    )
    check(s.digest(s.filename(job)) == expected, "frozen data")
    data = s.load_runs(job)
    m, _, info = s.read_model(job)
    check(data["info"] == item["info"] == info and info["prompt"] == tokens, "metadata")
    pred = s.load(s.frozen.prediction(s.OUT / tag, c))["value"]["model"]
    writer = "continued" if tag == "fresh" else "sft"
    keys = dict(graph=graph, writer=writer)
    program = dict(
        **keys,
        **info,
        raw_exact=item["draft"],
        corrected_exact=item["exact"],
        program=dumps(pred),
    )
    rows = []
    for v, a, seed in zip(item["trials"], data["trials"], s.SEEDS, strict=True):
        check(v["seed"] == seed, "random stream")
        before, after, all_points = signatures(m, graph, seed, a)
        answers = {k + "_mask": v["answers"][k] for k in ("raw", "late", "native")}
        scores = {k + "_cut": v["scores"][k] for k in ("raw", "late", "native")}
        rows.append(
            dict(
                **keys,
                seed=seed,
                **{k: v[k] for k in s.MEASURES},
                **answers,
                **scores,
                witness=dumps(v["witness"]),
                paid_before=before,
                paid_after=after,
                with_samples=all_points,
            )
        )
    return program, rows


def run(expected_report):
    from transformers import AutoTokenizer

    h = locked(s.LOCK, PANEL)
    _, cs = s.inputs()
    joblist, root = s.sources(cs)
    report = locked(s.OUT / "report.json", expected_report)
    check(report["panel"] == PANEL, "input lock")
    manifest = locked(s.FROZEN, report["tracks"])
    check(all(manifest[k] == v for k, v in root.items()), "source locks")
    masks = locked(s.OUT / "optima.json", report["optima"])
    rows = locked(s.OUT / "rows.json", report["rows"])
    details = s.summarize(rows)
    check(all(details[k] == report[k] for k in details), "published contrasts")
    lookup = {(q["writer"], q["id"]): q for seq in rows.values() for q in seq}
    gs = locked(s.OUT / "graphs.json", h["graphs"])
    ref = locked(s.OUT / "references.json", h["refs"])
    inputs = []
    tok = AutoTokenizer.from_pretrained(
        s.d.panel.b.CHECKPOINTS["fresh"], local_files_only=True
    )
    encoded = [s.d.panel.preflight.encode(tok, c) for c in cs]
    check(s.value_digest(encoded) == h["encoded"], "tokenized requests")
    sizes = {}
    for c, z in zip(cs, encoded, strict=True):
        graph = c["graph"]
        g = gs[graph]
        q = c["id"]
        sizes[q] = len(z)
        inputs.append(
            dict(
                graph=graph,
                source=g["group"],
                source_index=g["index"],
                n=g["n"],
                question=c["question"],
                opt=ref[q]["optimum"],
                masks=dumps(masks[q]),
            )
        )
    tasks = []
    for job in joblist:
        tag, c, _ = job
        q = c["id"]
        tasks.append((job, manifest["hashes"][tag][q], lookup[tag, q], sizes[q]))
    programs, paths = [], []
    with ProcessPoolExecutor(3) as pool:
        for program, results in pool.map(extract, tasks):
            programs.append(program)
            paths.extend(results)
    contrasts = []
    for label, v in details["tests"].items():
        lo, hi = v["ci95"]
        contrasts.append(
            dict(
                test=label,
                delta_pp=100 * v["delta"],
                lo_pp=100 * lo,
                hi_pp=100 * hi,
                p=v["p"],
                holm=v["holm"],
                wins=v["wins"],
                losses=v["losses"],
                better_graphs=v["improved"],
                worse_graphs=v["worse"],
            )
        )
    folder = s.OUT / "audit"
    with s.worker_lock(folder / "export.lock"):
        for name, body in zip(STEMS, (inputs, programs, paths, contrasts), strict=True):
            seal(folder, name, body)


if __name__ == "__main__":
    run(sys.argv[1])
