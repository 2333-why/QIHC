"""Verify each raw optimum bound and each credited lift decision without a solver."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from experiments.scale_transfer_v1.audit import (
    Source,
    check,
    evaluate,
    generate,
    matchings,
    pinned_inputs,
    sha,
)
from experiments.scale_matched_v1.audit import graphs as rewired, unique
from .certificate import D, TYPES, bound, drafts, value


def load_bounds(src, cert):
    proofs = unique(
        cert.rows("scale_raw_certificates"), lambda r: (r["template"], r["mode"])
    )
    result = {}
    for t, data in drafts(src):
        caps = []
        for mode in TYPES:
            p = proofs.pop((t, mode))
            bits = int(p["base_mask"])
            check(value(data, bits) == int(p["base_value"]), "base witness score")
            num = bound(data, bits, json.loads(p["integer_coefficients"]), mode)
            check(D == int(p["denominator"]) and num == int(p["numerator"]), "ceiling")
            caps.append(num)
        result[t] = caps
    check(not proofs and len(result) == 72, "proof coverage")
    return result


def original(src):
    base = pinned_inputs(src)
    wiring = matchings(src, base)
    for meta in src.rows("scale_graphs"):
        if meta["source"] == "lift":
            edges, _ = generate(meta, None, base, wiring)
            yield meta["instance"], int(meta["vertices"]), edges


def trials(src, caps):
    expected = {
        (t, k, s)
        for t in caps
        for k in (1, 16, 128, 512, 1024)
        for s in ((101, 211, 307) if k == 1024 else (17, 29, 43))
    }
    result = []
    for kind, clock, ms, seeds, collection in [
        ("scale", "solver", 2000, (17, 29, 43), original),
        ("matched", "inclusive", 25, (101, 211, 307), rewired),
    ]:
        rows = unique(
            (
                r
                for r in src.rows(kind + "_points")
                if r["instance"].startswith("v")
                and r["clock"] == clock
                and int(r["cap_ms"]) == ms
                and r["method"] == "heat"
            ),
            lambda r: (r["instance"], int(r["seed"])),
        )
        ids = {z["decision_key"] for z in rows.values()}
        masks = {}
        for v in src.rows(kind + "_decisions"):
            key = v["sha256"]
            if key in ids:
                bits = bytes.fromhex(v["packed"])
                check(sha(bits) == key and key not in masks, "decision identity")
                masks[key] = bits
        check(set(masks) == ids, "decision set")
        for name, n, edges in collection(src):
            t, kstr = name.split("x")
            k = int(kstr)
            m = len(edges[0])
            upper = min(caps[t]) * k // D
            weak = caps[t][0] * k // D
            for s in seeds:
                expected.remove((t, k, s))
                row = rows.pop((name, s))
                key = row["decision_key"]
                model, cut, _ = evaluate(masks[key], n, edges, True)
                check(
                    cut == int(row["cut"]) and model == int(row["model_value"]),
                    "lift answer",
                )
                result.append(
                    dict(
                        template=t,
                        copies=k,
                        seed=s,
                        clock=clock,
                        cap_ms=ms,
                        decision_key=key,
                        edges=m,
                        cut=cut,
                        score_only_upper=weak,
                        raw_upper=upper,
                        strict=int(cut > upper),
                        margin=cut - upper,
                    )
                )
        check(not rows, "unexpected measurements")
    check(not expected and len(result) == 1080, "all positions")
    yield from sorted(result, key=lambda r: (r["copies"], r["template"], r["seed"]))


def summary(data):
    report = {}
    for k in (1, 16, 128, 512, 1024):
        rows = [r for r in data if r["copies"] == k]
        by = defaultdict(int)
        for x in rows:
            by[x["template"]] += x["strict"]
        check(len(by) == 72 and len(rows) == 216, "sample")

        def mean(col):
            return float(
                sum(Fraction(100 * y[col], y["edges"]) for y in rows) / len(rows)
            )

        report[str(k)] = dict(
            raw_upper_pct=mean("raw_upper"),
            corrected_pct=mean("cut"),
            lower_gap_pp=mean("margin"),
            strict=sum(by.values()),
            any_seed=sum(v > 0 for v in by.values()),
            all_seeds=sum(v == 3 for v in by.values()),
            score_only_strict=sum(v["cut"] > v["score_only_upper"] for v in rows),
        )
    return report


def verify(src, cert):
    caps = load_bounds(src, cert)
    measured = list(trials(src, caps))
    check(
        [{k: str(v) for k, v in row.items()} for row in measured]
        == list(cert.rows("scale_raw_limits")),
        "comparison table",
    )
    return summary(measured)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--certificates", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            verify(Source(args.evidence), Source(args.certificates or args.evidence)),
            indent=2,
        )
    )
