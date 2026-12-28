"""Export the cited E005 report snapshots without loading predictions or model weights."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path


DOCS = Path(__file__).resolve().parents[2] / "docs/experiments/E005_posttraining"
SNAPSHOTS = {
    20261225: (46, 47, 48),
    20261228: (56, 62, 64, 65),
    20261229: (66, 67, 68, 69, 70),
}
PRIMARY = {
    46: "real",
    47: "real",
    48: "real",
    64: "fresh_post",
    65: "gibbs",
    66: "aligned",
    68: "gibbs",
    69: "merged",
    70: "conditional",
}
FAMILIES = ("KP", "MIS", "MVC", "MAXCUT", "MCP", "MDS")


def included(exp, group):
    if exp == 70:
        return True
    if exp < 50:
        return group in {"confirm", "confirm_nonKP"}
    if exp == 56:
        return group == "evaluation"
    if group in {"evaluation", "public", "shift", "mutag", "MSRC_21"}:
        return True
    if exp == 64:
        return group in {
            "dev",
            "evaluation_scale",
            "evaluation_without_MAXCUT",
        } or group in {f"{g}_{k}" for g in ("evaluation", "public") for k in FAMILIES}
    return False


def collect():
    results, effects = [], []
    for day, ids in SNAPSHOTS.items():
        for exp in ids:
            eid = f"E005-1.{exp}"
            path = DOCS / f"{eid}_report_{day}_001.json"
            data = json.loads(path.read_bytes())
            seeds = data.get("seeds", [17, 29, 43])
            groups = data.get("groups", {"MSRC_21": data})
            if exp == 70:
                groups = {
                    f"{k}_active_{stage}": dict(n=g["n"], **g[stage])
                    for k, g in groups.items()
                    for stage in ("pre", "final")
                }
            for group, g in groups.items():
                if not included(exp, group):
                    continue
                n = g.get("n", g.get("cases"))
                common = dict(
                    experiment=eid,
                    group=group,
                    problems=n,
                    seeds=" ".join(map(str, seeds)),
                    source=path.name,
                )
                score = {}
                hits = {}
                runs = n * len(seeds)
                by_seed = g.get("by_seed", {})
                for name, arm in sorted(g.get("scores", g.get("counts")).items()):
                    if exp == 68:
                        h, f = arm["optimal"], arm["feasible"]
                    elif exp == 69:
                        # All output covers include a feasible deterministic starting option.
                        h, f = arm["hits"], runs
                    else:
                        h, f = arm[:2]
                    if not 0 <= h <= f <= runs:
                        raise ValueError((eid, group, name, h, f))
                    seed_hits = (
                        arm["by_seed"] if exp in (68, 69) else by_seed.get(name, [])
                    )
                    if seed_hits and (
                        sum(seed_hits) != h or len(seed_hits) != len(seeds)
                    ):
                        raise ValueError((eid, group, name, seed_hits))
                    hits[name] = h
                    quality = arm["quality"] if exp in (68, 69) else None
                    score[name] = quality if exp == 68 else h / runs
                    deterministic = (exp, name) in {
                        (64, "exact"),
                        (68, "min_degree"),
                        (69, "anchor"),
                    }
                    if deterministic and (
                        h % len(seeds) or f % len(seeds) or len(set(seed_hits)) > 1
                    ):
                        raise ValueError((eid, group, name, "deterministic repeat"))
                    factor = len(seeds) if deterministic else 1
                    ms = (
                        g.get("timing", {})
                        .get(name, {})
                        .get("quartiles_ms", ["", "", ""])
                    )
                    results.append(
                        dict(
                            **common,
                            arm=name,
                            paired_runs=runs,
                            hits=h,
                            feasible=f,
                            hit_pct=round(100 * h / runs, 6),
                            feasible_pct=round(100 * f / runs, 6),
                            cover_quality_pct=(
                                "" if quality is None else round(100 * quality, 6)
                            ),
                            deterministic_repeat=int(deterministic),
                            distinct_trials=runs // factor,
                            distinct_hits=h // factor,
                            seed_hits=" ".join(map(str, seed_hits)),
                            time_ms_q25=ms[0],
                            time_ms_median=ms[1],
                            time_ms_q75=ms[2],
                        )
                    )
                for key, cmp in sorted(g.get("contrasts", {}).items()):
                    if exp in (56, 62):
                        left, right = key.split("-")
                    elif exp == 67:
                        left, right = cmp["left"], cmp["right"]
                    else:
                        left, right = PRIMARY[exp], key
                    delta = score[left] - score[right]
                    if not isclose(delta, cmp["delta"], abs_tol=1e-10):
                        raise ValueError((eid, group, left, right, delta, cmp["delta"]))
                    if (
                        exp != 68
                        and "wins" in cmp
                        and cmp["wins"] - cmp["losses"] != hits[left] - hits[right]
                    ):
                        raise ValueError((eid, group, left, right, "unpaired counts"))
                    low, high = cmp["ci95"]
                    effects.append(
                        dict(
                            **common,
                            left=left,
                            right=right,
                            metric="cover_quality" if exp == 68 else "optimal_hit",
                            delta_pp=round(100 * delta, 6),
                            ci95_low_pp=round(100 * low, 6),
                            ci95_high_pp=round(100 * high, 6),
                            wins=cmp.get("wins", ""),
                            losses=cmp.get("losses", ""),
                            improved_problems=cmp.get("improved", ""),
                            worse_problems=cmp.get("worse", ""),
                            p=cmp["p"],
                            p_holm=cmp.get("holm", ""),
                        )
                    )
    return results, effects


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    results, effects = collect()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("paper_results", results), ("paired_effects", effects)):
        with (args.output / (name + ".csv")).open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
