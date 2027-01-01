"""Descriptive decomposition of the paired experiment, from the public CSVs alone."""

import argparse
from collections import Counter, defaultdict
import csv
from io import TextIOWrapper
import json
from zipfile import ZipFile


def rows(z, key):
    with z.open(key + ".csv") as raw:
        yield from csv.DictReader(TextIOWrapper(raw, encoding="utf-8"))


def summary(z):
    graphs = {g["graph"]: g for g in rows(z, "graphs")}
    writers = {"compiler", "sft", "replay", "equal", "fresh"}
    prog = {(r["graph"], r["writer"]): r for r in rows(z, "programs")}
    data = defaultdict(dict)
    for r in rows(z, "returns"):
        d = data[r["graph"], r["writer"]]
        s = int(r["seed"])
        if s in d:
            raise ValueError("duplicate seed")
        d[s] = r
    seeds = range(240301, 240317)
    if not (
        len(graphs) == 576
        and set(prog) == set(data) == {(g, w) for g in graphs for w in writers}
        and all(set(r) == set(seeds) for r in data.values())
    ):
        raise ValueError("scope")

    cells, change, old, exact = (defaultdict(Counter) for _ in range(4))
    for g, graph in graphs.items():
        a, b = (prog[g, w] for w in ("sft", "fresh"))
        ia, ib = (int(f["exact"]) for f in (a, b))
        if not all(r["exact"] == r["interactions"] for r in (a, b)):
            raise ValueError("interactions")
        reason = next(
            (k for k in ("exact", "reversed", "support", "usable") if int(a[k])),
            "abstained",
        )
        c = cells[graph["n"] + "/" + graph["density"]]
        j = change[str(ia) + "->" + str(ib)]
        r = old[reason]
        t = exact[str(ib)]
        x = data[g, "sft"]
        y = data[g, "fresh"]
        z0 = data[g, "compiler"]
        for bucket in (c, j, r, t):
            bucket.update(graphs=1, sft_exact=ia, exact=ib)
        for s in seeds:
            hit = int(y[s]["full_hit"])
            ref = int(x[s]["full_hit"])
            target = int(z0[s]["full_hit"])
            if (ia and x[s]["full_mask"] != z0[s]["full_mask"]) or (
                ib and y[s]["full_mask"] != z0[s]["full_mask"]
            ):
                raise ValueError("compiled return differs on an exact program")
            for bucket in (c, j, r, t):
                bucket.update(full=hit, sft=ref, gain=hit - ref, compiler=target)
            for k in (
                "raw",
                "late",
                "native",
                "local",
                "sample",
                "pre_native",
                "orders",
                "faces",
            ):
                val = int(y[s][k + "_hit"])
                c[k] += val
                t[k] += val
            t["witness"] += int(y[s]["witness"] != "null")
            if ib and (y[s]["faces_hit"] != y[s]["pre_native_hit"]):
                raise ValueError("exact predicted score must choose a best completion")
    if sum(v["gain"] for v in old.values()) != sum(v["gain"] for v in cells.values()):
        raise ValueError("accounting")
    return {
        "by_size_density": cells,
        "exact_change": change,
        "sft_failure": old,
        "corrected": exact,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    a = p.parse_args()
    with ZipFile(a.archive) as z:
        print(json.dumps(summary(z), sort_keys=True, ensure_ascii=False))
