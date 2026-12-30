"""Independent checks of frozen outcomes using only masks and numeric edges."""

import json
import os
from pathlib import Path
from experiments.semantic_check_v1.audit import (
    read,
    enumerate_graph,
    labels,
    require,
    pool,
)

ARMS = {"structural", "direct", "incumbent", "exchange", "late"}


def outcomes(data, row, valid, best):
    require(
        set(row["arms"]) == ARMS and len(data["seeds"]) == (3 if row["valid"] else 0),
        "paths",
    )
    pools = {k: pool(v, len(valid)) for k, v in data["pools"].items()}
    total = 0
    for arm, r in row["arms"].items():
        for j in range(3):
            got = (r["decision"][j], r["feasible"][j], r["hits"][j], r["covered"][j])
            if not row["valid"]:
                require(got == (None, 0, 0, 0), "invalid parse")
                continue
            z = data["seeds"][j][arm]
            if arm == "late":
                require(
                    z["pool"] == data["seeds"][j]["structural"]["pool"], "same pool"
                )
            x = z["answer"]
            codes = pools[z["pool"]]
            require(x in codes, "membership")
            expected = (x, int(valid[x]), int(best[x]), int(best[codes].any()))
            require(got == expected, "decision")
            total += expected[-1]
    return total


def audit(folder):
    r = json.loads((folder / "report.json").read_bytes())
    m = read(folder / "manifest.json", r["manifest"])
    gs = read(folder / "graphs.json", m["graphs"])
    cs = read(folder / "cases.json", m["cases"])
    refs = read(folder / "references.json", m["refs"])
    dec = read(folder / "decisions/frozen.json", r["decisions"])
    records = read(folder / "rows.json", r["rows"])
    rows = {v["id"]: v for v in records}
    require(
        len(gs) == 72
        and len(cs) == len(records) == len(rows) == 288
        and set(rows) == {v["id"] for v in cs} == set(refs) == set(dec["hashes"]),
        "study size",
    )
    seen = nsets = paths = 0
    for g, item in gs.items():
        questions = [c for c in cs if c["graph"] == g]
        require(
            {(c["family"], c["style"]) for c in questions}
            == {(f, s) for f in ("MVC", "MDS") for s in ("select", "open")},
            "factorial",
        )
        table = enumerate_graph(item["n"], item["edges"])
        nsets += 1 << item["n"]
        for c in questions:
            require(
                json.loads(c["question"].splitlines()[-1])
                == {"undirected edges": item["edges"]},
                "edges",
            )
            cid = c["id"]
            row = rows[cid]
            require(
                all(
                    row[k] == c[k]
                    for k in ("family", "style", "graph", "template", "lane")
                ),
                "identity",
            )
            valid, size, v = labels(table, c["family"])
            good = valid & (size == v)
            x = refs[cid]["x"]
            require(
                len(x) == item["n"]
                and set(x) <= {0, 1}
                and v == row["objective"] == refs[cid]["optimum"]
                and good[sum(a << j for j, a in enumerate(x))],
                "optimum",
            )
            data = read(folder / "decisions" / (cid + ".json"), dec["hashes"][cid])[
                "data"
            ]
            seen += outcomes(data, row, valid, good)
            paths += 3 * len(ARMS)
        del table, valid, size, good
    return dict(
        graphs=len(gs),
        requests=len(rows),
        subsets=nsets,
        paths=paths,
        seen=seen,
        rows=r["rows"],
    )


if __name__ == "__main__":
    base = Path(
        os.environ.get("QIHC_BASE", "/inspire/hdd/global_user/czxs25210022/why")
    )
    print(json.dumps(audit(base / "results" / "E005-1.130_order"), sort_keys=True))
