"""Check the local proof in the paper from the same released programs and cuts."""

from collections import Counter, defaultdict
from zipfile import ZipFile
from statistics import median
import argparse
import json

from .audit import rows, integrity, need, signed, DATA

EXAMPLE = "z411"
K = 4096


def verify(writers, scale, witness):
    with ZipFile(writers) as w, ZipFile(scale) as sc, ZipFile(witness) as z:
        integrity(w)
        need(integrity(sc)["graphs.json"] == DATA, "graph list")
        integrity(z)
        gs = json.loads(sc.read("graphs.json"))
        cert = json.loads(z.read("certificates.json"))
        g = gs[EXAMPLE]
        raw = next(
            r
            for r in rows(w, "programs")
            if r["graph"] == EXAMPLE and r["writer"] == "fresh"
        )
        b, pairs = signed(raw, g)[0]
        edges = [(u, v) for u, v, val in pairs]
        deg = Counter(i for p in edges for i in p)
        linear = {i: v - deg[i] for i, v in enumerate(b) if v != deg[i]}
        need(
            g["n"] == 27 == len(edges)
            and [list(x) for x in edges] == g["edges"]
            and all(val == -2 for i, j, val in pairs),
            "cut term",
        )
        need(
            linear == {10: -1, 15: -1, 19: 1, 20: 1, 23: -1, 24: 1, 26: 1},
            "external fields",
        )
        # The k paths 10--17--20 consume at least one error each: a wrong
        # preferred bit on one endpoint or an uncut edge. Resources are
        # disjoint across paths because each template edge is a matching.
        need(
            {(10, 17), (17, 20), (10, 11), (11, 23), (10, 20)} <= set(edges),
            "anchoring path",
        )
        proof = cert[EXAMPLE]["bounds"]["draft"]
        x = proof["mask"]
        ones = [i for i in range(27) if x >> i & 1]
        unsatisfied = [p for p in edges if ((p[0] in ones) == (p[1] in ones))]
        need(
            unsatisfied == [(10, 17)]
            and sum(linear.get(i, 0) for i in ones) == 4
            and proof["score"] == 30
            and proof["upper"] == 26000000,
            "attainment",
        )
        returned = defaultdict(list)
        for r in rows(z, "returns"):
            if r["writer"] == "fresh" and r["arm"] == "heat3" and int(r["k"]) == K:
                returned[r["graph"]].append(int(r["cut"]))
        need(
            set(gs) == set(returned) and all(len(q) == 3 for q in returned.values()),
            "coverage",
        )
        out = {}
        for role in ("draft", "sft"):
            positive = []
            for name, values in returned.items():
                upper = cert[name]["bounds"][role]["upper"] * K // 1000000
                if min(values) > upper:
                    positive.append(min(values) - upper)
            out[role] = dict(
                strict=len(positive),
                minimum=min(positive),
                median=median(positive),
                maximum=max(positive),
            )
        gain = min(returned[EXAMPLE]) - 26 * K
        need(gain == out["draft"]["median"] > 0, "representative witness")
        return dict(
            graph=EXAMPLE,
            vertices=27 * K,
            edges=27 * K,
            discrepancy=linear,
            ones=ones,
            draft_best_true_cut=26 * K,
            returned=returned[EXAMPLE],
            margin=gain,
            positive_margins=out,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("writers", "scale", "witness"):
        p.add_argument(key)
    print(json.dumps(verify(**vars(p.parse_args())), sort_keys=True))
