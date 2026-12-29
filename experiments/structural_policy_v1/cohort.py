"""A new, size-disjoint panel for the fixed program-dependent capacity rule."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import random
from experiments.blind_transfer_v1 import common as old
from experiments.blind_transfer_v1.common import (
    load,
    require,
    digest,
    value_digest,
    worker_lock,
    SEEDS,
    BASE,
)
from experiments.blind_transfer_v1.cohort import (
    prior,
    add_history,
    make_case,
    FAMILIES,
    validate,
    wrap,
    checked,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.named_relations_v1 import common as named
from experiments.named_relations_v1.data import collides
from experiments.direct_comparison_v1.direct import EXPECTED

OUT = BASE / "results/E005-1.104-105_structural"
DATA = OUT / "panel"
MAN = DATA / "manifest.json"
SIZES = (20, 24, 28)
COUNT = 288


def code(*names):
    return {k: digest(Path(__file__).with_name(k + ".py")) for k in names}


def panel():
    h = load(MAN)
    p = DATA / "cases.json"
    require(h["code"] == code("cohort") and digest(p) == h["cases"], "panel")
    cs = load(p)
    require(len(cs) == len({c["id"] for c in cs}) == COUNT, "panel size")
    return cs


def accept(seen, n, p):
    if "weights" in p:
        return seen.insert(n, p)
    e = {tuple(sorted(l)) for l in p["pairs"]}
    z = {(i, j) for i in range(n) for j in range(i + 1, n)} - e
    if any(collides(seen, n, edges) for edges in (e, z)):
        return False
    for g in (e, z):
        seen.insert(n, dict(pairs=sorted(g)))
    return True


def sampled(seen):
    for j, t in enumerate(FAMILIES):
        for n in SIZES:
            count = 0
            for k in range(1000):
                seed = 904000000 + j * 100000 + n * 1000 + k
                row = make_case(t, n, seed, "unseen")
                p = json.loads(row["question"].split("```json\n")[-1].split("\n")[0])
                if not accept(seen, n, p):
                    continue
                c = wrap(t, n, p, "novel", count % 2, f"n{j}-{n}-{count:02d}", seed)
                yield c, validate(row["gold"])
                count += 1
                if count == 16:
                    break
            require(count == 16, "cell size")


def prepare():
    if MAN.exists():
        panel()
        require(
            load(MAN)["references"] == digest(DATA / "references.json"), "references"
        )
        print("VERIFIED", COUNT, digest(MAN))
        return
    require(digest(old.MAN) == EXPECTED, "old inputs")
    _, cs = old.inputs()
    _, external = named.inputs()
    seen = prior()
    history = old.OLD / "cases.json"
    require(digest(history) == load(old.OLD / "manifest.json")["cases"], "history")
    prev = load(history) + cs
    add_history(seen, prev)
    for c in external:
        n, e, z = named.relation(c["question"])
        for pairs in (e, z):
            seen.insert(n, dict(pairs=sorted(pairs)))
    items = list(sampled(seen))
    random.Random(291229105).shuffle(items)
    cases = [c for c, _ in items]
    require(
        Counter((c["family"], len(c["variable_names"])) for c in cases)
        == {(t, n): 16 for t in FAMILIES for n in SIZES},
        "balance",
    )
    train = BASE / "results/E005-1.28-30_paper"
    prev += (
        external
        + load(train / "cases.json")
        + [r["case"] for r in load(train / "nlco_train.json")["examples"]]
    )

    def norm(q):
        return " ".join(q.lower().split())

    require(
        len({norm(c["question"]) for c in cases}) == COUNT
        and not {norm(c["question"]) for c in cases}.intersection(
            norm(c["question"]) for c in prev
        ),
        "problem wording reused",
    )
    require(not {c["id"] for c in cases}.intersection(c["id"] for c in prev), "ids")
    print("SAMPLED", len(cases), flush=True)
    with ProcessPoolExecutor(6) as p:
        refs = dict(
            zip(
                [c["id"] for c in cases],
                p.map(checked, items, chunksize=2),
                strict=True,
            )
        )
    h = dict(
        code=code("cohort"),
        parent=EXPECTED,
        named=digest(named.MAN),
        n=COUNT,
        cases=sealed(DATA / "cases.json", cases),
        references=sealed(DATA / "references.json", refs),
    )
    print("PREPARED", COUNT, sealed(MAN, h), flush=True)


if __name__ == "__main__":
    with worker_lock(DATA / "prepare.lock"):
        prepare()
