"""Prepare untouched instances before inference, with independent exact certificates."""

from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import json, urllib.request, zipfile, random
from experiments.confirm_v1.cohort import prior, exact
from experiments.feedback_study_v1.data import FAMILIES, make_case
from qihc.generic.bounded import validate
from experiments.intervention_replay_v1.shared import version
from .common import (
    OUT,
    MAN,
    OLD,
    PARENT,
    COIL,
    COUNT,
    BASE,
    code,
    load,
    save,
    digest,
    require,
    worker_lock,
    inputs,
)

COIL_SHA = "4dbaf79fc1d1b6fc90911b15faa086af0b5f2ce4600ecd93403af95a34e6e3e8"
URL = "https://www.chrsmrrs.com/graphkerneldatasets/COIL-DEL.zip"
TEXT = {
    "KP": (
        "A spacecraft has room for cargo up to the given capacity by weight. Which distinct items achieve the highest total value without exceeding it?",
        "You may buy at most one of each option. Each weight is its cost, capacity is your total budget and values are payoffs. Maximize the sum of payoffs.",
    ),
    "MIS": (
        "Adjacent transmitters interfere. Put as many transmitters online as possible with no interference between active ones.",
        "Keep a largest possible subset of vertices such that every listed edge has at least one endpoint outside the subset.",
    ),
    "MCP": (
        "Organize the largest group whose members all know one another. The data give exactly the pairs who do not know one another.",
        "A team must be a clique. You are given all the missing links of the network. Maximize team size.",
    ),
    "MVC": (
        "A monitor can be installed on either endpoint of a connection. Select the fewest monitored vertices that cover every connection.",
        "Find a smallest group of vertices meeting each listed edge in at least one endpoint.",
    ),
    "MAXCUT": (
        "Put the sites into two zones with no size restrictions. Score one for each connection joining different zones. Get the largest possible score.",
        "Color the vertices with two colors to minimize the number of monochromatic edges. Equivalently, maximize the number of edges with different colors at their ends. Return the maximization objective.",
    ),
    "MDS": (
        "Station as few units as possible at the sites. A unit serves the site where it is based and every site one edge away. Each site requires service.",
        "Select a minimum set of vertices so that each unselected vertex has a selected neighbor. An isolated vertex must select itself.",
    ),
}
IMAGE = {
    "MIS": "Mark as many image landmarks as possible. Do not mark both ends of any triangulation edge.",
    "MVC": "Use the fewest marked landmarks that touch all triangulation edges. A single marked endpoint suffices.",
    "MDS": "Minimize the number of image landmarks used as anchors. Every landmark must be an anchor or adjacent to an anchor.",
    "MAXCUT": "Allocate each landmark to one of two layers. Maximize the number of triangulation edges with endpoints on different layers. There is no balance condition.",
}


def assets():
    if not COIL.exists():
        COIL.parent.mkdir(parents=True, exist_ok=True)
        tmp = COIL.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=75) as f:
            tmp.write_bytes(f.read())
        require(digest(tmp) == COIL_SHA, "COIL-DEL checksum")
        tmp.replace(COIL)
    require(digest(COIL) == COIL_SHA, "data changed")
    print("dataset", COIL_SHA)


def coil_graphs(seen):
    require(digest(COIL) == COIL_SHA, "data source")
    with zipfile.ZipFile(COIL) as z:

        def field(s):
            return z.read("COIL-DEL/COIL-DEL_" + s + ".txt").decode().splitlines()

        ids = list(map(int, field("graph_indicator")))
        count = Counter(ids)
        labels = list(map(int, field("graph_labels")))
        require(
            len(labels) == len(count) == 3900 and len(set(labels)) == 100, "image ids"
        )
        arcs = defaultdict(set)
        bases = {}
        for i, g in enumerate(ids):
            bases.setdefault(g, i)
            require(i - bases[g] < count[g], "vertex order")
        for line in field("A"):
            a, b = (int(v) - 1 for v in line.split(","))
            i = ids[a]
            require(
                0 <= a < len(ids) and 0 <= b < len(ids) and ids[b] == i and a != b,
                "edge",
            )
            arcs[i].add((a - bases[i], b - bases[i]))
    order = list(sorted(count))
    random.Random(2026122901).shuffle(order)
    used = set()
    for i in order:
        n = count[i]
        label = labels[i - 1]
        if label in used or not 12 <= n <= 24:
            continue
        require(all((b, a) in arcs[i] for a, b in arcs[i]), "undirected")
        edge = [list(t) for t in sorted(arcs[i]) if t[0] < t[1]]
        obj = dict(pairs=edge)
        if not seen.insert(n, obj):
            continue
        used.add(label)
        yield i, label, n, obj
        if len(used) == 72:
            return
    raise ValueError("insufficient distinct objects")


def graph_model(t, n, p):
    spec = make_case("MVC", n, 241, "init")["gold"]
    spec["constraints"] = []
    obj = spec["objective"]

    def add(indices, op):
        spec["constraints"].append(
            dict(
                id="r" + str(len(spec["constraints"])),
                a=[int(k in indices) for k in range(n)],
                op=op,
                rhs=1,
            )
        )

    if t == "MAXCUT":
        obj.update(sense="max", linear=[0] * n)
        for i, j in p["pairs"]:
            obj["quadratic"].append([i, j, -2])
            obj["linear"][i] += 1
            obj["linear"][j] += 1
    elif t == "MDS":
        for i in range(n):
            add({i} | {j for e in p["pairs"] if i in e for j in e}, "ge")
    elif t in ("MIS", "MVC"):
        obj["sense"] = "max" if t == "MIS" else "min"
        for e in p["pairs"]:
            add(e, "le" if t == "MIS" else "ge")
    else:
        raise ValueError(t)
    return validate(spec)


def wrap(t, n, p, ds, variant, uid, detail):
    lead = TEXT[t][variant] if ds == "novel" else IMAGE[t]
    contract = f"Indices are 0 to {n-1}. Use binary x0 through x{n-1} for " + (
        "side labels." if t == "MAXCUT" else "membership (1 means selected)."
    )
    data = (
        p
        if t == "KP"
        else {("nonedges" if t == "MCP" else "undirected edges"): p["pairs"]}
    )
    body = json.dumps(data, separators=(",", ":"))
    q = "\n".join([lead, contract, body] if not variant else [contract, body, lead])
    return dict(
        id=uid,
        question=q,
        variable_names=[f"x{i}" for i in range(n)],
        dataset=ds,
        family=t,
        variant=variant,
        source_id=detail,
    )


def add_history(seen, old):
    for c in old:
        p = json.loads(next(l for l in c["question"].splitlines() if l.startswith("{")))
        seen.insert(
            len(c["variable_names"]),
            p if "weights" in p else dict(pairs=next(iter(p.values()))),
        )


def generate(seen):
    for j, t in enumerate(FAMILIES):
        for n in (15, 21, 27):
            count = 0
            for k in range(1000):
                seed = 291229000 + j * 100000 + n * 1000 + k
                row = make_case(t, n, seed, "unseen")
                p = json.loads(row["question"].split("```json\n")[-1].split("\n")[0])
                if not seen.insert(n, p):
                    continue
                c = wrap(t, n, p, "novel", count % 2, f"n{j}-{n}-{count:02d}", seed)
                yield c, validate(row["gold"])
                count += 1
                if count == 24:
                    break
            require(count == 24, "cell")
    for j, (g, label, n, p) in enumerate(coil_graphs(seen)):
        t = ("MIS", "MVC", "MDS", "MAXCUT")[j % 4]
        c = wrap(t, n, p, "coil", (j // 4) % 2, f"i{j:03d}", [g, label])
        yield c, graph_model(t, n, p)


def checked(pair):
    from experiments.confirm_v1.audit.check import solve

    c, m = pair
    ans = exact(m)
    require(solve(c) == ans["optimum"], c["id"] + " reference discrepancy")
    return ans


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        if MAN.exists():
            m, rows = inputs()
            require(
                m["references"] == digest(OUT / "references.json"), "reference lock"
            )
            print("verified", len(rows), digest(MAN))
            return
        assets()
        require(digest(OLD / "manifest.json") == PARENT, "146 manifest")
        history = load(OLD / "cases.json")
        require(
            digest(OLD / "cases.json") == load(OLD / "manifest.json")["cases"],
            "146 history",
        )
        seen = prior()
        add_history(seen, history)
        records = list(generate(seen))
        rng = random.Random(29122026)
        rng.shuffle(records)
        cases = [r[0] for r in records]
        paper = BASE / "results/E005-1.28-30_paper"
        history += load(paper / "cases.json") + [
            e["case"] for e in load(paper / "nlco_train.json")["examples"]
        ]
        for field in ("id", "question"):

            def key(c):
                return " ".join(c[field].lower().split())

            blocked = {key(r) for r in history}
            ks = {key(r) for r in cases}
            require(
                len(ks) == len(cases) and not ks.intersection(blocked), "id or wording"
            )
        require(Counter(c["dataset"] for c in cases) == COUNT, "coverage")
        print("DEDUP", len(history), len(cases), flush=True)
        with ProcessPoolExecutor(6) as pool:
            refs = dict(
                zip(
                    (c["id"] for c in cases),
                    pool.map(checked, records, chunksize=3),
                    strict=True,
                )
            )
        save(OUT / "cases.json", cases)
        save(OUT / "references.json", refs)
        save(
            MAN,
            dict(
                revision=version(),
                code=code(["common.py", "cohort.py"]),
                parent=PARENT,
                cases=digest(OUT / "cases.json"),
                references=digest(OUT / "references.json"),
                counts=COUNT,
                checked=len(refs),
                data=COIL_SHA,
            ),
        )
        print("READY", COUNT, len(refs), digest(MAN))


if __name__ == "__main__":
    prepare()
