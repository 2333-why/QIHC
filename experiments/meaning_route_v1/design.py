"""Change only the location of the two display conventions, from vertices to ports."""

from collections import Counter
from pathlib import Path
import json
import random

from experiments.meaning_factor_v1 import design as prior
from experiments.meaning_factor_v1.design import (
    N,
    TAGS,
    QUERY,
    OUTS,
    LEXICON,
    BATCH,
    panel,
    need,
    sealed,
    digest,
    load,
    value_digest,
    worker_lock,
)
from experiments.meaning_pair_v1.design import random_key

ID = "E005-1.156"
PIN = "baa0b8e1b62dabcaf41e8602afea880ad1c24ffc35f6ea49c6ffc38c46e244ae"
BASE = prior.ROOT / "graphs.json"
ROOT = panel.b.BASE / "results/E005-1.156_route"
LOCK = ROOT / "manifest.json"
QUESTIONS = ROOT / "questions.json"
CABLES = ROOT / "ports.json"
TESTS = ("fixed", "halves", "late", "blind", "relation", "sample")
K = 8191
SEEDS = (3203, 3313, 3433)
SWEEPS = 128


def obstruction(g, marks):
    """A conflicting fundamental cycle, specified by its edge indices."""
    adj = [[] for _ in range(g["n"])]
    for i, (u, v) in enumerate(g["edges"]):
        adj[u].append((v, i))
        adj[v].append((u, i))
    paths = {}
    for root in range(g["n"]):
        if root in paths:
            continue
        paths[root] = frozenset()
        queue = [root]
        for u in queue:
            for v, i in adj[u]:
                if v not in paths:
                    paths[v] = paths[u] | {i}
                    queue.append(v)
                    continue
                cycle = paths[u] ^ paths[v] ^ {i}
                if len(cycle & marks) % 2:
                    return sorted(cycle)
    return []


def attach(name, g):
    m = len(g["edges"])
    rng = random.Random(random_key(ID, name, "ports"))
    for _ in range(1024):
        marks = set(rng.sample(range(m), 2 * (m // 4) + 1))
        certificate = obstruction(g, marks)
        if certificate:
            return dict(changed=sorted(marks), cycle=certificate)
    raise ValueError(name)


def example(name, g, slot, t, marks):
    c = prior.make(name, g, 0, slot, t)
    n = g["n"]
    first, second = c["question"].splitlines()[3:5]

    def port(s):
        return s.replace("A switch in group", "A port of type").replace(
            " site ", " port "
        )

    e = [[i, j, "Q" if z in marks else "P"] for z, (i, j) in enumerate(g["edges"])]
    c["question"] = "\n".join(
        [
            f"Each vertex 0 through {n-1} has one binary switch. It sets every port at that vertex.",
            json.dumps({"links": e}, separators=(",", ":")),
            "Link [i,j,T] joins a P port at i to a port of type T at j. A vertex can have both types of ports.",
            port(first),
            port(second),
            "Earn one point per link whose two ports display different states. Maximize the total points. All switch assignments are allowed.",
        ]
    )
    c["id"] = "r" + format(random_key(ID, "request", name, t), "064x")[:16]
    c.pop("shard")
    return c


def cases(gs):
    ports = {name: attach(name, g) for name, g in sorted(gs.items())}
    data = []
    for name, slot in prior.slots(gs):
        marks = ports[name]["changed"]
        a, b = [example(name, gs[name], slot, t, marks) for t in (0, 1)]
        need(
            Counter(a["question"]) == Counter(b["question"])
            and a["question"] != b["question"],
            "request",
        )
        data.extend([a, b])
    need(len({c["id"] for c in data}) == 2 * N, "identifiers")
    return ports, sorted(data, key=lambda c: c["id"])


def query(c, mode):
    q, labels = prior.query(c, mode)
    suffix = (
        q[len(c["question"]) :]
        .replace(" site", " port")
        .replace(" switch is set", " port is set")
    )
    suffix = suffix.replace("Both switches", "Both ports")
    return c["question"] + suffix, labels


def encode(tok, data):
    vocab = {}
    for w in LEXICON:
        ids = tok.encode(w, add_special_tokens=False)
        need(len(ids) == 1 and tok.decode(ids) == w, "token")
        vocab[w] = ids[0]
    need(len(set(vocab.values())) == len(LEXICON), "distinct")
    bindings = {}
    batches = {}
    for c in data:
        batch = {}
        for mode in QUERY:
            content, labels = query(c, mode)
            v = tok.apply_chat_template(
                [dict(role="user", content=content)],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            need(len(v) < 8192, "prompt")
            batch[mode] = (v, [vocab[w] for w in labels])
            h = value_digest(sorted(v))
            need(bindings.setdefault((c["graph"], mode), h) == h, "token multiplicity")
        batches[c["id"]] = (batch, None)
    return vocab, batches


def configuration():
    origin = prior.config()["parent"]
    return dict(
        id=ID,
        graphs=PIN,
        code=digest(Path(__file__)),
        old=digest(Path(prior.__file__)),
        pair=digest(Path(prior.prev.__file__)),
        model=origin["model"],
        weight=origin["adapters"]["fresh"],
        tags=list(TAGS),
        methods=list(OUTS),
        batch=BATCH,
        queries=list(QUERY),
        inference_seed=17,
        n=N,
        k=K,
        seeds=list(SEEDS),
        sweeps=SWEEPS,
        tests=list(TESTS),
        statistics=[156, 10000],
    )


def graphs():
    need(digest(BASE) == PIN, "source graph set")
    return load(BASE)


def inputs():
    meta = load(LOCK)
    need(all(meta[k] == v for k, v in configuration().items()), "parameters")
    gs = graphs()
    ports, data = cases(gs)
    need(
        digest(CABLES) == meta["ports"]
        and load(CABLES) == ports
        and digest(QUESTIONS) == meta["requests"]
        and load(QUESTIONS) == data,
        "frozen cases",
    )
    return meta, gs, ports, data


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        if LOCK.exists():
            inputs()
            print("LOCKED", digest(LOCK))
            return
        tok = AutoTokenizer.from_pretrained(
            prior.prior.model("fresh")[0], local_files_only=True
        )
        ports, data = cases(graphs())
        vocab, batches = encode(tok, data)
        meta = dict(
            configuration(),
            ports=sealed(CABLES, ports),
            requests=sealed(QUESTIONS, data),
            vocab=vocab,
            encoded=value_digest(batches),
        )
        print(
            "PREPARED",
            len(data),
            len(data) * len(QUERY),
            max(len(v[0]) for b in batches.values() for v in b[0].values()),
        )
        print("SEALED", sealed(LOCK, meta))
        for p in [CABLES, QUESTIONS]:
            print(p.name, digest(p))


if __name__ == "__main__":
    prepare()
