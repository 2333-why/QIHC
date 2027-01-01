"""A matched instruction pair on each graph. No optimum is consulted in construction."""

from collections import Counter
import hashlib, json, random
from pathlib import Path

from experiments.chain_test_v1 import design as prior
from experiments.chain_test_v1.references import MAN
from qihc.experiment_runtime.storage import load, digest, value_digest, worker_lock

panel = prior.panel
prev = prior.prev
sealed = prior.sealed
need = prior.require
ROOT = panel.b.BASE / "results/E005-1.147_meaning"
LOCK = ROOT / "manifest.json"
N = 576
TAGS = ("base", "sft", "fresh")
SEEDS = prior.SEEDS
TESTS = ("beyond_blind", "full_program", "sft", "base")
NAMES = (
    ("red", "blue"),
    ("east", "west"),
    ("high", "low"),
    ("hot", "cold"),
    ("black", "white"),
    ("up", "down"),
)
CHOICES = ("same", "different")
GRAPH_SHA = "e201db228a906370a951801ee1f1d1ba663a246b6b3335556b26d0ef4ad40e2d"
BATCH = 16


def random_key(*items):
    return int(
        hashlib.sha256(
            ("meaning-pair/v1/" + "/".join(map(str, items))).encode()
        ).hexdigest(),
        16,
    )


def cut(x, e):
    return sum(((x >> i) ^ (x >> j)) & 1 for i, j in e)


def group(name, g):
    n = g["n"]
    rng = random.Random(random_key("set", name))
    for _ in range(1024):
        h = rng.getrandbits(n)
        if n <= 4 * h.bit_count() <= 3 * n and cut(h, g["edges"]) % 2:
            return h
    raise ValueError("failed odd boundary")


def source():
    need(
        digest(prior.LOCK) == MAN and digest(prior.OUT / "graphs.json") == GRAPH_SHA,
        "immutable upstream panel",
    )
    graphs = load(prior.OUT / "graphs.json")
    need(len(graphs) == N, "templates")
    return graphs


def sentence(style, group, one, zero):
    return (
        f"For type {group}, one displays the {one} state and zero displays the {zero} state.",
        f"A type {group} switch shows {zero} at zero and {one} at one.",
        f"With type {group}, the display shows the {one} state unless the switch is zero, in which case it shows the {zero} state.",
        f"On a type {group} unit, set the switch to zero to display the {zero} state or to one to display the {one} state.",
    )[style]


def text(g, h, swapped, slot):
    """The first type sets the frame. Only words in the second rule can vary."""
    n = g["n"]
    style = g["wording"]
    pair = NAMES[slot % len(NAMES)]
    sign = (slot // len(NAMES)) % 2
    rules = [
        sentence(style, t, pair[u], pair[1 - u])
        for t, u in (("P", sign), ("Q", sign ^ swapped))
    ]
    if slot // 12:
        rules.reverse()
    data = {
        "undirected edges": g["edges"],
        "type Q": [i for i in range(n) if h >> i & 1],
    }
    lines = [
        f"Indices are 0 to {n-1}. Use binary x0 through x{n-1} for side labels. A label is the local switch setting.",
        json.dumps(data, separators=(",", ":")),
        "The list gives every type Q site. All other sites have type P.",
        *rules,
        "Earn one point for each listed edge whose endpoints display different states. Maximize the total points. All switch assignments are allowed.",
    ]
    return "\n".join(lines)


def short(c):
    a = c["order"]
    return (
        c["question"]
        + "\nConsider a type P site and a type Q site. Both switches are set to one. Are the displayed states the same or different?\nA. "
        + CHOICES[a]
        + "\nB. "
        + CHOICES[1 - a]
        + "\nReply with just A or B."
    )


def label(name, t):
    return "p" + format(random_key("id", name, t), "064x")[:15]


def examples(graphs):
    cases = []
    for cell in prior.CELLS:
        names = [
            name
            for name, g in graphs.items()
            if (g["n"], g["density"], g["wording"]) == cell
        ]
        need(len(names) == 24, "cell")
        for slot, name in enumerate(
            sorted(names, key=lambda name: random_key("slot", name))
        ):
            g = graphs[name]
            h = group(name, g)
            pair = []
            for t in range(2):
                c = dict(
                    id=label(name, t),
                    graph=name,
                    order=(slot % 2) ^ (slot // 12),
                    shard=slot % 2 ^ ((slot // 2) % 2),
                    question=text(g, h, t, slot),
                    variable_names=[f"x{i}" for i in range(g["n"])],
                )
                pair.append(c)
            need(
                pair[0]["question"] != pair[1]["question"]
                and Counter(pair[0]["question"]) == Counter(pair[1]["question"]),
                "paired words",
            )
            cases.extend(pair)
    cases.sort(key=lambda c: c["id"])
    need(len({c["id"] for c in cases}) == len(cases) == 2 * N, "unique prompts")
    need(
        Counter((c["order"], c["shard"]) for c in cases)
        == {(a, b): N // 2 for a in range(2) for b in range(2)},
        "balanced positions",
    )
    return cases


def config():
    return dict(
        id="E005-1.147",
        source=digest(Path(__file__)),
        upstream=MAN,
        graph=GRAPH_SHA,
        tags=list(TAGS),
        model=panel.CHECK,
        adapters={k: prior.WRITERS[k] for k in TAGS[1:]},
        batch=BATCH,
        seeds=list(SEEDS),
        tests=list(TESTS),
        n=N,
        statistics=[147, 10000],
        inference_seed=17,
    )


def encoding(tok, cs):
    def tokenize(text):
        return tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    token_ids = [tok.encode(t, add_special_tokens=False) for t in ("A", "B")]
    need(
        list(map(len, token_ids)) == [1, 1] and token_ids[0] != token_ids[1],
        "single tokens",
    )
    labels = [x[0] for x in token_ids]
    vectors = {}
    ms = {}
    for c in cs:
        items = [tokenize(short(c)), panel.preflight.encode(tok, c)]
        need(max(map(len, items)) < 8192, "context")
        a = [Counter(x) for x in items]
        need(ms.setdefault(c["graph"], a) == a, "pair token multiset " + c["graph"])
        vectors[c["id"]] = items
    return labels, vectors


def inputs():
    m = load(LOCK)
    need(
        all(m[k] == v for k, v in config().items())
        and digest(ROOT / "questions.json") == m["questions"],
        "settings",
    )
    cs = load(ROOT / "questions.json")
    need(cs == examples(source()), "input reconstruction")
    return m, cs


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        if LOCK.exists():
            inputs()
            print("LOCKED", digest(LOCK))
            return
        graphs = source()
        cs = examples(graphs)
        paths = {prior.model(t)[0] for t in TAGS[1:]}
        need(len(paths) == 1, "same backbone")
        tok = AutoTokenizer.from_pretrained(paths.pop(), local_files_only=True)
        labels, ids = encoding(tok, cs)
        m = dict(
            config(),
            questions=sealed(ROOT / "questions.json", cs),
            label_ids=labels,
            encoded=value_digest(ids),
        )
        print(
            "READY",
            sealed(LOCK, m),
            len(cs),
            labels,
            max(len(v[1]) for v in ids.values()),
        )


if __name__ == "__main__":
    prepare()
