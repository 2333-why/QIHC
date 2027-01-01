"""A new graph collection with balanced asymmetric descriptions and paired meanings."""

from collections import Counter
import itertools
import json
from pathlib import Path
import random

from experiments.meaning_pair_v1 import design as prev
from experiments.meaning_pair_v1.design import (
    N,
    NAMES,
    SEEDS,
    BATCH,
    prior,
    panel,
    need,
    digest,
    load,
    value_digest,
    sealed,
    worker_lock,
)

ID = "E005-1.153"
ROOT = panel.b.BASE / "results/E005-1.153_factor"
LOCK = ROOT / "manifest.json"
REF = ROOT / "checked.json"
TAGS = ("base", "fresh")
TESTS = ("above_half", "full", "direct4", "complement", "direct2", "full2")
QUERY = ("choice", "d11", "d10", "d01", "d00", "P1", "Q1", "P0", "Q0")
OUTS = ("pair", "direct2", "direct4", "factor2", "factor4")
WORDS = tuple(sorted({w for pair in NAMES for w in pair}))
LEXICON = ("A", "B", "same", "different", *WORDS)


def draw(n, degree, wording, index):
    rng = random.Random(prev.random_key(ID, "new", n, degree, wording, index))
    m = n if degree == 0 else 5 * n // 3
    edges = sorted(rng.sample(list(itertools.combinations(range(n), 2)), m))
    return dict(
        n=n,
        density=degree,
        wording=wording,
        index=index,
        edges=[list(e) for e in edges],
    )


def eligible(g):
    return any(
        d % 2 for d in Counter(itertools.chain.from_iterable(g["edges"])).values()
    )


def select():
    accept = prior.sparse_screen(prior.screen())
    for g in prev.source().values():
        need(accept(g["n"], g["edges"]), "historical conflict")
    gs = {}
    for n, d, w in prior.CELLS:
        cnt = 0
        for j in range(1000):
            g = draw(n, d, w, j)
            if not eligible(g) or not accept(n, g["edges"]):
                continue
            gs[f"u{len(gs):03d}"] = g
            cnt += 1
            if cnt == 24:
                break
        need(cnt == 24, "new panel")
    return gs


def slots(graphs):
    need(len(graphs) == N, "size")
    for cell in prior.CELLS:
        ids = [
            name
            for name, g in graphs.items()
            if (g["n"], g["density"], g["wording"]) == cell
        ]
        need(len(ids) == 24, "cell")
        for slot, name in enumerate(
            sorted(ids, key=lambda i: prev.random_key(ID, "position", i))
        ):
            yield name, slot


def rule(style, G, u, v):
    # u is the word at one, v the word at zero. Styles alternate the first setting.
    return (
        f"At type {G}, zero means {v}. Switching to one changes the display to {u}.",
        f"A switch in group {G} shows {u} when set to one and {v} when set to zero.",
        f"For type {G}, the state is {v} if the setting is zero. Otherwise it is {u}.",
        f"The state at a {G} site is {u} for setting one. Setting zero gives {v}.",
    )[style]


def make(name, g, h, slot, t):
    pair = prev.NAMES[slot % 6]
    sign = (slot // 6) % 2
    flip = slot // 12
    change = (slot % 2) ^ sign ^ flip
    w = g["wording"]
    a = rule(w, "P", pair[sign], pair[1 - sign])
    b = rule((w + 2 - change) % 4, "Q", pair[sign ^ t], pair[1 - (sign ^ t)])
    n = g["n"]
    payload = {
        "undirected edges": g["edges"],
        "type Q": [i for i in range(n) if h >> i & 1],
    }
    q = "\n".join(
        [
            f"Indices are 0 to {n-1}. Use binary x0 through x{n-1} for side labels. A label is the local switch setting.",
            json.dumps(payload, separators=(",", ":")),
            "The list gives every type Q site. All other sites have type P.",
            *([b, a] if flip else [a, b]),
            "Earn one point for each listed edge whose endpoints display different states. Maximize the total points. All switch assignments are allowed.",
        ]
    )
    return dict(
        id=prev.label(name, t),
        graph=name,
        order=(slot % 2) ^ flip,
        shard=(slot // 2 % 2) ^ flip,
        question=q,
        variable_names=[f"x{i}" for i in range(n)],
    )


def examples(gs):
    result = []
    for name, slot in slots(gs):
        g = gs[name]
        need(
            g == draw(g["n"], g["density"], g["wording"], g["index"]) and eligible(g),
            "draw",
        )
        h = prev.group(name, g)
        a, b = [make(name, g, h, slot, t) for t in (0, 1)]
        need(
            a["question"] != b["question"]
            and Counter(a["question"]) == Counter(b["question"]),
            "paired",
        )
        result.extend([a, b])
    need(
        len({r["id"] for r in result}) == N * 2
        and Counter((r["shard"], r["order"]) for r in result)
        == {(i, j): N // 2 for i, j in itertools.product(range(2), repeat=2)},
        "dispatch",
    )
    return sorted(result, key=lambda c: c["id"])


def states(c):
    words = set(c["question"].replace(".", " ").replace(",", " ").split())
    found = tuple(w for w in WORDS if w in words)
    need(len(found) == 2, "state vocabulary")
    return found


def query(c, mode):
    word = {"0": "zero", "1": "one"}
    if mode == "choice":
        return prev.short(c), ("A", "B")
    if mode.startswith("d"):
        _, i, j = mode
        s = (
            f"A type P switch is set to {word[i]}. A type Q switch is set to {word[j]}. "
            "Do these two sites display the same state or different states? "
            "Reply with just the lowercase word same or different."
        )
        labels = ("same", "different")
    else:
        g, i = mode
        s = (
            f"A type {g} switch is set to {word[i]}. Which state does that site display? "
            "Reply with just the lowercase word for the displayed state."
        )
        labels = states(c)
    return c["question"] + "\n" + s, labels


def infer(c, logits):
    need(set(logits) == set(QUERY), "queries")
    v = {k: y - x for k, (x, y) in logits.items()}
    p, q = v["P1"], v["Q1"]
    a = v["d11"] - v["d10"]
    return dict(
        pair=int(v["choice"] > 0) ^ c["order"],
        direct2=int(a > 0),
        direct4=int(a + v["d00"] - v["d01"] > 0),
        factor2=int((p > 0) != (q > 0)),
        factor4=int((p - v["P0"] > 0) != (q - v["Q0"] > 0)),
    )


def config():
    return dict(
        id=ID,
        code=digest(Path(__file__)),
        parent=prev.config(),
        tags=list(TAGS),
        tests=list(TESTS),
        queries=list(QUERY),
        readouts=list(OUTS),
        stats=[153, 10000],
        batch=BATCH,
    )


def encode(tok, cases):
    vocab = {}
    for w in LEXICON:
        ids = tok.encode(w, add_special_tokens=False)
        need(len(ids) == 1 and tok.decode(ids) == w, "output token " + w)
        vocab[w] = ids[0]
    need(len(set(vocab.values())) == len(LEXICON), "unique labels")
    digests = {}
    batches = {}
    for c in cases:
        short = {}
        for mode in QUERY:
            content, labels = query(c, mode)
            v = tok.apply_chat_template(
                [dict(role="user", content=content)],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            short[mode] = (v, [vocab[w] for w in labels])
        full = panel.preflight.encode(tok, c)
        need(
            max(map(len, [full] + [v[0] for v in short.values()])) < 8192,
            "prompt length",
        )
        bags = [sorted(full)] + [sorted(v[0]) for v in short.values()]
        h = value_digest(bags)
        need(digests.setdefault(c["graph"], h) == h, "same bag for every interface")
        batches[c["id"]] = (short, full)
    return vocab, batches


def inputs():
    man = load(LOCK)
    need(all(man[k] == v for k, v in config().items()), "settings")
    for f in ("graphs", "questions"):
        need(digest(ROOT / (f + ".json")) == man[f], "inputs")
    gs = load(ROOT / "graphs.json")
    cases = load(ROOT / "questions.json")
    need(cases == examples(gs), "regenerated cases")
    return man, gs, cases


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        if LOCK.exists():
            inputs()
            print("LOCKED", digest(LOCK))
            return
        tok = AutoTokenizer.from_pretrained(
            prior.model("fresh")[0], local_files_only=True
        )
        print("SCREEN", flush=True)
        gs = select()
        cases = examples(gs)
        vocab, batches = encode(tok, cases)
        print("SINGLE TOKENS", vocab, flush=True)
        man = dict(
            config(),
            graphs=sealed(ROOT / "graphs.json", gs),
            questions=sealed(ROOT / "questions.json", cases),
            vocab=vocab,
            encoded=value_digest(batches),
        )
        print(
            "READY",
            sealed(LOCK, man),
            len(gs),
            len(cases),
            max(len(v[1]) for v in batches.values()),
        )


def references():
    from concurrent.futures import ProcessPoolExecutor

    with worker_lock(ROOT / "reference.lock"):
        _, gs, _ = inputs()
        jobs = [(k, prior.question(k, g), g) for k, g in sorted(gs.items())]
        refs, optima = {}, {}
        with ProcessPoolExecutor(3) as pool:
            for k, r, masks in pool.map(prior.checked, jobs, chunksize=2):
                refs[k] = r
                optima[k] = masks
                if not len(refs) % 48:
                    print("CHECKED", len(refs), flush=True)
        result = dict(
            panel=digest(LOCK),
            references=sealed(ROOT / "references.json", refs),
            optima=sealed(ROOT / "optima.json", optima),
        )
        print("REFERENCE", sealed(REF, result), sum(map(len, optima.values())))


if __name__ == "__main__":
    import sys

    {"prepare": prepare, "references": references}[sys.argv[1]]()
