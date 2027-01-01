"""Freeze the rule-only panel and verify each tokenizer without using solutions."""

from collections import Counter
from functools import lru_cache
import itertools
from pathlib import Path

from experiments.blind_transfer_v1 import preflight as pf
from experiments.meaning_factor_v1 import design as old
from experiments.meaning_factor_v1.design import (
    N,
    BATCH,
    panel,
    need,
    digest,
    load,
    value_digest,
    sealed,
    worker_lock,
)
from . import wording

ID = "E005-1.157"
ROOT = panel.b.BASE / "results/E005-1.157_words"
LOCK = ROOT / "manifest.json"
QUESTIONS = ROOT / "questions.json"
GRAPH = "baa0b8e1b62dabcaf41e8602afea880ad1c24ffc35f6ea49c6ffc38c46e244ae"
SOURCE = "5d99b841aa109281eabf8a37db2518f0d29cc47bda0cf77110d81842990c1848"
LANES = {76: ("qwen4",), 72: ("llama",), 71: ("base", "fresh")}
TAGS = tuple(itertools.chain.from_iterable(LANES.values()))
QUERY = old.QUERY[1:]
LEXICON = old.LEXICON[2:]
OUTS = old.OUTS[1:]
ARMS = ("given", "new")
TESTS = TAGS + ("two", "half")
DATES = "02 Jan 2027"


def render(f, role, first_setting, pair, index_at_one):
    a = index_at_one ^ (1 - first_setting)
    i, j = (("zero", "one"), ("one", "zero"))[first_setting]
    rule = wording.STYLES[f][int(role == "Q")]
    return rule.format(g=role, i=i, j=j, a=pair[a], b=pair[1 - a])


def layout(gs):
    # Latin square of slots and cells. Randomize which setting occurs first
    # subject to exact balance within each wording, group order and alignment.
    cells = list(old.prior.CELLS)
    rows = []
    for name, slot in old.slots(gs):
        g = gs[name]
        cell = cells.index((g["n"], g["density"], g["wording"]))
        f = (cell + slot) % 24
        sign, flip = slot // 6 % 2, slot // 12
        change = (slot % 2) ^ sign ^ flip
        rows.append((f, flip, change, old.prev.random_key(ID, name), name, slot))
    counts = Counter()
    for f, flip, change, _, name, slot in sorted(rows):
        k = (f, flip, change)
        p = counts[k] % 2
        counts[k] += 1
        yield name, slot, f, p, p ^ change
    need(len(counts) == 96 and set(counts.values()) == {6}, "design")


def cases(gs, previous):
    data = []
    for name, slot, f, pi, qi in layout(gs):
        sign, flip = slot // 6 % 2, slot // 12
        pair = old.NAMES[slot % 6]
        for t in (0, 1):
            source = old.prev.label(name, t)
            p = render(f, "P", pi, pair, sign)
            q = render(f, "Q", qi, pair, sign ^ t)
            old_text = previous[source]["question"].splitlines()[3:5]
            new_text = [q, p] if flip else [p, q]
            for arm, lines in zip(ARMS, (old_text, new_text)):
                item = dict(
                    id=arm + "-" + source,
                    graph=name,
                    source=source,
                    arm=arm,
                    style=f if arm == "new" else gs[name]["wording"],
                    question="\n".join(lines),
                )
                need(old.states(item) == tuple(sorted(pair)), "state labels")
                data.append(item)
    need(len({c["id"] for c in data}) == 4 * N, "coverage")
    return sorted(data, key=lambda c: c["id"])


def panel_data():
    _, gs, data = old.inputs()
    need(
        digest(old.ROOT / "graphs.json") == GRAPH
        and digest(old.ROOT / "questions.json") == SOURCE,
        "upstream",
    )
    return cases(gs, {c["id"]: c for c in data})


def encoding(tok, cs):
    @lru_cache(maxsize=None)
    def apply(content):
        return tok.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            date_string=DATES,
        )

    vocab = {}
    for w in LEXICON:
        ids = tok.encode(w, add_special_tokens=False)
        need(len(ids) == 1 and tok.decode(ids) == w, "single token " + w)
        vocab[w] = ids[0]
    need(len(set(vocab.values())) == len(LEXICON), "distinct output")
    lookup, buckets, pairs = {}, {}, {}
    for c in cs:
        row = {}
        for mode in QUERY:
            prompt, words = old.query(c, mode)
            data = apply(prompt)
            need(0 < len(data) < 1024, "length")
            key = (c["arm"], c["graph"], mode)
            histogram = sorted(data)
            need(pairs.setdefault(key, histogram) == histogram, "paired tokens")
            index = value_digest(data)
            value = (data, [vocab[w] for w in words])
            need(buckets.setdefault(index, value) == value, "cache labels")
            row[mode] = index
        lookup[c["id"]] = row
    return vocab, lookup, buckets


def config():
    return dict(
        id=ID,
        graphs=GRAPH,
        source=SOURCE,
        code=digest(Path(__file__)),
        parent=digest(Path(old.__file__)),
        rules=digest(Path(wording.__file__)),
        adapter=old.config()["parent"]["adapters"]["fresh"],
        queries=list(QUERY),
        outputs=list(OUTS),
        tests=list(TESTS),
        stats=[157, 10000],
        seed=17,
        batch=BATCH,
        chat_date=DATES,
        lanes={str(k): list(v) for k, v in LANES.items()},
    )


def model(lane):
    root = panel.b.CHECKPOINTS[LANES[lane][0]]
    ident = pf.model_id(root)
    need(ident == load(pf.lane_file(lane))["binding"]["model"], "weight binding")
    if lane == 71:
        need(root == old.prior.model("fresh")[0], "adapter identity")
    return root, value_digest(ident)


def spec(rows):
    vocab, lookup, buckets = rows
    return dict(
        encoded=value_digest(rows),
        vocab=vocab,
        lookup=value_digest(lookup),
        distinct=len(buckets),
        max_tokens=max(len(v[0]) for v in buckets.values()),
    )


def inputs():
    meta = load(LOCK)
    need(meta["config"] == config(), "settings")
    cs = panel_data()
    need(meta["questions"] == digest(QUESTIONS) and load(QUESTIONS) == cs, "requests")
    return meta, cs


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        if LOCK.exists():
            inputs()
            print("SEALED", digest(LOCK))
            return
        cs = panel_data()
        models = {}
        for lane in LANES:
            root, tag = model(lane)
            tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
            models[str(lane)] = dict(model=tag, **spec(encoding(tok, cs)))
            print(
                "CHECKED",
                lane,
                len(cs) * len(QUERY),
                models[str(lane)]["distinct"],
                models[str(lane)]["max_tokens"],
                flush=True,
            )
        meta = dict(config=config(), models=models, questions=sealed(QUESTIONS, cs))
        print("SEALED", sealed(LOCK, meta), digest(QUESTIONS))


if __name__ == "__main__":
    prepare()
