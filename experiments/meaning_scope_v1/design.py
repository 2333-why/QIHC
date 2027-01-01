"""Two clauses versus just the queried one, holding the question and readout fixed."""

from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import re

from experiments.meaning_words_v1 import design as prev
from experiments.meaning_words_v1.design import (
    DATES,
    LANES,
    TAGS,
    BATCH,
    LEXICON,
    model,
    spec,
    old,
    panel,
    need,
    digest,
    value_digest,
    worker_lock,
    sealed,
    load,
)
from . import wording

ID = "E005-1.162"
ROOT = panel.b.BASE / "results/E005-1.162_scope"
LOCK = ROOT / "manifest.json"
QUESTIONS = ROOT / "questions.json"
PARENT = "e17a46ca29a3f30c19ae6e0199001102cfcf26fe8596c555b1d6388969096690"
QUERY = (*prev.QUERY, "onlyP1", "onlyQ1", "onlyP0", "onlyQ0")
TESTS = (
    tuple("both_" + tag for tag in TAGS)
    + tuple("direct_" + tag for tag in TAGS)
    + ("late", "split", "adaptive")
)
COUNT = 6144
CHUNK = 1024


def local(text, role):
    need(role in ("P", "Q"), "port")
    lines = text.splitlines()
    selected = [l for l in lines if re.search(r"\b" + role + r"\b", l)]
    need(len(lines) == 2 and len(selected) == 1, "two separate named clauses")
    return selected[0]


def ask(c, mode):
    need(mode in QUERY, "mode")
    text = c["question"]
    if mode.startswith("only"):
        mode = mode[4:]
        text = local(text, mode[0])
    return old.query({"question": text}, mode)


def cases():
    styles = wording.STYLES
    old_lines = {l for group in prev.wording.STYLES for l in group}
    lines = {l for group in styles for l in group}
    need(
        len(styles) == 32 and len(lines) == 64 and not lines & old_lines,
        "distinct phrasings",
    )
    for l in lines:
        need(sorted(re.findall(r"{(.)}", l)) == list("abgij"), "bijection")
        need(
            not set(l.replace(".", " ").replace(",", " ").split()) & set(old.WORDS),
            "labels",
        )
    rows = []
    for f, w, i, j, flip, s in product(range(32), range(6), *(range(2),) * 4):
        index = [f, w, i, j, flip, s]
        key = value_digest([ID, index])[:18]

        def render(role, order, sign):
            names = old.NAMES[w]
            x = sign ^ (1 - order)
            words = ("zero", "one")
            return styles[f][int(role == "Q")].format(
                g=role, i=words[order], j=words[1 - order], a=names[x], b=names[1 - x]
            )

        p = render("P", i, s)
        for t in (0, 1):
            q = render("Q", j, s ^ t)
            text = "\n".join((q, p) if flip else (p, q))
            row = dict(
                id=value_digest([ID, index, t])[:20],
                pair=key,
                settings=index,
                truth=t,
                question=text,
            )
            need(
                old.states(row) == tuple(sorted(old.NAMES[w]))
                and local(text, "P") == p
                and local(text, "Q") == q,
                "task",
            )
            rows.append(row)
    need(
        len(rows)
        == len({r["id"] for r in rows})
        == len({r["question"] for r in rows})
        == COUNT,
        "unique",
    )
    need(set(Counter(r["pair"] for r in rows).values()) == {2}, "pairs")
    return rows


def encoding(tok, cs):
    @lru_cache(maxsize=None)
    def encoded(text):
        tokens = tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            date_string=DATES,
        )
        need(0 < len(tokens) < 1024, "length")
        return value_digest(tokens), tokens

    vocab = {}
    for label in LEXICON:
        ids = tok.encode(label, add_special_tokens=False)
        need(len(ids) == 1 and tok.decode(ids) == label, "one token")
        vocab[label] = ids[0]
    need(len(set(vocab.values())) == len(vocab), "different labels")
    lookup, buckets = {}, {}
    for start in range(0, len(cs), 2):
        a, b = cs[start : start + 2]
        need(a["pair"] == b["pair"] and [a["truth"], b["truth"]] == [0, 1], "order")
        check = {}
        for c in (a, b):
            row = lookup[c["id"]] = {}
            for mode in QUERY:
                text, labels = ask(c, mode)
                k, ids = encoded(text)
                hist = sorted(ids)
                need(check.setdefault(mode, hist) == hist, "paired token multiset")
                item = (ids, [vocab[l] for l in labels])
                need(buckets.setdefault(k, item) == item, "deduplication")
                row[mode] = k
            for mode in prev.QUERY[4:]:
                need(
                    len(buckets[row["only" + mode]][0]) < len(buckets[row[mode]][0]),
                    "strictly shorter",
                )
    need(
        len(buckets) == COUNT * 8 + 32 * 6 * 2 * 2 * 2 * 2, "expected distinct prompts"
    )
    return vocab, lookup, buckets


def config():
    return dict(
        id=ID,
        source=PARENT,
        panels=COUNT,
        seed=17,
        batch=BATCH,
        chunk=CHUNK,
        stats=[162, 10000],
        tests=list(TESTS),
        modes=list(QUERY),
        date=DATES,
        adapter=prev.config()["adapter"],
        lanes={str(k): list(v) for k, v in LANES.items()},
        modules=[
            digest(Path(v))
            for v in (__file__, wording.__file__, prev.__file__, old.__file__)
        ],
    )


def inputs():
    meta = load(LOCK)
    need(
        meta["config"] == config() and meta["questions"] == digest(QUESTIONS),
        "frozen plan",
    )
    cs = cases()
    need(cs == load(QUESTIONS), "wording")
    return meta, cs


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        if LOCK.exists():
            inputs()
            print("EXISTING", digest(LOCK))
            return
        cs = cases()
        models = {}
        for lane in LANES:
            root, ident = model(lane)
            tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
            models[str(lane)] = dict(model=ident, **spec(encoding(tok, cs)))
            info = models[str(lane)]
            print("PREFLIGHT", lane, info["distinct"], info["max_tokens"], flush=True)
        h = sealed(QUESTIONS, cs)
        print(
            "SEALED", sealed(LOCK, dict(config=config(), models=models, questions=h)), h
        )


if __name__ == "__main__":
    prepare()
