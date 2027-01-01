"""A paired experiment in which even the four-gram counts do not change."""

from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import re

from experiments.meaning_scope_v1 import design as prev
from experiments.meaning_scope_v1.design import (
    DATES,
    LANES,
    TAGS,
    BATCH,
    model,
    old,
    panel,
    need,
    digest,
    value_digest,
    worker_lock,
    sealed,
    load,
    PARENT,
)
from . import wording

ID = "E005-1.163"
ROOT = panel.b.BASE / "results/E005-1.163_policy_final"
LOCK = ROOT / "manifest.json"
BANK = ROOT / "questions.json"
MODES = ("state1", "state0", "full_yes", "full_no", "rule_yes", "rule_no")
TESTS = tuple(k + "_" + tag for k in ("rule", "full") for tag in TAGS) + (
    "late",
    "split",
    "adaptive",
)
CHUNK = 512
N = 12800
ROLE = "PQ"
PLANS = "AB"


def grid():
    # independent orientation and presentation order for each type
    for f, w, i, j, u, v, y, z in product(range(32), range(6), *(range(2),) * 6):
        yield (f, w, i, u, y, 0), (f, w, j, v, z, 1)


def row(f, w, i, o, y, g):
    words = old.NAMES[w]
    plans = [
        f"Plan {a} maps zero to {words[(1-i)^b]} and one to {words[i^b]}."
        for b, a in enumerate(PLANS)
    ]
    notes = wording.NOTES[f][2 * g : 2 * g + 2]

    def note(k):
        return f"Plan {PLANS[k]} has the following note on file. {notes[int(k!=y)]} End of this note."

    return dict(
        id=value_digest([ID, f, w, i, o, y, g])[:20],
        settings=[f, w, i, o, y, g],
        header=f"Instructions for a type {ROLE[g]} switch. Only a single plan applies.",
        tables=" ".join(plans),
        notice=note(o) + " " + note(1 - o),
    )


def ask(c, k):
    need(k in MODES, "query")
    s = [c["header"]]
    if not k.startswith("rule"):
        s.append(c["tables"])
    s.append(c["notice"])
    role = ROLE[c["settings"][-1]]
    if k.startswith("state"):
        text, labels = old.query({"question": " ".join(s)}, role + k[-1])
        return text, labels
    word = "use" if k.endswith("yes") else "not use"
    s.append(
        f"Which plan should the operator {word} for this switch now? Reply with just the letter A or B."
    )
    return " ".join(s), ("A", "B")


def cases():
    words = [s for pair in wording.NOTES for s in pair]
    need(
        len(words) == len(set(words)) == 128
        and all(len(p) == 4 for p in wording.NOTES),
        "distinct notes",
    )
    for s in words:
        need(
            not set(re.findall(r"\b\w+\b", s))
            & set((*old.WORDS, "A", "B", "zero", "one", "P", "Q")),
            "no labels",
        )
    cs = [
        row(f, w, i, o, y, g)
        for f, w, i, o, g, y in product(range(32), range(6), *(range(2),) * 4)
    ]
    need(len(cs) == len({c["id"] for c in cs}) == 3072, "unique inputs")
    counts = Counter(x for pair in grid() for x in pair)
    need(counts == Counter({tuple(c["settings"]): 8 for c in cs}), "complete crossing")
    return cs


def grams(seq, k):
    return Counter(zip(*(seq[j:] for j in range(k))))


def matched(a, b):
    need(
        len(a) == len(b) and all(grams(a, k) == grams(b, k) for k in range(1, 5)),
        "one through four grams",
    )


def encode(tok, cs):
    vocab = {}
    for name in old.LEXICON:
        t = tok.encode(name, add_special_tokens=False)
        need(len(t) == 1 and tok.decode(t) == name, "answer token")
        vocab[name] = t[0]
    need(len(set(vocab.values())) == len(vocab), "vocab")

    @lru_cache(maxsize=None)
    def query(prompt):
        ids = tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            date_string=DATES,
        )
        need(0 < len(ids) < 1024, "length")
        return value_digest(ids), ids

    lookup, tab = {}, {}
    for a, b in zip(cs[::2], cs[1::2], strict=True):
        need(
            a["tables"] == b["tables"] and a["notice"] != b["notice"],
            "only note assignments change",
        )
        for c in (a, b):
            links = lookup[c["id"]] = {}
            for k in MODES:
                content, labels = ask(c, k)
                h, ids = query(content)
                obj = (ids, [vocab[v] for v in labels])
                need(tab.setdefault(h, obj) == obj, "same labels")
                links[k] = h
            for bit in ("yes", "no"):
                need(
                    len(tab[links["rule_" + bit]][0])
                    < len(tab[links["full_" + bit]][0]),
                    "shorter",
                )
        for k in MODES:
            p, q = [tab[lookup[c["id"]][k]][0] for c in (a, b)]
            need(p != q, "distinct")
            matched(p, q)
    need(len(tab) == N, "distinct prompts")
    return vocab, lookup, tab


def config():
    return dict(
        id=ID,
        source=PARENT,
        modules=[
            digest(Path(f))
            for f in (__file__, wording.__file__, old.__file__, prev.__file__)
        ],
        adapter=prev.config()["adapter"],
        batch=BATCH,
        chunk=CHUNK,
        seed=17,
        date=DATES,
        tests=list(TESTS),
        cases=12288,
        pairs=6144,
        query=list(MODES),
        models={str(k): list(v) for k, v in LANES.items()},
        distinct=N,
        words=[list(v) for v in old.NAMES],
        stats=[163, 10000, 159162],
    )


def inputs():
    m = load(LOCK)
    need(m["settings"] == config() and m["questions"] == digest(BANK), "protocol")
    cs = cases()
    need(cs == load(BANK), "literal policies")
    return m, cs


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        if LOCK.exists():
            inputs()
            print("EXISTING", digest(LOCK))
            return
        info = {}
        cs = cases()
        for lane in LANES:
            root, ident = model(lane)
            tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
            v = info[str(lane)] = dict(model=ident, **prev.spec(encode(tok, cs)))
            print(
                "PREFLIGHT",
                lane,
                v["distinct"],
                v["max_tokens"],
                "1-4 GRAMS OK",
                flush=True,
            )
        print(
            "SEALED",
            sealed(
                LOCK, dict(settings=config(), models=info, questions=sealed(BANK, cs))
            ),
            digest(BANK),
        )


if __name__ == "__main__":
    prepare()
