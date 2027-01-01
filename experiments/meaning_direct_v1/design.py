"""Only the frozen questions, tokenizer and checkpoint descriptors enter this step."""

from collections import Counter
from pathlib import Path

from experiments.meaning_factor_v1 import design as source
from experiments.meaning_factor_v1.design import (
    prior,
    panel,
    digest,
    load,
    need,
    value_digest,
    sealed,
    worker_lock,
    TAGS,
    BATCH,
    N,
)

UPSTREAM = "c86c6be57c5d79b81d8f063930c704758c4b09a12d0247a062cf830438c68e5a"
ID = "E005-1.154"
ROOT = panel.b.BASE / "results/E005-1.154_direct"
LOCK = ROOT / "manifest.json"
LIMIT = ROOT / "limits.json"
MODES = ("immediate", "reason")
TESTS = ("immediate", "reason", "base_immediate", "base_reason")
TOKENS = dict(
    start=151667,
    line=198,
    stop=151668,
    blank=271,
    left=58,
    right=60,
    zero=15,
    one=16,
    sep=11,
)


def prompt(c, reason):
    n = len(c["variable_names"])
    plan = (
        "You may work out and improve your assignment before giving the final array. "
        if reason
        else "Return the array immediately. "
    )
    return (
        c["question"]
        + "\nSolve the problem directly. You can choose the displays to cut as many edges as possible "
        "and then translate each display back to its switch setting. "
        + plan
        + f"Give the final answer as a JSON array of exactly {n} zeros or ones, "
        f"the switch settings x0 through x{n-1} in that order. No code or extra text in the final answer."
    )


def tail(n, reason):
    # A negative slot is the model's free binary choice.
    seq = [TOKENS["stop"], TOKENS["blank"]] if reason else []
    seq.append(TOKENS["left"])
    for i in range(n):
        seq.extend([-1, TOKENS["right" if i + 1 == n else "sep"]])
    return seq


def parse(row, n, reason, allowance):
    # No private working text is decoded or written. The record has counts and decisions only.
    if reason:
        need(
            row[:2] == [TOKENS["start"], TOKENS["line"]] and TOKENS["stop"] in row,
            "thinking boundary",
        )
    j = row.index(TOKENS["stop"]) if reason else 0
    grammar = tail(n, reason)
    end = j + len(grammar)
    need(end <= allowance and len(row) >= end and (not reason or j >= 2), "answer cap")
    result = []
    for token, slot in zip(row[j:end], grammar, strict=True):
        if slot == -1:
            need(token in (TOKENS["zero"], TOKENS["one"]), "binary setting")
            result.append(int(token == TOKENS["one"]))
        else:
            need(token == slot, "JSON delimiter")
    need(len(result) == n, "answer width")
    return dict(decision=result, output=end, prefix=j, at_limit=int(end == allowance))


def constants():
    return dict(
        id=ID,
        upstream=UPSTREAM,
        weights=source.config()["parent"]["adapters"]["fresh"],
        code=digest(Path(__file__)),
        encoder=digest(Path(source.__file__)),
        tags=list(TAGS),
        modes=list(MODES),
        tests=list(TESTS),
        stats=[154, 10000],
        seed=17,
        batch=BATCH,
        tokens=TOKENS,
    )


def inputs():
    need(digest(source.LOCK) == UPSTREAM, "paired requests")
    _, gs, cs = source.inputs()
    return gs, cs


def encode(tok, cs):
    need(tok.pad_token_id == 151643 and tok.eos_token_id == 151645, "padding policy")
    examples = ["<think>", "\n", "</think>", "\n\n", "[", "]", "0", "1", ","]
    for e, i in zip(examples, TOKENS.values(), strict=True):
        need(tok.encode(e, add_special_tokens=False) == [i], "grammar token")
    _, m = source.encode(tok, cs)
    need(value_digest(m) == load(source.LOCK)["encoded"], "language interface tokens")
    limits = {}
    prompts = {}
    bags = {}
    for c in cs:
        n = len(c["variable_names"])
        k = c["id"]
        cost = sum(len(m[k][0][q][0]) + 1 for q in ("P1", "P0", "Q1", "Q0"))
        tokens = [
            tok.apply_chat_template(
                [dict(role="user", content=prompt(c, r))],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=r,
            )
            for r in (False, True)
        ]
        need(tok.decode(tokens[1][-12:]).endswith("assistant\n"), "assistant turn")
        need(
            cost - len(tokens[1]) - len(tail(n, True)) >= 128 and cost < 4096, "budget"
        )
        counts = [Counter(v) for v in tokens]
        need(
            bags.setdefault(c["graph"], counts) == counts,
            "paired prompt multiplicities",
        )
        prompts[k] = tokens
        limits[k] = dict(
            graph=c["graph"],
            n=n,
            shard=c["shard"],
            cost=cost,
            prompt=list(map(len, tokens)),
        )
    return prompts, limits


def preflight():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        _, cs = inputs()
        tok = AutoTokenizer.from_pretrained(
            prior.model("fresh")[0], local_files_only=True
        )
        x, limits = encode(tok, cs)
        panel_info = dict(
            constants(), encoded=value_digest(x), limits=sealed(LIMIT, limits)
        )
        h = sealed(LOCK, panel_info)
        budgets = [v["cost"] for v in limits.values()]
        print(
            "PREPARED",
            h,
            panel_info["limits"],
            len(limits),
            min(budgets),
            max(budgets),
            sum(budgets),
        )


def manifest():
    v = load(LOCK)
    need(
        all(v[k] == x for k, x in constants().items()) and digest(LIMIT) == v["limits"],
        "manifest",
    )
    return v, load(LIMIT)


def verify(row, spec, mode):
    i = MODES.index(mode)
    n = spec["n"]
    need(
        type(row["prefix"]) is int
        and len(row["decision"]) == n
        and all(type(a) is int and a in (0, 1) for a in row["decision"]),
        "switches",
    )
    need(
        (row["prefix"] >= 2 if i else row["prefix"] == 0)
        and row["output"] == row["prefix"] + len(tail(n, i)),
        "width",
    )
    need(
        row["prompt"] == spec["prompt"][i] and row["cost"] == spec["cost"],
        "budget binding",
    )
    spent = row["prompt"] + row["output"]
    need(
        spent <= row["cost"] and row["at_limit"] == int(spent == row["cost"]),
        "token cap",
    )


if __name__ == "__main__":
    preflight()
