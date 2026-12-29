"""One call, initial solution and revision, no oracle selection."""

from pathlib import Path
import json
import sys
import time

from experiments.blind_transfer_v1.common import (
    digest,
    load,
    value_digest,
    require,
    worker_lock,
    MAN,
    OUT as BLIND,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.binary_language_v1 import frozen
from experiments.direct_comparison_v1 import direct
from experiments.direct_comparison_v1.evaluate import aggregate
from experiments.direct_planning_v1 import run as plan
from experiments.direct_planning_v1.audit import payload_score
from experiments.confirm_v1.score import bits
from experiments.short_planning_v1.run import deltas
from experiments.token_accounting_v1 import study as costs

LIMIT = 1536 + 256
OUT = costs.ROOT / "E005-1.117_revision"
CHECK = OUT / "preflight.json"


def prompt(c):
    n = len(c["variable_names"])
    return (
        "Solve this binary optimization problem directly. First give a complete "
        "candidate solution. Then check its feasibility and objective, show concise "
        "calculations, and try to improve it. Finish with your best complete solution. "
        "Work without code or external tools.\n\n"
        + c["question"].replace(" Return the maximization objective.", "")
        + '\n\nUse one JSON object of the form {"solution":[0,1,...]} for each solution. '
        + f"Give exactly {n} binary integers in the order x0 through x{n-1}. "
        "The last complete solution is your answer."
    )


def encode(tok, c):
    ids = tok.apply_chat_template(
        [dict(role="user", content=prompt(c))],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    require(0 < len(ids) < 8192, "prompt length")
    return ids


def parse(c, text):
    # Find syntactically complete JSON objects. A semantic error in the last
    # complete answer is never grounds to use a better earlier one.
    decoder = json.JSONDecoder()
    solutions = []
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        start = i
        try:
            obj, end = decoder.raw_decode(text, i)
        except (ValueError, RecursionError, OverflowError):
            i += 1
            continue
        i = end
        if isinstance(obj, dict) and "solution" in obj:
            solutions.append(text[start:end])
    choices = solutions or [text]
    return dict(
        raw=text,
        objects=len(solutions),
        initial=direct.parse(c, choices[0])["x"],
        x=direct.parse(c, choices[-1])["x"],
    )


def binding():
    return dict(
        original=plan.key(),
        limit=LIMIT,
        script=digest(Path(__file__)),
        frozen=digest(Path(frozen.__file__)),
        protocol=costs.SOURCE["base"][1],
    )


def preflight():
    from transformers import AutoTokenizer

    cs = plan.cases()
    tok = AutoTokenizer.from_pretrained(plan.check_model(), local_files_only=True)
    ids = [encode(tok, c) for c in cs]
    current = costs.read("base")
    require(list(current) == [c["id"] for c in cs], "case order")
    # Benchmark length and cohort are locked. No evaluation labels are in prompts.
    h = sealed(
        CHECK,
        dict(binding=binding(), prompts=value_digest(ids), longest=max(map(len, ids))),
    )
    print("PREPARED", len(cs), max(map(len, ids)), h)


def decode(net, tok, items):
    start = time.monotonic()
    text, lens = plan.decode(net, tok, items, LIMIT)
    return text, lens, time.monotonic() - start


def gpu(cs, cfg):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(17)
    device = torch.cuda.get_device_properties(0)
    require(
        device.total_memory / 2**30 > 120 and torch.cuda.is_bf16_supported(), "H200"
    )
    x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
    require(float((x @ x).mean()) == 8, "bf16")
    print("DEVICE", device.name, torch.__version__, flush=True)
    if (OUT / "predictions/frozen.json").is_file():
        frozen.manifest(OUT, cfg, cs)
        return
    net, tok, engine = plan.allocate(71, plan.check_model())
    net.gradient_checkpointing_disable()
    net.eval()
    ids = [encode(tok, c) for c in cs]
    require(value_digest(ids) == load(CHECK)["prompts"], "tokenization")
    # Reuse resume, batching, memory recovery, and sealing. A first JSON
    # object is an initial candidate, so decoding stops at EOS or the cap.
    default = frozen.decode
    try:
        frozen.decode = decode
        frozen.generate(OUT, cfg, cs, ids, net, tok, parse, 48, device.name)
    finally:
        frozen.decode = default


def report(cs, cfg):
    hs, _ = frozen.manifest(OUT, cfg, cs)
    p = BLIND / "references.json"
    require(digest(p) == load(MAN)["references"], "reference")
    gold = load(p)
    rows = []
    for c in cs:
        i = c["id"]
        f = frozen.prediction(OUT, c)
        require(digest(f) == hs[i], "sealed response")
        z = load(f)
        v = z["value"]
        require(
            z["settings"] == cfg and z["case_id"] == i and v == parse(c, v["raw"]),
            "reparse",
        )

        def score(x):
            h, b, q = payload_score(c, x, gold[i]["optimum"])
            require((h, b) == tuple(bits(gold[i], x)[:2]), "payload")
            return h, b, q

        h, b, q = score(v["x"])
        hi, bi, qi = score(v["initial"])
        require(z["completion_tokens"] <= LIMIT, "budget")
        rows.append(
            dict(
                id=i,
                dataset="novel",
                family=c["family"],
                valid=int(v["x"] is not None),
                feasible=b,
                hit=h,
                quality=q,
                objects=v["objects"],
                first_valid=int(v["initial"] is not None),
                first_hit=hi,
                first_feasible=bi,
                first_quality=qi,
                tokens=z["completion_tokens"],
                prompt=z["prompt_tokens"],
                elapsed=z["seconds_per_case"],
            )
        )
    by_id = costs.index(rows)
    writer = costs.read("base")
    groups = {
        key: aggregate([r for r in rows if r["family"] == key])
        for key in sorted({r["family"] for r in rows})
    }
    groups["novel"] = aggregate(rows)
    sealed_rows = sealed(OUT / "rows.json", rows)
    result = dict(
        config=cfg,
        frozen=digest(OUT / "predictions/frozen.json"),
        rows=sealed_rows,
        counts=groups,
        first_hits=sum(r["first_hit"] for r in rows),
        first_feasible=sum(r["first_feasible"] for r in rows),
        multiple=sum(r["objects"] > 1 for r in rows),
        at_limit=sum(r["tokens"] == LIMIT for r in rows),
        quality=sum(r["quality"] for r in rows) / len(rows),
        paired=deltas(writer, by_id),
        cost=costs.compare_pair(writer, by_id, list(writer)),
    )
    print("REPORT", sealed(OUT / "report.json", result), groups["novel"])
    print("PAIRED", result["paired"], result["cost"]["total"])


def main(op):
    if op == "status":
        print(
            len(list((OUT / "predictions").glob("n*.json"))),
            (OUT / "predictions/frozen.json").is_file(),
            (OUT / "report.json").is_file(),
        )
        return
    with worker_lock(OUT / "study.lock"):
        if op == "preflight":
            return preflight()
        require(load(CHECK)["binding"] == binding(), "frozen inputs")
        {"report": report, "gpu": gpu}[op](plan.cases(), dict(check=digest(CHECK)))


if __name__ == "__main__":
    require(sys.argv[2:] in ([], ["base"]), "single checkpoint")
    main(sys.argv[1])
