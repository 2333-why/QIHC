"""Direct text-only solving with a separate planning turn. No program or solver calls."""

from pathlib import Path
import sys, time, gc
import numpy as np
from experiments.direct_comparison_v1 import direct
from experiments.direct_comparison_v1.evaluate import aggregate, comparison
from experiments.blind_transfer_v1 import common as src
from experiments.blind_transfer_v1.common import (
    digest,
    load,
    save,
    require,
    worker_lock,
    value_digest,
    STOP,
    BASE,
    MAN,
)
from experiments.blind_transfer_v1.preflight import lane_file, model_id
from experiments.blind_transfer_v1.infer import allocate
from experiments.blind_transfer_v1.replay import sealed
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm

OUT = BASE / "results/E005-1.106_planning"
CHECK = OUT / "preflight.json"
PLAN_LIMIT = 1536
FINAL_LIMIT = 256
MODEL = "base"
DIRECT = "84669b3e334ff0882f7bbf69a8591db13cfc536c8f295d7de114a26054f02392"
GUIDED = "5f0f6dd5836c49c7e860921dcd89ffc6453402f5deb94ef8606df83ee1a60d78"


def planning(c):
    return (
        "Solve the following optimization problem. Construct a concrete feasible "
        "solution, check the objective and every constraint, and try to improve the "
        "solution. Show your calculations concisely. Keep the best full assignment "
        "you find in the specified index order. Use only the given information. "
        "Work without code or external tools.\n\n"
        + c["question"].replace(" Return the maximization objective.", "")
    )


def reply(c):
    n = len(c["variable_names"])
    return (
        "Now give your best feasible solution. Check the index order and count "
        'of entries. Output one JSON object of the form {"solution":[0,1,...]} '
        f"with exactly {n} binary integers for x0 through x{n-1}, and nothing else."
    )


def messages(c, notes=None):
    turns = [dict(role="user", content=planning(c))]
    if notes is not None:
        turns.extend(
            [dict(role="assistant", content=notes), dict(role="user", content=reply(c))]
        )
    return turns


def encode(tok, c, notes=None):
    ids = tok.apply_chat_template(
        messages(c, notes),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    require(0 < len(ids) < 8192, "prompt")
    return ids


def cases():
    require(digest(MAN) == direct.EXPECTED, "cohort")
    cs = [c for c in src.inputs()[1] if c["dataset"] == "novel"]
    require(len(cs) == 432, "all primary cases")
    return cs


def key():
    return dict(
        code=digest(Path(__file__)),
        protocol=digest(Path(direct.__file__)),
        inputs=digest(MAN),
        checkpoint=digest(lane_file(71)),
        limits=[PLAN_LIMIT, FINAL_LIMIT],
    )


def check_model():
    p = src.CHECKPOINTS[MODEL]
    z = load(lane_file(71))["binding"]
    require(z["inputs"] == direct.EXPECTED and z["model"] == model_id(p), "checkpoint")
    return p


def preflight():
    from transformers import AutoTokenizer

    cs = cases()
    tok = AutoTokenizer.from_pretrained(check_model(), local_files_only=True)
    prompts = [encode(tok, c) for c in cs]
    h = dict(
        key=key(),
        prompts=value_digest(prompts),
        second=value_digest([encode(tok, c, "work") for c in cs]),
    )
    print("PREPARED", len(cs), max(map(len, prompts)), sealed(CHECK, h))


def decode(net, tok, items, limit):
    import torch

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    width = max(map(len, items))
    ids = torch.full((len(items), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, v in enumerate(items):
        ids[i, -len(v) :] = torch.tensor(v)
        mask[i, -len(v) :] = 1
    with torch.inference_mode():
        answer = net.generate(
            input_ids=ids.cuda(),
            attention_mask=mask.cuda(),
            max_new_tokens=limit,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.0,
            pad_token_id=pad,
        )
    outputs = answer[:, width:].tolist()
    lengths = []
    for line in outputs:
        u = len(line)
        while u and line[u - 1] == pad:
            u -= 1
        lengths.append(u)
    return tok.batch_decode(outputs, skip_special_tokens=True), lengths


def run_batch(batch, tok, net, first):
    t = time.monotonic()
    a = [first[c["id"]] for c in batch]
    notes, nn = decode(net, tok, a, PLAN_LIMIT)
    b = [encode(tok, c, w) for c, w in zip(batch, notes, strict=True)]
    texts, nt = decode(net, tok, b, FINAL_LIMIT)
    seconds = (time.monotonic() - t) / len(batch)
    return [
        dict(
            value=direct.parse(c, raw),
            notes=note,
            plan_tokens=s,
            prompt_tokens=len(u) + len(v),
            final_tokens=k,
            completion_tokens=s + k,
            batch_size=len(batch),
            seconds_per_case=seconds,
        )
        for c, note, s, u, v, raw, k in zip(
            batch, notes, nn, a, b, texts, nt, strict=True
        )
    ]


def path(c):
    return OUT / "predictions" / (c["id"] + ".json")


def gpu():
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(17)
    gpu = torch.cuda.get_device_properties(0)
    require(gpu.total_memory / 2**30 > 120 and torch.cuda.is_bf16_supported(), "H200")
    a = torch.ones((8, 8), dtype=torch.bfloat16, device="cuda")
    require(float((a @ a).mean()) == 8, "bf16")
    print("DEVICE", gpu.name, torch.__version__, flush=True)
    cs = cases()
    lock = digest(CHECK)
    q = load(CHECK)
    require(q["key"] == key(), "settings")
    pending = []
    for c in cs:
        if path(c).exists():
            z = load(path(c))
            require(z["case_id"] == c["id"] and z["lock"] == lock, "resume")
        else:
            pending.append(c)
    if pending:
        net, tok, engine = allocate(71, check_model())
        net.gradient_checkpointing_disable()
        net.eval()
        first = {c["id"]: encode(tok, c) for c in cs}
        require(
            q["prompts"] == value_digest(list(first.values()))
            and q["second"] == value_digest([encode(tok, c, "work") for c in cs]),
            "tokenizer",
        )
        ranked = sorted(cs, key=lambda c: (len(first[c["id"]]), c["id"]))
        groups = [ranked[i : i + 48] for i in range(0, len(ranked), 48)]
        n = len(cs) - len(pending)
        while groups:
            batch = groups.pop(0)
            if all(path(c).exists() for c in batch):
                continue
            require(time.time() < STOP - 30, "deadline")
            split = False
            try:
                records = run_batch(batch, tok, net, first)
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                split = True
            if split:
                gc.collect()
                torch.cuda.empty_cache()
                mid = len(batch) // 2
                groups[:0] = [batch[:mid], batch[mid:]]
                print("SPLIT", len(batch), flush=True)
                continue
            for c, v in zip(batch, records, strict=True):
                if not path(c).exists():
                    save(
                        path(c), dict(case_id=c["id"], lock=lock, device=gpu.name, **v)
                    )
                    n += 1
            print(
                "DONE",
                n,
                len(cs),
                round(len(batch) * v["seconds_per_case"], 2),
                flush=True,
            )
    print(
        "FROZEN",
        sealed(
            OUT / "frozen.json",
            dict(lock=lock, hashes={c["id"]: digest(path(c)) for c in cs}),
        ),
    )


def score():
    cs = cases()
    p = OUT / "frozen.json"
    f = load(p)
    require(
        load(CHECK)["key"] == key()
        and f["lock"] == digest(CHECK)
        and f["hashes"] == {c["id"]: digest(path(c)) for c in cs},
        "frozen",
    )
    direct0 = direct.OUT / MODEL / "report.json"
    main = src.OUT / "reports/fresh.json"
    a = src.OUT / "references.json"
    require(
        digest(direct0) == DIRECT
        and digest(main) == GUIDED
        and digest(a) == load(MAN)["references"],
        "scoring inputs",
    )
    refs = load(a)
    rows = []
    for c in cs:
        u = load(path(c))
        i = c["id"]
        z = u["value"]
        require(
            i == u["case_id"]
            and u["lock"] == f["lock"]
            and z == direct.parse(c, z["raw"]),
            "row",
        )
        h, v, _ = bits(refs[i], z["x"])
        rows.append(
            dict(
                id=i,
                dataset=c["dataset"],
                family=c["family"],
                hit=h,
                feasible=v,
                valid=int(z["x"] is not None),
                tokens=u["completion_tokens"],
                plan=u["plan_tokens"],
                final=u["final_tokens"],
                prompt=u["prompt_tokens"],
                elapsed=u["seconds_per_case"],
            )
        )

    def primary(file):
        a = [v for v in load(file)["rows"] if v["dataset"] == "novel"]
        require([c["id"] for c in cs] == [v["id"] for v in a], "ordered ids")
        return a

    diff = np.array(
        [r["hit"] - a["hit"] for r, a in zip(rows, primary(direct0), strict=True)]
    )
    tests = dict(
        plan_vs_direct=paired(rows, diff),
        guided_vs_plan=comparison(primary(main), rows),
    )
    holm(list(tests.values()))
    g = {
        s: aggregate([r for r in rows if r["family"] == s])
        for s in sorted({c["family"] for c in cs})
    }
    g["novel"] = aggregate(rows)
    limits = dict(
        plan=sum(v["plan"] == PLAN_LIMIT for v in rows),
        answer=sum(v["final"] == FINAL_LIMIT for v in rows),
    )
    z = sealed(OUT / "rows.json", rows)
    result = dict(
        frozen=digest(p),
        code=digest(Path(__file__)),
        references=[DIRECT, GUIDED],
        rows=z,
        counts=g,
        tests=tests,
        limits=limits,
    )
    print("REPORT", sealed(OUT / "report.json", result), g["novel"], limits)
    print(tests)


if __name__ == "__main__":
    op = sys.argv[1]
    require(sys.argv[2:] in ([], ["base"]), "only unadapted Qwen3-32B")
    if op == "status":
        print(
            len(list((OUT / "predictions").glob("n*.json"))),
            (OUT / "frozen.json").is_file(),
            (OUT / "report.json").is_file(),
        )
    else:
        with worker_lock(OUT / "study.lock"):
            {"gpu": gpu, "preflight": preflight, "report": score}[op]()
