"""One-shot, greedy assignment prediction. Scoring can run on a separate CPU node."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from qihc.experiment_runtime.storage import digest, load, save, worker_lock

BASE = Path(os.getenv("QIHC_BASE", "/inspire/hdd/global_user/czxs25210022/why"))
PARENT = BASE / "results/E005-1.21_witness"
RUN = BASE / "results/E005-1.22_direct"
SYSTEM = (
    "Solve the optimization problem directly. Return only one JSON object "
    'of the form {"solution":[integer,...]} containing your best complete assignment. '
    "Use the stated evaluation variable order, even if the question suggests a different "
    "response format. Provide values, not a mathematical model, algorithm, or code."
)


def instructions(case):
    question = case["question"].replace(
        "Return a bounded integer model in this order.", "Use this assignment order."
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question + "\nOutput exactly "
         + str(len(case["variable_names"])) + " integer values in the specified order."},
    ]


def keyed(c):
    return hashlib.sha256(("17/" + c["dataset"] + "/" + c["id"]).encode()).digest()


def prepare():
    parent = load(PARENT / "manifest.json")
    data = PARENT / "cases.json"
    assert digest(data) == parent["files"][str(data)]
    cases = load(data)
    assert Counter(c["dataset"] for c in cases) == {"nlco": 780, "dcp": 210}
    assert len({(c["dataset"], c["id"]) for c in cases}) == 990
    strata = defaultdict(list)
    for c in sorted(cases, key=keyed):
        key = ("dcp", c["template"]) if c["dataset"] == "dcp" else (
            "nlco", c["stage"], c["id"].split("_")[1])
        strata[key].append(c)
    pilot = [c for key, rows in sorted(strata.items())
             for c in rows[:1 if key[0] == "dcp" else 4]]
    first = {c["id"] for c in pilot}
    ordered = sorted(pilot, key=keyed) + sorted(
        (c for c in cases if c["id"] not in first), key=keyed)
    spec = dict(experiment="E005-1.22", code=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        model=parent["model"], parent_code=parent["code"], source=digest(data),
        pilot=[c["id"] for c in ordered[:len(pilot)]], cases=len(ordered))
    with worker_lock(RUN / "prepare.lock"):
        path = RUN / "manifest.json"
        if path.exists() and load(path) != spec:
            raise RuntimeError("Existing run belongs to a different manifest")
        save(RUN / "cases.json", ordered)
        save(path, spec)
    print("READY", spec["cases"], "pilot", len(pilot))


def item(folder, c):
    return RUN / folder / c["dataset"] / (c["id"] + ".json")


def parse_answer(text, size):
    stripped = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.S | re.I)
    try:
        obj = json.loads(fence.group(1) if fence else stripped)
    except ValueError:
        return None
    x = obj.get("solution") if isinstance(obj, dict) else None
    if (not isinstance(x, list) or len(x) != size or
            any(type(v) is not int or not -(2**62) < v < 2**62 for v in x)):
        return None
    return x


def generate(batch):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    with worker_lock(RUN / "generate.lock"), torch.inference_mode():
        m = load(RUN / "manifest.json")
        pending = [c for c in load(RUN / "cases.json") if not item("answers", c).exists()]
        if not pending:
            return
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16 GPU is required")
        tok = AutoTokenizer.from_pretrained(m["model"], local_files_only=True, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        net = AutoModelForCausalLM.from_pretrained(m["model"], torch_dtype=torch.bfloat16,
            local_files_only=True, device_map={"": 0}, attn_implementation="sdpa").eval()
        print("GPU", torch.cuda.get_device_name(0), "pending", len(pending))
        for i in range(0, len(pending), batch):
            chunk = pending[i:i+batch]
            texts = [tok.apply_chat_template(instructions(c), tokenize=False,
                add_generation_prompt=True, enable_thinking=False) for c in chunk]
            inp = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(net.device)
            start = time.monotonic()
            out = net.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=1024,
                               pad_token_id=tok.pad_token_id)
            suffix = out[:, inp.input_ids.shape[1]:].tolist()
            for c, ids in zip(chunk, suffix):
                answer = tok.decode(ids, skip_special_tokens=True)
                save(item("answers", c), dict(id=c["id"], dataset=c["dataset"], text=answer,
                     x=parse_answer(answer, len(c["variable_names"])),
                     generated_tokens=sum(v != tok.pad_token_id for v in ids)))
            print("answers +", len(chunk), i + len(chunk), "/", len(pending),
                  "batch_seconds", round(time.monotonic() - start, 1))


def grade(c):
    from experiments.pbit_stack_v1.cpu import evaluate
    path = item("scores", c)
    if path.exists():
        return load(path)
    ans = load(item("answers", c))
    ref = load(PARENT / "reference" / c["dataset"] / (c["id"] + ".json"))
    x = ans["x"]
    try:
        actual = evaluate(c["dataset"] == "dcp", ref, ref["ref"], {"x": x})
    except RuntimeError as e:
        if "Reference check inconclusive:" not in str(e):
            raise
        actual = dict(hit=False, feasible=False, gap=None, status="reference_unknown")
    prior = load(PARENT / "scored" / c["dataset"] / (c["id"] + ".json"))
    dcp = c["dataset"] == "dcp"
    choice = int(not dcp)
    terminal = "exchange_17" if dcp else "schedule_17"
    row = dict(id=c["id"], dataset=c["dataset"], parsed=x is not None,
               feasible=bool(actual["feasible"]), hit=bool(actual["hit"]), gap=actual["gap"],
               unknown=actual.get("status") == "reference_unknown",
               pbit=bool(prior["metrics"][terminal][choice]["hit"]),
               scip=bool(prior["metrics"]["scip_17"][choice]["hit"]))
    save(path, row)
    return row


def summary(rows, n):
    obj = dict(expected=n, completed=len(rows))
    for k in ("parsed", "feasible", "hit", "unknown", "pbit", "scip"):
        obj[k] = sum(r[k] for r in rows)
    for k in ("pbit", "scip"):
        obj[k+"_direct_only"] = sum(r["hit"] and not r[k] for r in rows)
        obj[k+"_other_only"] = sum(r[k] and not r["hit"] for r in rows)
    return obj


def score():
    from concurrent.futures import ProcessPoolExecutor
    with worker_lock(RUN / "score.lock"):
        cases = load(RUN / "cases.json")
        ready = [c for c in cases if item("answers", c).exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = dict(zip((c["id"] for c in ready), pool.map(grade, ready)))
        m = load(RUN / "manifest.json")
        slices = dict(nlco=[c for c in cases if c["dataset"] == "nlco"],
                      dcp=[c for c in cases if c["dataset"] == "dcp"],
                      dcp159=[c for c in cases if c.get("main") and c["dataset"] == "dcp"],
                      nlco_main=[c for c in cases if c.get("stage") == "main" and c["dataset"] == "nlco"],
                      nlco_scale=[c for c in cases if c.get("stage") == "scale" and c["dataset"] == "nlco"])
        for k in ("nlco", "dcp"):
            slices["pilot_"+k] = [c for c in slices[k] if c["id"] in m["pilot"]]
        groups = {k: summary([rows[c["id"]] for c in cs if c["id"] in rows], len(cs))
                  for k, cs in slices.items()}
        result = dict(experiment=m["experiment"], code=m["code"], model=m["model"],
                      complete=len(rows)==len(cases), groups=groups)
        save(RUN / "report.json", result)
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "gpu", "score"))
    parser.add_argument("--batch", type=int, default=12)
    opts = parser.parse_args()
    if opts.command == "prepare":
        prepare()
    elif opts.command == "gpu":
        if opts.batch < 1:
            parser.error("batch must be positive")
        generate(opts.batch)
    else:
        score()
