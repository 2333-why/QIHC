"""Choose the remaining heat-bath schedule from a charged 512-evaluation pilot."""

from collections import defaultdict
from pathlib import Path
import json, time
import numpy as np
from experiments.structure_ablation_v1.study import Queries
from .study import dest, decisions, ARMS, SEEDS, key, MAN, seed, load, save, digest

LABELS = [
    "continue annealing with shared random sites",
    "use independent shuffled sweeps without replacement in each chain",
    "ease feasibility penalty and ramp it back up",
    "cool immediately to one quarter of scheduled temperature",
]


def prompt(c, p, order):
    return (
        "Choose a heat-bath search policy to improve feasibility first and objective second. "
        "16 parallel chains have used 512 evaluations. 1280 more evaluations precede 256 local repair evaluations. "
        "The pilot reports best violation, normalized signed cost (lower is better), number of feasible and distinct chains, flip acceptance and evaluations since last improvement. "
        "Output one digit only.\nProblem: "
        + c["question"]
        + "\nPilot: "
        + json.dumps(p, separators=(",", ":"))
        + "\nOptions: "
        + json.dumps({i: LABELS[j] for i, j in enumerate(order)})
    )


def orders(c, s):
    perm = np.random.default_rng(seed(c["id"], s, "order153")).permutation(4).tolist()
    return [perm, perm[::-1]]


def preference(rows, data):
    pairs = []
    reward = np.zeros(4)
    for r in rows:
        if r["split"] != "dev" or not r["model"]:
            continue
        c = r["case"]
        cid = c["id"]
        for s, d in zip(SEEDS, data[cid], strict=True):
            keys = [key(r["model"], x) for x in d["x"]]
            wins = [i for i, z in enumerate(keys) if z == min(keys)]
            reward[wins] += 1 / len(wins)
            if len(wins) == 1:
                pairs.append(
                    dict(cid=cid, seed=s, winner=wins[0], pilot=d["p"], case=c)
                )
    np.random.default_rng(17).shuffle(pairs)
    return pairs[:256], int(reward.argmax())


def fit(engine, n, b, pairs):
    from experiments.witness_verifier_v1.gpu import logits
    from experiments.pbit_joint_v1.run import optimize, training_status
    from experiments.dcp_transfer_v1.gpu import offload_long_activations

    ids = Queries(engine).ids[:4]
    if not pairs:
        raise RuntimeError("no strict training preferences")

    def backward(i):
        t = pairs[i]
        loss_sum = 0.0
        for order in orders(t["case"], t["seed"]):
            text = prompt(t["case"], t["pilot"], order)
            if len(engine.prefix(text)) >= 3072:
                raise ValueError("training context")
            with offload_long_activations(engine.net.config.hidden_size):
                loss = (
                    -logits(engine, text, ids).log_softmax(-1)[order.index(t["winner"])]
                    * 0.5
                )
                loss.backward()
                loss_sum += float(loss.detach())
        return dict(case_id=t["cid"], loss=loss_sum, weighted_tokens=2)

    out = dest(n) / "trained"
    optimize(
        engine,
        out,
        list(range(len(pairs))),
        1.25e-6,
        backward,
        dict(manifest=b, preferences=digest(dest(n) / "preferences.json")),
    )
    status = training_status(out, len(pairs))
    if not status["passed"]:
        raise ValueError(status)
    save(dest(n) / "training.json", dict(status, sha=digest(out / "adapter.pt")))


def pick(c, s, p, q):
    scores = np.zeros(4)
    for order in orders(c, s):
        z = q.rank(prompt(c, p, order), 4)
        if z is None:
            return 0
        scores[order] += z
    return int(scores.argmax())


def choices(n, b, rows, data, engine, tag, best):
    engine.net.eval()
    groups = defaultdict(list)
    for r in rows:
        c = r["case"]
        if r["model"]:
            groups[(r["split"], c["family"], len(c["variable_names"]))].append(c["id"])
    donors = {
        cid: g[(j + 1) % len(g)] for g in groups.values() for j, cid in enumerate(g)
    }
    for i, r in enumerate(rows, 1):
        c = r["case"]
        cid = c["id"]
        out = dest(n) / tag / (cid + ".json")
        if out.exists():
            if load(out)["manifest"] != b:
                raise ValueError(cid)
            continue
        q = Queries(engine)
        arms = ["real", "blind", "swapped", "rule", "best_train", "random", *ARMS]
        if tag == "chosen" and n == 54:
            arms.append("frozen")
        ends = {a: [] for a in arms}
        indices = []
        for j, (s, d) in enumerate(zip(SEEDS, data[cid], strict=True)):
            if not d:
                for a in arms:
                    ends[a].append(None)
                continue
            donor = donors[cid]
            other = data[donor][j if donor != cid else (j + 1) % 3]["p"]
            acts = {k: l for l, k in enumerate(ARMS)}
            acts.update(
                real=pick(c, s, d["p"], q),
                rule=d["rule"],
                best_train=best,
                random=seed(cid, s, "random153") % 4,
            )
            if tag == "chosen":
                acts["blind"] = pick(c, s, None, q)
                acts["swapped"] = pick(c, s, other, q)
                if n == 54:
                    acts["frozen"] = load(dest(n) / "frozen_base" / (cid + ".json"))[
                        "indices"
                    ][j]["real"]
            indices.append(acts)
            for a in arms:
                if a in acts:
                    ends[a].append(d["x"][acts[a]])
        save(
            out,
            dict(
                manifest=b,
                indices=indices,
                ends=ends,
                calls=q.log,
                donor=donors.get(cid),
            ),
        )
        if i == 1 or i % 50 == 0:
            print("DECIDE", n, tag, i, len(rows))


def gpu(n, b, rows):
    import torch
    from experiments.posttraining_v1.engine import Engine
    from experiments.confirm_v1.common import model_files
    from .study import OLD

    if (
        not torch.cuda.is_bf16_supported()
        or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30
    ):
        raise RuntimeError("GPU")
    m = load(MAN)
    if model_files(Path(m["model"])) != load(OLD)["model_files"]:
        raise ValueError("backbone")
    torch.manual_seed(17)
    data = {r["case"]["id"]: decisions(n, r, b) for r in rows}
    train, best = preference(rows, data)
    print("PREFERENCES", len(train), "FIXED", best)
    test = [r for r in rows if r["split"] != "dev"]
    engine = Engine(Path(m["model"]))
    if n == 54:
        save(dest(n) / "preferences.json", train)
        choices(n, b, test, data, engine, "frozen_base", best)
        torch.cuda.empty_cache()
        fit(engine, n, b, train)
    choices(n, b, test, data, engine, "chosen", best)
