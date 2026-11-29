"""CPU preparation reads the completed parent experiment once."""

from collections import Counter, defaultdict
import random
from pathlib import Path

from experiments.pbit_stack_v1 import common as stack
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import load, save, value_digest, worker_lock
from .common import ARCHIVE, RUN, parent, path, sha, source_files, state
from .evidence import parent_id, train_rows


def select(rows, tok):
    strata = defaultdict(list)
    audit = Counter()
    held = []
    for r in rows:
        if len(tok.encode(r["prompt"])) + 128 > 8192:
            audit["overlength"] += 1
            continue
        # Variants of the same original stay together.
        if seed(parent_id(r["id"]), "validation") % 5 == 0:
            held.append(r)
        else:
            strata[r["dataset"], r["task"], r["label"]].append(r)
    rng = random.Random(17)
    for group in strata.values():
        rng.shuffle(group)
    selected = []
    while any(strata.values()) and len(selected) < 320:
        for k in sorted(strata):
            if strata[k] and len(selected) < 320:
                selected.append(strata[k].pop())
                audit["/".join(map(str, k))] += 1
    rng.shuffle(selected)
    rng.shuffle(held)
    if not selected or not held:
        raise ValueError("Empty verifier training or validation split")
    return selected, held, audit


def prepare():
    from transformers import AutoTokenizer

    for old in (parent.RUN, stack.RUN):
        dest, source = RUN.resolve(), old.resolve()
        if dest == source or source in dest.parents or dest in source.parents:
            raise ValueError("Choose an independent E005-1.21 result directory")
    with worker_lock(RUN / "prepare.lock"):
        if (RUN / "manifest.json").exists():
            print("READY", state(True)["counts"])
            return
        if load(parent.RUN / "report.json") != load(ARCHIVE):
            raise ValueError("Expected E005-1.20 completed archive")
        m = load(parent.RUN / "manifest.json")
        if m["code"] != load(ARCHIVE)["source"]:
            raise ValueError("Wrong parent preparation")
        files = {}

        def frozen(f):
            if sha(f) != m["files"][str(f)]:
                raise ValueError(f"Changed parent file {f}")
            return load(f)

        cases = frozen(parent.RUN / "cases.json")
        corpus = frozen(parent.RUN / "corpus.json")
        tok = AutoTokenizer.from_pretrained(m["model"], local_files_only=True)
        training, validation, audit = select(train_rows(corpus, cases), tok)

        def write(out, data):
            save(out, data)
            files[str(out)] = sha(out)

        write(RUN / "train.json", training)
        write(RUN / "validation.json", validation)
        # Explicit allowlist for inference. Holdout scores live in the CPU scoring tree.
        fields = (
            "id",
            "dataset",
            "question",
            "variable_names",
            "public_domains",
            "stage",
            "main",
            "template",
        )
        cohort = [{k: c[k] for k in fields if k in c} for c in cases]
        write(RUN / "cases.json", cohort)
        loss_ids = defaultdict(list)
        for index, c in enumerate(cohort, 1):
            champion = parent.historical(c)["champion"]
            model = load(stack.path("predictions", c, champion))["model"]
            fingerprints = frozen(parent.path("historical", c, "fingerprints"))
            if value_digest(model) != fingerprints["champion"]:
                raise ValueError("Unmatched champion")
            write(path("incumbent", c), model)
            history = frozen(parent.path("historical", c, "rows"))
            for arm in parent.NEW:
                fingerprints[arm] = value_digest(
                    load(parent.path("predictions", c, arm))["model"]
                )
                for t in parent.TERMINALS:
                    for s in stack.seed_list(c, t):
                        history[f"{arm}__{t}__{s}"] = load(
                            parent.path("scores", c, arm + "__" + t, s)
                        )
            write(
                path("fingerprints", c), {fp: arm for arm, fp in fingerprints.items()}
            )
            write(path("history", c), history)
            orig = parent.prior.original_artifact(c)
            original = frozen(orig)
            # Store only the scores' inputs, no gold in train or inference records.
            is_dcp = c["dataset"] == "dcp"
            ref = (
                frozen(Path(original["reference"])) if is_dcp else original["reference"]
            )
            write(
                path("reference", c),
                dict(gold=None if is_dcp else original["gold"], ref=ref),
            )
            if is_dcp:

                for a, b in (("champion", "joint"), ("replay", "mixed")):
                    if (
                        history[a + "__schedule__17"]["hit"]
                        and not history[b + "__schedule__17"]["hit"]
                    ):
                        loss_ids[a + "_to_" + b].append(
                            dict(
                                id=c["id"],
                                template=c["template"],
                                models={arm: fingerprints[arm] for arm in (a, b)},
                                endpoints={
                                    arm
                                    + "__"
                                    + t: {
                                        k: history[f"{arm}__{t}__17"].get(k)
                                        for k in (
                                            "valid",
                                            "feasible",
                                            "hit",
                                            "gap",
                                            "feedback",
                                        )
                                    }
                                    for arm in (a, b)
                                    for t in parent.TERMINALS
                                },
                            )
                        )
            if index % 100 == 0:
                print("verified parent cases", index, "/", len(cohort), flush=True)
        write(RUN / "parent_loss_ids.json", loss_ids)
        paths = dict(
            model=m["model"],
            generator={k: m["adapters"][k] for k in ("nlco", "dcp")},
            judge=m["judges"]["nlco"],
        )
        for f in {*paths["generator"].values(), paths["judge"]}:
            files[f] = m["files"][f]
        for f, h in m["model_files"].items():
            files[str(Path(m["model"]) / f)] = h
        for f, h in files.items():
            if sha(Path(f)) != h:
                raise ValueError(f"Unverified input: {f}")
        counts = dict(
            cases=len(cohort),
            train=len(training),
            validation=len(validation),
            training_strata=dict(audit),
        )
        save(
            RUN / "manifest.json",
            dict(
                code=parent.version(),
                source_files=source_files(),
                files=files,
                counts=counts,
                **paths,
            ),
        )
        print("READY", counts, flush=True)
