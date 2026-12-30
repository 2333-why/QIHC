"""Export the four 32B checkpoints and the answer controls on New.

CPU only. Re-tokenize the actual messages, including both notes exchanges.
Read only sealed files. No generated working notes leave the archive.
"""

import csv
import hashlib
from io import StringIO
import json
from pathlib import Path

from .verify import check
from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock
from experiments.blind_transfer_v1 import common as main, preflight
from experiments.direct_comparison_v1 import direct
from experiments.answer_revision_v1 import run as revision
from experiments.direct_planning_v1 import run as planning
from experiments.short_planning_v1 import run as short
from experiments.contract_feedback_v1.projection import project

MANIFEST = "82a6882d6ac1fe79f2c5f3285c369782d551327c4492825df38de1b772c16fcb"
DECISIONS = {
    "base": "573b6795b4e09bd1c0a31b0c5805137d4bd271a8898a8e77e76179d315471f25",
    "sft": "235815f0f89e9cb6d33d2516e8422dfe8e3d88e373db17ec6ba7bf6347e7dd95",
    "equal": "7f2a556d66a7bb82b78cd2ca8353cd07ed9f1a5ab44e00b5b03e42d1fe925fe3",
    "fresh": "32effe106131c5017c8bd7322507d66a0f0d83a66bf672f8559ebd815211aa06",
}
ANSWERS = {
    (
        "base",
        "direct",
    ): "460bb363940eb9a0b09b4d6fd8322dfe201682f63ccfb4cd4e2daa8429828c3c",
    (
        "sft",
        "direct",
    ): "8f5dc39635f5e52e0e3641229b9fccd8d8dd6a3c7e530fdce9dc4323224915dd",
    (
        "fresh",
        "direct",
    ): "95d0f4e92fa68b35c59d2851ffecd03bb27c46aa84ee884d1041f145122351d4",
    (
        "base",
        "two_turn",
    ): "6c6f874829ee21592ad7460f0f5877d8daf515bbf302b84ecdd62f3846a25725",
    (
        "base",
        "short_notes",
    ): "c61b18331e5fc3f0ea2cb83620832cc1ce38739574579aec72e4f6e0cd18a706",
    (
        "base",
        "revision",
    ): "73e40848e901a5727187d9d38ea6b0687b1c8d6d296501606150bc4016923114",
}
OUT = short.OUT / "evidence_20261230_001"
ARMS = ("full", "local", "raw", "raw_local", "sampled", "displaced", "metropolis")


def locked(path, pin):
    check(digest(path) == pin, "snapshot " + path.name)
    return load(path)


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def seal(folder, stem, rows):
    file = folder / (stem + ".csv")
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    payload = buf.getvalue().encode("utf8")
    if file.exists():
        check(file.read_bytes() == payload, "existing " + stem)
    else:
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(file)
    print(
        stem, len(rows), len(payload), hashlib.sha256(payload).hexdigest(), flush=True
    )


def request(c):
    return dict(
        id=c["id"],
        n=len(c["variable_names"]),
        question=c["question"],
        program=preflight.prompt(c),
        direct=direct.prompt(c),
        revision=revision.prompt(c),
        notes=planning.planning(c),
        reply=planning.reply(c),
    )


def answers(cs, tok, responses):
    for (tag, route), pin in ANSWERS.items():
        plans = route in ("short_notes", "two_turn")
        folder = {
            "direct": direct.OUT / tag,
            "revision": revision.OUT,
            "short_notes": short.OUT,
            "two_turn": planning.OUT,
        }[route]
        files = folder / "predictions"
        frozen = locked((folder if plans else files) / "frozen.json", pin)
        for c in cs:
            q = c["id"]
            row = locked(files / (q + ".json"), frozen["hashes"][q])
            value = row["value"]
            check(row["case_id"] == q, "assignment id")
            if plans:
                a = len(planning.encode(tok, c))
                b = len(planning.encode(tok, c, row["notes"]))
                check(a + b == row["prompt_tokens"], "notes input")
                responses[tag, q][route + "_first_input"] = a
                responses[tag, q][route + "_second_input"] = b
            else:
                reader = direct if route == "direct" else revision
                check(
                    len(reader.encode(tok, c)) == row["prompt_tokens"],
                    "assignment input",
                )
            parser = revision.parse if route == "revision" else direct.parse
            check(value == parser(c, value["raw"]), "assignment parsing")
            responses[tag, q][route] = dumps(value["x"])
            if route == "revision":
                responses[tag, q]["first_revision"] = dumps(value["initial"])
        print(tag, route, len(cs), flush=True)


def export():
    from transformers import AutoTokenizer

    manifest = locked(main.MAN, MANIFEST)
    cases = locked(main.OUT / "cases.json", manifest["cases"])
    cs = [c for c in cases if c["dataset"] == "novel"]
    check(len({c["id"] for c in cs}) == len(cs) == 432, "New panel")
    tok = AutoTokenizer.from_pretrained(main.CHECKPOINTS["base"], local_files_only=True)
    prompts = [request(c) for c in cs]
    lengths = {c["id"]: len(preflight.encode(tok, c)) for c in cs}
    models, responses = [], {}
    for tag, pin in DECISIONS.items():
        path = main.OUT / "decisions" / tag
        lock = locked(path / "frozen.json", pin)
        check(lock["binding"]["seeds"] == [17, 29, 43], "seed order")
        for c in cs:
            q = c["id"]
            d = locked(main.decision(tag, c), lock["hashes"][q])
            pred = locked(main.pred(tag, c), d["prediction"])
            check(
                d["case"] == pred["case_id"] == q and d["binding"] == lock["binding"],
                "decision",
            )
            check(pred["prompt_tokens"] == lengths[q], "program input")
            draft = pred["value"]["model"]
            after, rule = project(c["question"], draft)
            check(rule == d["kind"] and value_digest(after) == d["model"], "feedback")
            models.append(
                dict(
                    id=q,
                    stage=tag,
                    draft=dumps(draft),
                    rule=rule,
                    corrected=dumps(after) if draft != after else "",
                )
            )
            row = dict(id=q, stage=tag)
            for arm in ARMS:
                check(len(d["out"][arm]) == 3, "search decisions")
                row[arm] = dumps(d["out"][arm])
            for arm in ("highs", "highs_raw"):
                row[arm] = dumps(d["exact"][arm])
            for arm in (
                "direct",
                "revision",
                "first_revision",
                "short_notes",
                "two_turn",
                "short_notes_first_input",
                "short_notes_second_input",
                "two_turn_first_input",
                "two_turn_second_input",
            ):
                row[arm] = ""
            responses[tag, q] = row
        print("programs", tag, len(cs), flush=True)
    answers(cs, tok, responses)
    with worker_lock(OUT / "export.lock"):
        seal(OUT, "new_requests", prompts)
        seal(OUT, "new_programs", models)
        seal(OUT, "new_returns", list(responses.values()))


if __name__ == "__main__":
    export()
