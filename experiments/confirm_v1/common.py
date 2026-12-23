from pathlib import Path
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from .assets import BASE, ROOT

OUT = BASE / "results/E005-1.46-49_confirm"
MAN = OUT / "manifest.json"
SEEDS = (17, 29, 43)


def run(n):
    return OUT / f"E005-1.{n}"


def code():
    return {
        f.name: digest(f)
        for f in Path(__file__).parent.glob("*.py")
        if f.name != "test_confirm.py"
    }


def inputs(n):
    m = load(MAN)
    if code() != m["code"] or digest(OUT / "cases.json") != m["cases"]:
        raise ValueError("binding")
    rows = [
        c for c in load(OUT / "cases.json") if (c["dataset"] == "confirm") == (n != 49)
    ]
    if not rows:
        raise ValueError("empty")
    return m, rows


def model_files(p):
    return {
        f.name: [
            f.stat().st_size,
            digest(f) if f.suffix != ".safetensors" else f.stat().st_mtime_ns,
        ]
        for f in p.iterdir()
        if f.is_file() and f.suffix in (".json", ".safetensors", ".txt")
    }


def small():
    from .assets import digest as stream, SHARDS, REV

    f = OUT / "small.json"
    if f.exists():
        if load(f)["files"] != model_files(ROOT):
            raise ValueError("changed model")
        return
    for i, h in enumerate(SHARDS, 1):
        if stream(ROOT / f"model-{i:05d}-of-00003.safetensors") != h:
            raise ValueError("model")
    save(f, dict(revision=REV, sha=SHARDS, files=model_files(ROOT)))
