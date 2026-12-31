"""Compile both the original solvers and their matched single-site controls."""

import hashlib
from pathlib import Path
from experiments.scale_cut_v1 import build as orig
from qihc.experiment_runtime.storage import digest, worker_lock, load

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "matched.cpp"


def fingerprint():
    key = hashlib.sha256(orig.fingerprint().encode())
    for f in [SOURCE, HERE / "window.h", Path(__file__)]:
        key.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return key.hexdigest()[:16]


BUILD = orig.BASE / "native" / ("matched-" + fingerprint())
LIB = BUILD / ("matched." + orig.EXT)
if __name__ == "__main__":
    with worker_lock(BUILD.parent / "compile.lock"):
        for folder, source, lib, tag in (
            (orig.BUILD, orig.HERE / "native.cpp", orig.LIB, orig.fingerprint()),
            (BUILD, SOURCE, LIB, fingerprint()),
        ):
            meta = folder / "built.json"
            folder.mkdir(parents=True, exist_ok=True)
            if not meta.exists():
                orig.compile_library(source, folder, lib, tag)
            record = load(meta)
            if record["binary"] != digest(lib) or record["source"] != tag:
                raise ValueError("changed binary")
            print(lib, record["binary"])
