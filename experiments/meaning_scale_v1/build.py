"""Use the checked elimination implementation in both fixed-work replays."""

from pathlib import Path
import hashlib

from experiments.cut_profile_v1 import build as prior
from qihc.experiment_runtime.storage import load, worker_lock, digest

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "paired.cpp"


def fingerprint():
    h = hashlib.sha256(prior.fingerprint().encode())
    for p in (Path(__file__), SOURCE):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


BUILD = prior.prior.orig.BASE / "native" / ("coupled-" + fingerprint())
LIB = BUILD / ("coupled." + prior.prior.orig.EXT)


def check():
    meta = load(BUILD / "built.json")
    if meta["binary"] != digest(LIB) or meta["source"] != fingerprint():
        raise ValueError("native code identity")
    return meta["binary"]


if __name__ == "__main__":
    with worker_lock(BUILD.parent / "compile.lock"):
        BUILD.mkdir(parents=True, exist_ok=True)
        if not (BUILD / "built.json").is_file():
            prior.prior.orig.compile_library(SOURCE, BUILD, LIB, fingerprint())
        print(LIB, check())
