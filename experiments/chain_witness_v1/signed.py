"""Use the existing zero incumbent when the greedy start has negative weight.

Compile separately so prior workers and the positive-weight path stay pinned.
"""

import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from experiments.cut_profile_v1 import engine, build
from qihc.experiment_runtime.storage import load, digest, worker_lock, value_digest
from .certificate import need

orig = build.prior.orig


def fingerprint():
    h = hashlib.sha256(build.fingerprint().encode("ascii"))
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


FOLDER = orig.BASE / "native" / ("signed-" + fingerprint())
LIB = FOLDER / ("signed." + orig.EXT)


def compile_signed():
    with worker_lock(FOLDER.parent / "compile.lock"):
        FOLDER.mkdir(parents=True, exist_ok=True)
        if not (FOLDER / "built.json").is_file():
            src = build.SOURCE.read_text(encoding="utf-8")
            marker = "require(gv>=0);"
            need(
                src.count(marker) == 1
                and "return -2147483647;"
                in (orig.HERE / "native.cpp").read_text(encoding="utf-8"),
                "signed start contract",
            )
            patch = """require(gv!=-2147483647);
        if(gv<0){fill(warm.begin(),warm.end(),-1);gv=0;}"""
            # Keep compilation flags, clocks, visit loop and tie-breaking identical.
            src = src.replace(marker, patch).replace(
                "../scale_matched_v1/matched.cpp", build.prior.SOURCE.as_posix()
            )
            f = FOLDER / "signed.cpp"
            f.write_text(src, encoding="utf-8", newline="\n")
            orig.compile_library(f, FOLDER, LIB, fingerprint())
        print("SIGNED", check())


def check():
    meta = load(FOLDER / "built.json")
    need(
        meta["source"] == fingerprint() and meta["binary"] == digest(LIB),
        "signed binary",
    )
    return meta["binary"]


@lru_cache(None)
def library():
    check()
    dll = C.CDLL(str(LIB))
    dll.profile_cut.argtypes = engine.library().profile_cut.argtypes
    return dll


def run(n, e, seed, method, ms):
    engine.verify_edges(n, e)
    need(method in engine.ARMS and 0 < seed < 2**31 and 0 < ms <= 60000, "arguments")
    answers = np.empty(n, np.uint8)
    stats = np.zeros(24, np.float64)
    ret = library().profile_cut(
        n,
        len(e),
        e.ctypes.data,
        int(method[-1]),
        engine.CODES[method[:-1]],
        seed,
        ms,
        answers.ctypes.data,
        stats.ctypes.data,
    )
    need(ret == 0, "signed kernel return " + str(ret))
    info = {
        k: float(v) if k.endswith("_ms") or k == "guard" else int(v)
        for k, v in zip(engine.STATS, stats)
    }
    return engine.check(
        dict(arm=method, budget=ms, seed=seed, stats=info, answer=engine.blob(answers)),
        n,
        e,
        method,
        ms,
    )


def record(timed, p, f, nonce, n, e, seed, method):
    if f.exists() or (e[:, 2] > 0).all():
        return timed.record(p, f, nonce, n, e, seed, method, True)
    r = run(n, e, seed, method, timed.CAP)
    return timed.base.seal(f, dict(nonce=nonce, sha=value_digest(r), result=r))


if __name__ == "__main__":
    compile_signed()
