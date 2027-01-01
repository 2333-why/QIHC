"""Compile the compact kernels alongside the unchanged clock-matched comparators."""

from pathlib import Path
import hashlib

from experiments.cut_orientation_v1 import build as previous
from experiments.cut_orientation_v1.build import change, ORIG, digest, worker_lock, load

HERE = Path(__file__).resolve().parent
HEADER = HERE / "compact.h"


def fingerprint():
    h = hashlib.sha256(previous.fingerprint().encode())
    for f in (Path(__file__), HEADER):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


DIR = ORIG.BASE / "native" / ("compact-" + fingerprint())
LIB = DIR / ("compact." + ORIG.EXT)
SRC = DIR / "compact.cpp"


def kernel():
    src = previous.kernel()
    src = change(
        src,
        "// Test-only interface.",
        f'#include "{HEADER.as_posix()}"\n// Test-only interface.',
    )
    src = change(
        src,
        "method==32 || method==45)",
        "method==32 || method==45 || method==65 || method==72)",
    )
    src = change(
        src,
        "if(method==25 || method==45)timed_block_search",
        """if(method==65)compact::search<true>(g,p,r);
                else if(method==72)compact::search<false>(g,p,r);
                else if(method==25 || method==45)timed_block_search""",
    )
    return src


def check():
    m = load(DIR / "built.json")
    if m["source"] != fingerprint() or m["binary"] != digest(LIB):
        raise ValueError("kernel identity")
    return m["binary"]


if __name__ == "__main__":
    with worker_lock(DIR.parent / "compile.lock"):
        DIR.mkdir(parents=True, exist_ok=True)
        if not (DIR / "built.json").is_file():
            SRC.write_text(kernel(), encoding="utf8", newline="\n")
            ORIG.compile_library(SRC, DIR, LIB, fingerprint())
        print(LIB, check())
