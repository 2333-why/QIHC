"""Build with the original site updates and the existing component observer.

No file in the historical source trees is modified. The site test hook moves
from each prefix to the end of a sweep in a generated translation unit. This
avoids an inner-loop branch in the timed method. Both templates are compiled
so that the test can compare every lane and restart to the original.
"""

from pathlib import Path
from hashlib import sha256

from experiments.scale_cut_v1 import build as base
from experiments.scale_matched_v1 import build as sites
from experiments.scale_topology_v1 import build as components
from qihc.experiment_runtime.storage import worker_lock, load, digest

HERE = Path(__file__).resolve().parent
EXTRA = HERE / "cyclic.cpp"


def loops():
    content = sites.SOURCE.read_text(encoding="utf8")
    original = content[
        content.index("using Rows=") : content.index("API int matched_cut")
    ]
    body = original[original.index("template<class Observer=NoObserver>") :]
    for old, new in (
        ("static void sites(", "static void combined_sites("),
        ("check(x,score,p,-1,-1);", ""),
        ("check(x,score,p,i,z);", ""),
        ("l.visits+=8LL*g.n;", "l.visits+=8LL*g.n; check(x,score,p,z+1,sweeps);"),
    ):
        if body.count(old) != 1:
            raise ValueError("unexpected site kernel version")
        body = body.replace(old, new)
    return original + "\n" + body


def fingerprint():
    tag = sha256(components.fingerprint().encode())
    for file in (Path(__file__), EXTRA):
        tag.update(file.read_text(encoding="utf8").encode())
    tag.update(loops().encode())
    return tag.hexdigest()[:16]


BUILD = base.BASE / "native" / ("crossover-" + fingerprint())
LIB = BUILD / ("crossover." + base.EXT)


def build():
    with worker_lock(BUILD.parent / "compile.lock"):
        BUILD.mkdir(exist_ok=True)
        if not (BUILD / "built.json").exists():
            source = BUILD / "driver.cpp"
            source.write_text(
                '#include "'
                + components.SOURCE.as_posix()
                + '"\n'
                + loops()
                + '\n#include "'
                + EXTRA.as_posix()
                + '"\n',
                encoding="utf8",
            )
            base.compile_library(source, BUILD, LIB, fingerprint())
        meta = load(BUILD / "built.json")
        if meta["binary"] != digest(LIB) or meta["source"] != fingerprint():
            raise RuntimeError("wrong crossover binary")
        print(LIB, meta["binary"])


if __name__ == "__main__":
    build()
