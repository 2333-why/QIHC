"""Build a new kernel by specializing only the loop schedules in the pinned source.

We keep the reference functions in the same translation unit, preserving
the exact initialization, SIMD generators, deadline, reconstruction and
conditional readout. Never edit a file used by the earlier experiment.
"""

from pathlib import Path
import hashlib
from experiments.cut_profile_v1 import build as prior
from qihc.experiment_runtime.storage import load, digest, worker_lock

HERE = Path(__file__).resolve().parent
HEADER = HERE / "orientation.h"
ORIG = prior.prior.orig


def fingerprint():
    h = hashlib.sha256(prior.fingerprint().encode())
    for f in (HEADER, Path(__file__)):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


DIR = ORIG.BASE / "native" / ("orientation-" + fingerprint())
LIB = DIR / ("orientation." + ORIG.EXT)
SRC = DIR / "orientation.cpp"


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected source " + old[:45])
    return text.replace(old, new)


def kernel():
    site = prior.prior.SOURCE.read_text(encoding="utf8")
    heat = (ORIG.HERE / "native.cpp").read_text(encoding="utf8")
    body = prior.SOURCE.read_text(encoding="utf8")
    site = site[
        site.index("template<class Observer=NoObserver>") : site.index(
            "API int matched_cut("
        )
    ]
    heat = heat[
        heat.rindex(
            "template<class Observer=NoObserver,class Record=Log>",
            0,
            heat.index("static void block_search("),
        ) : heat.index("API int warm_cut(")
    ]

    def clocked(source, name):
        source = change(
            source, "static void " + name + "(", "static void timed_" + name + "("
        )
        source = change(
            source,
            "for(int it=0;l.more();++it){",
            "for(int it=0;it<1 && l.more();++it){",
        )
        source = change(
            source,
            "for(int z=0;z<sweeps;++z){",
            "const double epoch=l.now();\n        for(int z=0;l.more();++z){",
        )
        source = change(
            source,
            "start*pow(.125/start,double(z)/(sweeps-1))",
            "direction::temperature(start,epoch,l)",
        )
        return source

    site = clocked(site, "sites")
    heat = clocked(heat, "block_search")
    heat = change(
        heat,
        "int maxg=g.radius;",
        """direction::Grouped pairs;
    if(method==45)pairs.build(g);
    int maxg=(method==45?2:1)*g.radius;""",
    )
    heat = change(
        heat,
        "r.perm(order);",
        """if(method==45 && (z&1)) {
                direction::sweep<false>(pairs,g,l,sampled,r,rand8,x,chosen,score,lut);
                continue;
            }
            r.perm(order);""",
    )
    body = change(
        body,
        '#include "../scale_matched_v1/matched.cpp"',
        f'#include "{prior.prior.SOURCE.as_posix()}"',
    )
    body = change(
        body,
        "// Test-only interface.",
        f'#include "{HEADER.as_posix()}"\n{site}\n{heat}\n// Test-only interface.',
    )
    body = change(
        body,
        "(method==5 || method==12)",
        "(method==5 || method==12 || method==25 || method==32 || method==45)",
    )
    body = change(
        body,
        "require(gv>=0);",
        "require(gv!=-2147483647); if(gv<0){fill(warm.begin(),warm.end(),-1);gv=0;}",
    )
    body = change(
        body,
        "if(method==5)block_search(g,l,sample,r,5);",
        """if(method==25 || method==45)timed_block_search(g,l,sample,r,method);
                else if(method==32){timed_sites(g,p,r,12);p.finish();}
                else if(method==5)block_search(g,l,sample,r,5);""",
    )
    return body


def check():
    rec = load(DIR / "built.json")
    if rec["source"] != fingerprint() or rec["binary"] != digest(LIB):
        raise ValueError("build changed")
    return rec["binary"]


if __name__ == "__main__":
    with worker_lock(DIR.parent / "compile.lock"):
        DIR.mkdir(parents=True, exist_ok=True)
        if not (DIR / "built.json").is_file():
            SRC.write_text(kernel(), encoding="utf8", newline="\n")
            ORIG.compile_library(SRC, DIR, LIB, fingerprint())
        print(LIB, check())
