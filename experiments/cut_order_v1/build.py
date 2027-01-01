"""Add one compile-time ordering switch to the previously checked timing code."""

import hashlib
from pathlib import Path
from experiments.cut_neutral_v1 import build as prev
from experiments.cut_neutral_v1.build import ORIG, change, digest, worker_lock, load

ADD = {
    prefix + law: (91 + 3 * i + j, i == 0, j)
    for i, prefix in enumerate(("fixed_", "prefix_"))
    for j, law in enumerate(("heat", "neutral", "metro"))
}
MODES = {**prev.MODES, **ADD}
IDENTITY = Path(__file__).with_name("identity.h")


def fingerprint():
    h = hashlib.sha256(prev.fingerprint().encode())
    for f in (Path(__file__), IDENTITY):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


DIR = ORIG.BASE / "native" / ("order-" + fingerprint())
LIB = DIR / ("order." + ORIG.EXT)
SRC = DIR / "order.cpp"


def kernel():
    x = prev.kernel()
    # Prefix uses exactly the same coloring and visits as fixed. The law and
    # per-bit RNG are shared. Only the opportunity to record a solution differs.
    h = prev.header()
    s = change(h, "int law=(heat?0:2)>", "int law=(heat?0:2),bool fixed_order=false>")
    s = change(
        s,
        "const vector<Trace>* reference=nullptr)",
        "const vector<Trace>* reference=nullptr,vector<Rows>* path=nullptr)",
    )
    s = change(s, "PackedGraph h(g,heat);", "PackedGraph h(g,heat||fixed_order);")
    s = change(
        s, "if(heat)r.perm(h.order);", "if(heat && !fixed_order)r.perm(h.order);"
    )
    s = change(
        s,
        "if(verify && reference){",
        "if(verify && path)path->push_back(x);\n        if(verify && reference){",
    )
    end = "} // namespace compact"
    s = change(s, end, IDENTITY.read_text(encoding="utf8") + end)
    x = change(x, h, s)
    options = " || ".join(f"method=={v[0]}" for v in ADD.values())
    x = change(
        x, "method==85 || method==86)", f"method==85 || method==86 || {options})"
    )
    branch = "".join(
        f"if(method=={code})compact::search<{str(block).lower()},false,{law},true>(g,p,r);\n                else "
        for code, block, law in ADD.values()
    )
    return change(
        x, "if(method==81)compact::search", branch + "if(method==81)compact::search"
    )


def check():
    data = load(DIR / "built.json")
    if data["source"] != fingerprint() or data["binary"] != digest(LIB):
        raise ValueError("kernel bytes")
    return data["binary"]


if __name__ == "__main__":
    with worker_lock(DIR.parent / "compile.lock"):
        DIR.mkdir(exist_ok=True, parents=True)
        if not (DIR / "built.json").is_file():
            SRC.write_text(kernel(), encoding="utf8", newline="\n")
            ORIG.compile_library(SRC, DIR, LIB, fingerprint())
        print("ORDER", fingerprint(), check())
