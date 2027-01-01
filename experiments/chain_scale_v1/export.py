"""Package the two-scale data and every full assignment without implementation files."""

from pathlib import Path
import shutil
import tempfile
import json
import zipfile
import os

from .report import REPORT, INDEX, MASKS, TARGET, ROOT, PIN, digest, need, load
from .study import GRAPH

KEY = """# Matched single-core measurements

The input is the graph, not language. For each graph ID and replication
factor k, every template edge (i,j) defines its own perfect matching.
All vertex IDs are then permuted once for that graph. Each algorithm is
given only the resulting sorted edge array, a seed and a deadline.

graphs.json contains the 576 templates. Density 0 uses n edges and 1 uses
floor(5n/3). The label and wording are properties of the input panel only.
timings.csv lists the six methods in the exact measurement order within
a graph, scale and seed. stream is the actual positive integer passed to the
native kernels. The table lists wall-clock milliseconds from entry including the
initialization, profile construction and expansion. The decision must have
been fully written by last_ms. elapsed_ms can also include work after the
last returned improvement. A failure to finish writing an improvement
before the deadline retains the last complete result. late counts these
missed writes. An all-zero vector is available initially.

heat means block heat-bath updates with conditional completion and cyclic
means cyclic single-site Metropolis. Suffix 0 keeps the graph intact, 2
or 3 specifies the maximum degree at elimination. n0 through n3 count
eliminations by current degree. For any remaining assignment, its best full
extension cuts (offset + scale times its core signed cut value)/2 edges.
decoded_warm gives the incumbent just before the core search; value gives
the cut returned at the deadline. An empty core certifies optimality when
the exact decoded assignment reaches the deadline.

The byte at offset_bytes in answers.bin starts a sequence of n/8 bytes.
Bit zero is the least significant bit of the first byte. Its XOR with a
neighbor measures a crossing. Use the reimplementation in the audit
script to recreate random matching and vertex permutation inputs.
summary.json contains paired estimates (percentage points). Resample
templates within the 24 preassigned design cells, keeping all three seeds
and both sizes together.
"""


def write():
    report = load(REPORT)
    need(
        report["plan"] == PIN
        and report["timings"] == digest(INDEX)
        and report["answers"] == digest(MASKS),
        "mixed release",
    )
    summary = {k: report[k] for k in ("count", "totals", "tests")}
    (TARGET / "summary.json").write_text(
        json.dumps(summary) + "\n", encoding="utf-8", newline="\n"
    )
    (TARGET / "README.md").write_text(KEY, encoding="utf-8", newline="\n")
    files = [GRAPH, INDEX, MASKS, TARGET / "README.md", TARGET / "summary.json"]
    header = "".join(f"{digest(p)}  {p.name}\n" for p in files)
    out = ROOT / "pbit_chain_scale.zip"
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False, suffix=".part") as tmp:
        partial = Path(tmp.name)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                d = zipfile.ZipInfo(p.name, date_time=(2027, 1, 2, 0, 0, 0))
                d.compress_type = zipfile.ZIP_DEFLATED
                with p.open("rb") as f, z.open(d, "w") as t:
                    shutil.copyfileobj(f, t, 2**20)
            z.writestr(
                zipfile.ZipInfo("SHA256SUMS", date_time=(2027, 1, 2, 0, 0, 0)), header
            )
    if out.is_file():
        need(digest(partial) == digest(out), "changed archive")
        partial.unlink()
    else:
        os.replace(partial, out)
    print(digest(out), out.stat().st_size)


if __name__ == "__main__":
    write()
