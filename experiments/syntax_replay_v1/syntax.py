"""Repair only an unambiguous all-tuples variable array, without inspecting the task."""

import re

INT = r"-?(?:0|[1-9][0-9]*)"
ROW = r'\{\s*"(x[0-9]+)"\s*:\s*(' + INT + r")\s*,\s*(" + INT + r")\s*\}"
HEADER = re.compile(r'"variables"\s*:\s*\[')
ARRAY = re.compile(r"\s*" + ROW + r"(?:\s*,\s*" + ROW + r")*\s*\]")


def fix(text, names):
    prefix = list(HEADER.finditer(text))
    if len(prefix) != 1:
        return None
    i = prefix[0].end()
    found = ARRAY.match(text, i)
    if not found:
        return None
    rows = re.findall(ROW, found[0])
    if [r[0] for r in rows] != names:
        return None
    new = ",".join('["' + k + '",' + lo + "," + hi + "]" for k, lo, hi in rows)
    return text[:i] + new + text[found.end() - 1 :]
