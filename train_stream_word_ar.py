"""Gloss loader."""
from __future__ import annotations

import csv

from pkg_paths import CSV_PATH


def load_gloss():
    gloss = {}
    with CSV_PATH.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="|"):
            toks = [t for t in (r.get("orth") or "").split() if t]
            if toks:
                gloss[r["name"]] = toks
    return gloss
