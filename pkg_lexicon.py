"""Word → slot type lookup (cached JSON + prefix rules)."""
from __future__ import annotations

import json
from pathlib import Path

from pkg_paths import PKG_ROOT

_CACHE = PKG_ROOT / "data" / "lexicon_type_cache.json"
_MAP: dict[str, str] | None = None


def _load() -> dict[str, str]:
    global _MAP
    if _MAP is None:
        _MAP = json.loads(_CACHE.read_text(encoding="utf-8"))
    return _MAP


def lexicon_type(w: str) -> str | None:
    if w.startswith("neg-") or w.startswith("negalp-") or w.startswith("poss-"):
        return "frame"
    m = _load()
    return m.get(w)
