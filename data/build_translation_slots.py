"""用 CSV 的 translation 列，把德语实词放进和 gloss 相同的 8 个词槽。

格子不重新发明，仍是 time、place、weather、direction、number、degree、verb、frame。
只更换“哪个德语词进哪一格”。

步骤：
1. 译文转成小写，并把 äöüß 折成 gloss 里用的 ae/oe/ue/ss。
2. 虚词（der、und、in 这类）不进格子。
3. 实词先直接查 gloss 词表；查不到再做有限的归一：
   去掉名词词尾，或把动词变位还原成词表里的原形。
4. 一个词里如果同时对上两种格子，不自动选，放进 unmatched，留给人工看。
5. 归一之后仍然对不上的实词也放进 unmatched。

运行：
  python data/build_translation_slots.py
生成：
  data/translation_slot_lexicon.json
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent
CSV_PATH = DATA / "PHOENIX-2014-T.train.csv"
LEXICON_PATH = DATA / "lexicon_type_cache.json"
OUT_PATH = DATA / "translation_slot_lexicon.json"

# 与 step1_build_slot_knn.py 的 SLOT_MAP 相同：细类收成 8 个格子。
SLOT_MAP = {
    "weekday": "time",
    "time": "time",
    "month": "time",
    "place": "place",
    "geo": "place",
    "weather": "weather",
    "precip": "weather",
    "sky": "weather",
    "wind": "weather",
    "temp": "weather",
    "direction": "direction",
    "number": "number",
    "unit": "number",
    "degree": "degree",
    "verb": "verb",
    "motion": "verb",
    "state": "verb",
    "frame": "frame",
    "pronoun": "frame",
}

# 天气预报译文里反复出现、但不表示时间/地点/天气等内容的词。
FUNCTION_WORDS = """
der die das den dem des ein eine einer einem einen eines
und oder aber denn sowie wie dass daß
in im am an auf aus bei mit von vom zum zur nach ueber unter vor
hinter zwischen durch fuer um ab bis gegen ohne seit ins ans aufs beim
es sie er wir ihr man ihn ihm ihnen uns euch sich ich du
ist sind war waren wird werden sein haben hat hatte kann muss muß soll
auch noch nicht nur sehr schon dann so hier dort da zu
einmal etwas nichts jemand niemand ja nein bitte nun etwa immer
wieder mal denn doch halt eben gerade nunmehr
""".split()

# 名词常见词尾。不把单独的 t 当名词词尾，避免把 nacht 切坏。
NOUN_SUFFIXES = ("ungen", "ern", "en", "em", "er", "es", "e", "n", "s")
# 形容词、比较级。sonnig -> sonne，laengere -> lang，oertlich -> ort。
ADJ_SUFFIXES = ("lich", "isch", "ig", "ere", "er")
# 动词变位剩下的尾巴。bleibt = bleib + t，faellt = fall + t。
VERB_TAILS = ("eten", "test", "ten", "est", "tet", "et", "te", "st", "t", "en", "e")
# 词表里没有动词原形、只有名词，或元音变了，无法靠词尾还原。
IRREGULAR = {
    "regnet": "regen",
    "regnen": "regen",
    "gibt": "geben",
    "gibst": "geben",
}


def fold(word: str) -> str:
    """小写，并把德语变音折成 gloss 词表的写法。"""
    word = word.lower().strip(".,;:!?\"“”„()[]»«")
    return word.translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))


def deumlaut(stem: str) -> str:
    """动词变位里的 ä/ö/ü 还原成 a/o/u，例如 faellt -> fall。"""
    return stem.replace("ae", "a").replace("oe", "o").replace("ue", "u")


def load_folded_lexicon() -> dict[str, tuple[str, str]]:
    raw = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    folded: dict[str, tuple[str, str]] = {}
    for gloss, fine in raw.items():
        folded.setdefault(fold(gloss), (gloss, fine))
    return folded


def slot_of(fine: str) -> str | None:
    return SLOT_MAP.get(fine)


def lookup_exact(word: str, lexicon: dict[str, tuple[str, str]]):
    hit = lexicon.get(word)
    if hit is None:
        return None
    gloss, fine = hit
    return gloss, fine, "direct"


def lookup_noun_suffix(word: str, lexicon: dict[str, tuple[str, str]]):
    """wolken -> wolke，tagen -> tag，osten -> ost。"""
    for suf in NOUN_SUFFIXES:
        if not word.endswith(suf):
            continue
        stem = word[: -len(suf)]
        if len(stem) < 3:
            continue
        for candidate in (stem, stem + "e"):
            hit = lexicon.get(candidate)
            if hit is not None:
                gloss, fine = hit
                return gloss, fine, "noun_suffix"
    return None


def lookup_irregular(word: str, lexicon: dict[str, tuple[str, str]]):
    gloss_key = IRREGULAR.get(word)
    if gloss_key is None:
        return None
    hit = lexicon.get(gloss_key)
    if hit is None:
        return None
    gloss, fine = hit
    return gloss, fine, "irregular"


def lookup_adjective(word: str, lexicon: dict[str, tuple[str, str]]):
    for suf in ADJ_SUFFIXES:
        if not word.endswith(suf) or len(word) - len(suf) < 3:
            continue
        stem = word[: -len(suf)]
        for candidate in (stem, stem + "e", deumlaut(stem), deumlaut(stem) + "e"):
            hit = lexicon.get(candidate)
            if hit is not None:
                gloss, fine = hit
                return gloss, fine, "adjective"
    return None


def lookup_shorter(word: str, lexicon: dict[str, tuple[str, str]]):
    """meist -> meistens。译文比词表少了词尾。"""
    for extra in ("ens", "en", "s"):
        hit = lexicon.get(word + extra)
        if hit is not None:
            gloss, fine = hit
            return gloss, fine, "shorter_form"
    return None


def lookup_verb(word: str, lexicon: dict[str, tuple[str, str]]):
    """bleibt -> bleiben，faellt -> fallen。"""
    for tail in VERB_TAILS:
        if not word.endswith(tail) or len(word) - len(tail) < 3:
            continue
        stem = word[: -len(tail)]
        for candidate in (stem + "en", stem + "n", deumlaut(stem) + "en", deumlaut(stem)):
            hit = lexicon.get(candidate)
            if hit is not None:
                gloss, fine = hit
                return gloss, fine, "verb_form"
    for gloss_key in sorted(lexicon, key=len, reverse=True):
        if len(gloss_key) < 4 or not word.startswith(gloss_key):
            continue
        tail = word[len(gloss_key) :]
        if tail in {"t", "et", "te", "st", "en", "e"}:
            gloss, fine = lexicon[gloss_key]
            return gloss, fine, "verb_form"
    return None


def lookup_compound(word: str, lexicon: dict[str, tuple[str, str]]):
    """整词都能拆成词表里的词，且这些词属于同一个格子，才收进去。"""
    keys = sorted(
        (key for key, (_, fine) in lexicon.items() if slot_of(fine) and len(key) >= 4),
        key=len,
        reverse=True,
    )
    pieces = []
    i = 0
    while i < len(word):
        hit = next((key for key in keys if word.startswith(key, i)), None)
        if hit is not None:
            pieces.append(hit)
            i += len(hit)
            continue
        glue = next(
            (
                g
                for g in ("en", "er", "es", "e", "n", "s")
                if word.startswith(g, i)
                and any(word.startswith(key, i + len(g)) for key in keys)
            ),
            None,
        )
        if glue is None:
            break
        i += len(glue)
    # boeen 这类复数：主体已经拆完，末尾只剩一个名词词尾。
    if pieces and word[i:] in {"n", "e", "s", "en", "er", "es"}:
        i = len(word)
    if i != len(word) or not pieces:
        return None
    slots = []
    glosses = []
    for piece in pieces:
        gloss, fine = lexicon[piece]
        slot = slot_of(fine)
        if slot is None:
            return None
        slots.append(slot)
        glosses.append(gloss)
    if len(set(slots)) != 1:
        return slots, glosses
    _, fine = lexicon[pieces[0]]
    return "+".join(glosses), fine, "compound"


def assign_word(word: str, lexicon: dict[str, tuple[str, str]]):
    """返回 (slot 或 None, gloss, fine, how)。slot 为空表示不进 8 格。"""
    for finder in (
        lookup_exact,
        lookup_irregular,
        lookup_noun_suffix,
        lookup_adjective,
        lookup_shorter,
        lookup_verb,
    ):
        hit = finder(word, lexicon)
        if hit is None:
            continue
        gloss, fine, how = hit
        return slot_of(fine), gloss, fine, how
    compound = lookup_compound(word, lexicon)
    if compound is None:
        return None, "", "", ""
    if len(compound) == 2:
        # 拆开后落到了不同格子，不自动选择。
        return None, "", "", ""
    gloss, fine, how = compound
    return slot_of(fine), gloss, fine, how


def compound_hint(word: str, lexicon: dict[str, tuple[str, str]]) -> str:
    """混合格子的复合词，记下拆出来的 gloss，方便人工决定。"""
    found = lookup_compound(word, lexicon)
    if not (isinstance(found, tuple) and len(found) == 2):
        return ""
    slots, glosses = found
    return "+".join(f"{gloss}:{slot}" for gloss, slot in zip(glosses, slots))


def main():
    lexicon = load_folded_lexicon()
    function_words = {fold(w) for w in FUNCTION_WORDS}
    counts: Counter[str] = Counter()
    with CSV_PATH.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="|"):
            for token in (row.get("translation") or "").split():
                folded = fold(token)
                if folded:
                    counts[folded] += 1

    word_to_slot = {}
    outside = []
    unmatched = []
    function_hits = []
    for word, count in counts.most_common():
        if word in function_words or len(word) <= 1:
            if word in function_words:
                function_hits.append({"word": word, "count": count})
            continue
        if word.isdigit():
            word_to_slot[word] = {
                "slot": "number",
                "count": count,
                "gloss": "",
                "fine": "number",
                "how": "digit",
            }
            continue
        slot, gloss, fine, how = assign_word(word, lexicon)
        if slot:
            word_to_slot[word] = {
                "slot": slot,
                "count": count,
                "gloss": gloss,
                "fine": fine,
                "how": how,
            }
        elif fine:
            outside.append(
                {"word": word, "count": count, "gloss": gloss, "fine": fine, "how": how}
            )
        else:
            item = {"word": word, "count": count}
            hint = compound_hint(word, lexicon)
            if hint:
                item["pieces"] = hint
            unmatched.append(item)

    by_slot = {name: [] for name in sorted(set(SLOT_MAP.values()))}
    for word, info in word_to_slot.items():
        by_slot[info["slot"]].append(word)
    for name in by_slot:
        by_slot[name].sort(key=lambda w: (-word_to_slot[w]["count"], w))

    token_total = sum(counts.values())
    slot_tokens = sum(info["count"] for info in word_to_slot.values())
    payload = {
        "source_csv": CSV_PATH.name,
        "source_column": "translation",
        "lexicon": LEXICON_PATH.name,
        "slots": sorted(by_slot),
        "note": (
            "8 个格子与 gloss 词槽相同。虚词不进格子。"
            "word_to_slot 是能对上的译文实词。"
            "outside_slots 是对上了 gloss、但细类不属于这 8 格（如 discourse）。"
            "unmatched 是归一后仍对不上的实词，需要人工决定。"
            "只有运行时加上 --text-source translation，建词槽和训练才会读这个文件，并且不读 orth。"
        ),
        "stats": {
            "translation_types": len(counts),
            "translation_tokens": token_total,
            "function_types": len(function_hits),
            "function_tokens": sum(item["count"] for item in function_hits),
            "slot_types": len(word_to_slot),
            "slot_tokens": slot_tokens,
            "outside_types": len(outside),
            "unmatched_types": len(unmatched),
            "unmatched_tokens": sum(item["count"] for item in unmatched),
            "types_per_slot": {name: len(words) for name, words in by_slot.items()},
        },
        "function_words": function_hits,
        "word_to_slot": word_to_slot,
        "by_slot": by_slot,
        "outside_slots": outside,
        "unmatched": unmatched,
    }
    OUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["stats"], ensure_ascii=False, indent=2))
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
