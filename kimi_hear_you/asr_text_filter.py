from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import FilterConfig


@dataclass
class DropDecision:
    drop: bool
    reason: str | None = None


def normalize_asr_text(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    # Normalize common whitespace quirks
    t = re.sub(r"[ \t\u00A0]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def filter_asr_text(
    text: str,
    *,
    cfg: FilterConfig,
    blacklist: Iterable[re.Pattern[str]],
) -> tuple[str, DropDecision]:
    t = normalize_asr_text(text)
    dec = should_drop_asr_text(t, cfg=cfg, blacklist=blacklist)
    return ("" if dec.drop else t), dec


def load_blacklist_regexes(path: str | Path) -> list[re.Pattern[str]]:
    p = Path(path)
    if not p.exists():
        return []
    patterns: list[re.Pattern[str]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            patterns.append(re.compile(line))
        except re.error:
            # Ignore invalid regex lines (user-editable file)
            continue
    return patterns


def meaningful_char_count(text: str) -> int:
    # letters + numbers across Unicode (CJK/Hangul count as letters)
    cnt = 0
    for ch in text:
        cat0 = unicodedata.category(ch)[:1]
        if cat0 in ("L", "N"):
            cnt += 1
    return cnt


def _is_single_hangul_syllable(ch: str) -> bool:
    if len(ch) != 1:
        return False
    o = ord(ch)
    # Hangul Jamo + Compatibility Jamo + Syllables
    return (0x1100 <= o <= 0x11FF) or (0x3130 <= o <= 0x318F) or (0xAC00 <= o <= 0xD7A3)


def _strip_edge_punct_symbols(text: str) -> str:
    if not text:
        return ""
    i = 0
    j = len(text)
    while i < j and unicodedata.category(text[i])[:1] in ("P", "S"):
        i += 1
    while j > i and unicodedata.category(text[j - 1])[:1] in ("P", "S"):
        j -= 1
    return text[i:j].strip()


def _script_tag_letter(ch: str) -> str:
    o = ord(ch)
    # Han (CJK Unified Ideographs)
    if (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF):
        return "han"
    # Hangul
    if (0x1100 <= o <= 0x11FF) or (0x3130 <= o <= 0x318F) or (0xAC00 <= o <= 0xD7A3):
        return "hangul"
    # Hiragana / Katakana
    if (0x3040 <= o <= 0x309F) or (0x30A0 <= o <= 0x30FF):
        return "kana"
    name = unicodedata.name(ch, "")
    if "LATIN" in name:
        return "latin"
    return "other"


def _max_run(text: str, *, script: str) -> int:
    best = 0
    cur = 0
    for ch in text:
        if unicodedata.category(ch)[:1] != "L":
            cur = 0
            continue
        if _script_tag_letter(ch) == script:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def should_drop_asr_text(
    text: str,
    *,
    cfg: FilterConfig,
    blacklist: Iterable[re.Pattern[str]],
) -> DropDecision:
    if not cfg.enabled:
        return DropDecision(drop=False)

    t = (text or "").strip()
    if not t:
        return DropDecision(drop=True, reason="empty")

    if cfg.drop_punct_only and meaningful_char_count(t) == 0:
        return DropDecision(drop=True, reason="no_meaningful_chars")

    letters = [ch for ch in t if unicodedata.category(ch)[:1] in ("L", "N")]
    if cfg.drop_hangul_only_max_chars > 0 and letters:
        if all(_is_single_hangul_syllable(ch) for ch in letters) and len(letters) <= int(
            cfg.drop_hangul_only_max_chars
        ):
            return DropDecision(drop=True, reason="short_hangul_only")

    if cfg.drop_single_hangul:
        if len(letters) == 1 and _is_single_hangul_syllable(letters[0]):
            return DropDecision(drop=True, reason="single_hangul")

    if cfg.drop_hangul_mixed_gibberish:
        # Heuristic: short outputs with Hangul mixed with other scripts (often VAD false positives)
        scripts = set()
        has_letter = False
        for ch in t:
            if unicodedata.category(ch)[:1] != "L":
                continue
            has_letter = True
            scripts.add(_script_tag_letter(ch))
        if has_letter and "hangul" in scripts:
            if len(scripts - {"other"}) >= 3 and meaningful_char_count(t) <= int(
                cfg.hangul_mixed_max_meaningful_chars
            ):
                han_run = _max_run(t, script="han")
                latin_run = _max_run(t, script="latin")
                if han_run < int(cfg.hangul_mixed_min_han_run) and latin_run < int(
                    cfg.hangul_mixed_min_latin_run
                ):
                    return DropDecision(drop=True, reason="hangul_mixed_gibberish")

    t_match = _strip_edge_punct_symbols(t)
    for pat in blacklist:
        if pat.search(t_match) or (t_match != t and pat.search(t)):
            return DropDecision(drop=True, reason="blacklist")

    return DropDecision(drop=False)
