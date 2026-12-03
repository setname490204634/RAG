"""Lightweight language helpers (no external dependency).

Only the languages that occur in the knowledge base need to be told apart, so a small
heuristic is enough: file-name markers such as `name.cs.md`, Czech diacritics and
frequent Czech function words.
"""

from __future__ import annotations

import re

LANGUAGE_NAMES = {
    "cs": "Czech",
    "en": "English",
    "de": "German",
    "sk": "Slovak",
}

_FILENAME_LANG = re.compile(r"[._-](cs|cz|en|de|sk)(?=\.[^.]+$)", re.IGNORECASE)
_CZECH_CHARS = set("ěščřžýáíéůúťďňĚŠČŘŽÝÁÍÉŮÚŤĎŇ")
_CZECH_WORDS = {
    "a", "je", "jsou", "jak", "co", "se", "na", "pro", "ktery", "která", "který", "ktere", "které",
    "nebo", "muze", "může", "kde", "proc", "proč", "jaky", "jaký", "jaké", "jake", "mi", "mam", "mám",
    "neni", "není", "byt", "být", "tak", "ale", "pokud", "kdy", "kolik", "aby", "podle", "pri", "při",
    "najdi", "vysvetli", "vysvětli", "popis", "popiš",
}
_ENGLISH_WORDS = {
    "the", "is", "are", "what", "how", "which", "of", "and", "to", "in", "for", "does", "do", "can",
    "where", "why", "when", "who", "with", "about", "explain", "describe", "find",
}


def language_from_filename(filename: str | None) -> str | None:
    """`report.cs.md` -> "cs", `report_en.pdf` -> "en", otherwise None."""
    if not filename:
        return None
    match = _FILENAME_LANG.search(filename)
    if not match:
        return None
    code = match.group(1).lower()
    return "cs" if code == "cz" else code


def detect_language(text: str | None) -> str | None:
    """Best-effort Czech/English detection. Returns None when the text gives no signal."""
    if not text or not text.strip():
        return None
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return None
    czech_chars = sum(1 for char in letters if char in _CZECH_CHARS)
    words = re.findall(r"\w+", text.casefold())
    czech_words = sum(1 for word in words if word in _CZECH_WORDS)
    english_words = sum(1 for word in words if word in _ENGLISH_WORDS)

    czech_score = czech_chars / max(len(letters), 1) * 40 + czech_words
    if czech_score > english_words and (czech_chars or czech_words):
        return "cs"
    if english_words > czech_words:
        return "en"
    return None


def language_name(code: str | None) -> str | None:
    if not code:
        return None
    return LANGUAGE_NAMES.get(code.lower(), code)
