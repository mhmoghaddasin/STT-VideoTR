from __future__ import annotations

from typing import Optional

AUTO_LANGUAGE_VALUES = {"", "auto", "detect", "detected"}

LANGUAGE_NAME_MAP = {
    "en": "English",
    "fa": "Persian",
    "fa-ir": "Persian",
    "persian": "Persian",
    "farsi": "Persian",
    "ar": "Arabic",
    "tr": "Turkish",
}

PERSIAN_LANGUAGE_VALUES = {"fa", "fa-ir", "persian", "farsi"}


def normalize_language(language: Optional[str]) -> Optional[str]:
    if language is None:
        return None
    normalized = language.strip().lower()
    if normalized in AUTO_LANGUAGE_VALUES:
        return None
    return normalized


def language_name(language: Optional[str]) -> Optional[str]:
    normalized = normalize_language(language)
    if not normalized:
        return None
    return LANGUAGE_NAME_MAP.get(normalized, language)


def is_persian(language: Optional[str]) -> bool:
    normalized = normalize_language(language)
    return normalized in PERSIAN_LANGUAGE_VALUES
