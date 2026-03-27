from __future__ import annotations

import string
import sys
from collections import Counter

import piper_train.preprocess as pp


CUSTOM_LANGUAGE = "en-custom"


def build_english_codepoint_map() -> dict[str, list[int]]:
    symbols = ["_", "^", "$", " ", "!", "'", ",", "-", ".", ":", ";", "?"]
    symbols.extend(list(string.ascii_lowercase))
    return {symbol: [index] for index, symbol in enumerate(symbols)}


ENGLISH_CODEPOINT_MAP = build_english_codepoint_map()

_ORIGINAL_GET_CODEPOINTS_MAP = pp.get_codepoints_map
_ORIGINAL_PHONEME_IDS_CODEPOINTS = pp.phoneme_ids_codepoints


def patched_get_codepoints_map():
    mapping = dict(_ORIGINAL_GET_CODEPOINTS_MAP())
    mapping[CUSTOM_LANGUAGE] = ENGLISH_CODEPOINT_MAP
    return mapping


def patched_phoneme_ids_codepoints(language: str, phonemes: list[str], missing_phonemes: Counter | None = None):
    if language != CUSTOM_LANGUAGE:
        return _ORIGINAL_PHONEME_IDS_CODEPOINTS(language, phonemes, missing_phonemes=missing_phonemes)

    missing_phonemes = missing_phonemes or Counter()
    phoneme_ids: list[int] = ENGLISH_CODEPOINT_MAP["^"][:]
    for phoneme in phonemes:
        phoneme = phoneme.lower()
        ids = ENGLISH_CODEPOINT_MAP.get(phoneme)
        if ids is None:
            missing_phonemes[phoneme] += 1
            continue
        phoneme_ids.extend(ids)
    phoneme_ids.extend(ENGLISH_CODEPOINT_MAP["$"])
    return phoneme_ids


pp.get_codepoints_map = patched_get_codepoints_map
pp.phoneme_ids_codepoints = patched_phoneme_ids_codepoints


if __name__ == "__main__":
    if "--phoneme-type" not in sys.argv:
        sys.argv.extend(["--phoneme-type", "text"])
    pp.main()
