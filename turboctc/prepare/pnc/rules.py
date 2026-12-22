"""Punctuation & truecasing text heuristics, bias adjustment, and casing helpers."""

import hashlib
import re
from typing import Tuple

_MARKS_RE = re.compile(r"[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧]")
MULTI_SPACE_RE = re.compile(r"\s+")
_HAS_PNC_PUNCT_RE = re.compile(r"[.,?!:;]")
_SINGLE_INITIAL_RE = re.compile(r"^[A-Za-z]\.$")

_ID_ABBREVIATIONS = frozenset({
    "dll", "dsb", "dkk", "dst", "tsb", "yg", "dgn", "dr", "drs", "dra",
    "ir", "prof", "hj", "kh", "no", "hal", "jl", "jln", "kec", "kab",
    "prov", "kel", "rt", "rw", "pt", "cv", "tbk", "rp", "sd", "smp",
    "sma", "smk", "s1", "s2", "s3", "vs", "tgl", "bln", "thn", "wib",
    "wita", "wit", "alm",
})

# High-precision Indonesian clause-dangling words that rarely terminate a complete sentence.
_DANGLING_END_WORDS = frozenset({
    "dan", "atau", "tapi", "tetapi", "namun", "sedangkan", "melainkan", "karena",
    "sebab", "bahwa", "kalau", "jika", "apabila", "ketika", "saat", "sebelum",
    "sesudah", "setelah", "hingga", "supaya", "agar", "sehingga", "meskipun",
    "walaupun", "walau", "biarpun", "kecuali", "selain", "sambil", "serta",
    "yaitu", "yakni", "seperti", "di", "ke", "dari", "pada", "dalam", "untuk",
    "bagi", "guna", "demi", "dengan", "tanpa", "oleh", "tentang", "mengenai",
    "terhadap", "antara", "menuju", "sejak", "selama", "melalui", "menurut",
    "sebagai", "yang", "para", "sang", "setiap", "suatu", "sebuah", "seorang",
    "sangat", "terlalu", "agak", "kurang", "masih", "sedang", "akan", "telah",
    "jangan", "harus", "wajib", "sebesar", "sebanyak",
})


def _is_trailing_abbreviation(last_token: str) -> bool:
    """Return True if `last_token` looks like an abbreviation or initial ending in `.`."""
    if not last_token.endswith(".") or len(last_token) < 2:
        return False
    if last_token.endswith("..") or _SINGLE_INITIAL_RE.match(last_token):
        return True
    core = last_token[:-1]
    return ("." in core) or (core.lower() in _ID_ABBREVIATIONS)


def _deterministic_unit_float(key: str, seed: int) -> float:
    digest = hashlib.blake2b(f"{seed}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def adjust_trailing_period_bias(
    text: str,
    utt_id: str = "",
    strip_trailing_period_prob: float = 0.0,
    strip_incomplete_trailing_period: bool = False,
    seed: int = 42,
) -> Tuple[str, str]:
    """Mitigate P&C model trailing-`.` bias on a single transcript.

    Returns `(adjusted_text, reason)` where `reason` is `"unchanged"`, `"incomplete"`, or `"prob"`.
    """
    if not (0.0 <= float(strip_trailing_period_prob) <= 1.0):
        raise ValueError(
            f"strip_trailing_period_prob must be in [0.0, 1.0], got {strip_trailing_period_prob!r}."
        )
    if not strip_incomplete_trailing_period and strip_trailing_period_prob <= 0.0:
        return text, "unchanged"

    stripped = text.rstrip()
    if not stripped.endswith(".") or stripped.endswith(".."):
        return text, "unchanged"

    words = stripped.split()
    if not words or _is_trailing_abbreviation(words[-1]):
        return text, "unchanged"

    last_core = words[-1][:-1].lower()
    if strip_incomplete_trailing_period and len(words) >= 2 and last_core in _DANGLING_END_WORDS:
        return stripped[:-1].rstrip(), "incomplete"

    if strip_trailing_period_prob > 0.0:
        key = f"{utt_id}:{stripped}" if utt_id else stripped
        if strip_trailing_period_prob >= 1.0 or _deterministic_unit_float(key, seed) < strip_trailing_period_prob:
            return stripped[:-1].rstrip(), "prob"

    return text, "unchanged"


def has_pnc_formatting(text: str) -> bool:
    """Return True if transcript appears to carry natural mixed-case or punctuation formatting."""
    stripped = text.strip()
    if not stripped:
        return False
    has_lower = any(ch.islower() for ch in stripped)
    return has_lower and (any(ch.isupper() for ch in stripped) or bool(_HAS_PNC_PUNCT_RE.search(stripped)))


def strip_sentence_marks(text: str) -> str:
    return _MARKS_RE.sub(
        lambda m: m.group()
        if m.group() in ".,:"
        and 0 < m.start() < len(text) - 1
        and text[m.start() - 1].isdigit()
        and text[m.start() + 1].isdigit()
        else "",
        text,
    )


def lower_keep_len(text: str) -> str:
    return "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in text)


def apply_case(word: str, case: str) -> str:
    if case == "UPPER":
        up = word.upper()
        return up if len(up) == len(word) else word
    if case == "Cap":
        for idx, ch in enumerate(word):
            if ch.lower() != ch.upper():
                up = ch.upper()
                return (word[:idx] + up + word[idx + 1 :]) if len(up) == 1 else word
    return word
