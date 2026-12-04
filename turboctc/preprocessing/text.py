"""Indonesian text normalization, number-to-words, CTC length checks, and SentencePiece BPE tokenizer."""

import math
import os
import re
import unicodedata
from typing import List, Optional, Sequence

_ANNOTATION_RE = re.compile(r"(\[[^\]]*\]|<[^>]*>|\([^)]*\))")
_NON_WORD_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PNC_NON_ALLOWED_RE = re.compile(r"[^A-Za-z0-9\s.,?!:;\-]")
_PNC_REPEAT_PUNCT_RE = re.compile(r"([.,?!:;])\1+")
_PNC_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!:;])")
_PNC_SPACE_AFTER_PUNCT_RE = re.compile(r"([.,?!:;])([A-Za-z])|(?<!\d)([?!;])(\d)|(?<!\d)([.,:])(\d)")
_PNC_LEADING_PUNCT_RE = re.compile(r"^[\s.,?!:;\-]+")

_ONES = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
)
_SCALE_UNITS = (
    (10**12, "triliun"),
    (10**9, "miliar"),
    (10**6, "juta"),
    (10**3, "ribu"),
)

_ORDINAL_RE = re.compile(r"\b(ke)-(\d+)\b", flags=re.IGNORECASE)
_CURRENCY_RP_RE = re.compile(r"\bRp\.?\s*(\d+(?:[.,]\d+)*)(?:,-)?", flags=re.IGNORECASE)
_PERCENT_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:[.,]\d+)*)\s*%")
_GENERAL_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:[.,]\d+)*)(?![A-Za-z0-9])")


def _int_to_words(n: int) -> str:
    if n < 0:
        return f"minus {_int_to_words(-n)}"
    if n < 10:
        return _ONES[n]
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n < 20:
        return f"{_ONES[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        return f"{_ONES[tens]} puluh" + (f" {_ONES[rem]}" if rem else "")
    if n < 200:
        rem = n - 100
        return "seratus" + (f" {_int_to_words(rem)}" if rem else "")
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return f"{_ONES[hundreds]} ratus" + (f" {_int_to_words(rem)}" if rem else "")
    if n < 2000:
        rem = n - 1000
        return "seribu" + (f" {_int_to_words(rem)}" if rem else "")
    for scale_val, scale_name in _SCALE_UNITS:
        if n >= scale_val:
            major, rem = divmod(n, scale_val)
            head = f"{_int_to_words(major)} {scale_name}"
            return head if rem == 0 else f"{head} {_int_to_words(rem)}"
    return " ".join(_ONES[int(ch)] for ch in str(n))


def _digits_to_words(digits: str) -> str:
    return " ".join(_ONES[int(ch)] for ch in digits if ch.isdigit())


def indonesian_number_to_words(token: str) -> str:
    """Convert an Arabic numeric token (integer, thousand-grouped, or decimal) into Indonesian words."""
    tok = token.strip()
    if not tok:
        return tok

    if re.fullmatch(r"\d+", tok):
        if len(tok) > 1 and tok.startswith("0"):
            return _digits_to_words(tok)
        if len(tok) > 15:
            return _digits_to_words(tok)
        return _int_to_words(int(tok))

    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", tok):
        cleaned = tok.replace(".", "")
        if len(cleaned) > 15:
            return _digits_to_words(cleaned)
        return _int_to_words(int(cleaned))

    if re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", tok):
        cleaned = tok.replace(",", "")
        if len(cleaned) > 15:
            return _digits_to_words(cleaned)
        return _int_to_words(int(cleaned))

    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", tok):
        int_part, frac_part = tok.split(",", 1)
        return f"{indonesian_number_to_words(int_part)} koma {_digits_to_words(frac_part)}"

    if re.fullmatch(r"\d+[.,]\d+", tok):
        sep = "," if "," in tok else "."
        int_part, frac_part = tok.split(sep, 1)
        return f"{indonesian_number_to_words(int_part)} koma {_digits_to_words(frac_part)}"

    parts = [indonesian_number_to_words(p) for p in re.split(r"[.,]+", tok) if p]
    return " ".join(parts)


def normalize_indonesian_numbers(text: str) -> str:
    """Expand Arabic numerals, Rp currencies, percentages, and `ke-N` ordinals into Indonesian words."""
    if not any(ch.isdigit() for ch in text):
        return text

    def _replace_ordinal(match: re.Match) -> str:
        prefix = match.group(1)
        num_str = match.group(2)
        words = indonesian_number_to_words(num_str)
        combined = f"ke{words}"
        if prefix[0].isupper():
            return combined[0].upper() + combined[1:]
        return combined

    def _replace_rp(match: re.Match) -> str:
        return f"{indonesian_number_to_words(match.group(1))} rupiah"

    def _replace_percent(match: re.Match) -> str:
        return f"{indonesian_number_to_words(match.group(1))} persen"

    def _replace_general(match: re.Match) -> str:
        return indonesian_number_to_words(match.group(1))

    out = _ORDINAL_RE.sub(_replace_ordinal, text)
    out = _CURRENCY_RP_RE.sub(_replace_rp, out)
    out = _PERCENT_RE.sub(_replace_percent, out)
    out = _GENERAL_NUM_RE.sub(_replace_general, out)
    return _MULTI_SPACE_RE.sub(" ", out).strip()


def _fold_latin_diacritics(text: str) -> str:
    """Fold accented Latin characters (e.g., `é` -> `e`) while preserving ASCII letters/symbols."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_indonesian_text(
    text: str,
    keep_digits: bool = True,
    numbers_to_words: bool = False,
) -> str:
    """Standardize Indonesian transcript for lowercase unpunctuated CTC training and BPE."""
    text = unicodedata.normalize("NFKC", text)
    text = _ANNOTATION_RE.sub(" ", text)
    if numbers_to_words:
        text = normalize_indonesian_numbers(text)
    text = _fold_latin_diacritics(text).lower()
    text = text.replace("-", " ").replace("'", "")
    if keep_digits:
        text = _NON_WORD_RE.sub(" ", text)
    else:
        text = re.sub(r"[^a-z\s]", " ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def normalize_indonesian_pnc_text(
    text: str,
    numbers_to_words: bool = True,
    capitalize_after_number_expansion: bool = True,
) -> str:
    """Normalize Indonesian transcript while preserving capitalization and standard punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = _ANNOTATION_RE.sub(" ", text)
    text = (
        text.replace("—", " - ")
        .replace("–", "-")
        .replace("“", " ")
        .replace("”", " ")
        .replace('"', " ")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("…", ".")
    )
    had_leading_digit = bool(re.match(r"^\s*\d", text))
    if numbers_to_words:
        text = normalize_indonesian_numbers(text)
    text = _fold_latin_diacritics(text)
    text = text.replace("'", "")
    text = _PNC_NON_ALLOWED_RE.sub(" ", text)
    text = _PNC_REPEAT_PUNCT_RE.sub(r"\1", text)
    text = _PNC_SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _PNC_SPACE_AFTER_PUNCT_RE.sub(
        lambda m: f"{m.group(1) or m.group(3) or m.group(5)} {m.group(2) or m.group(4) or m.group(6)}",
        text,
    )
    text = re.sub(r"\s*-\s*", lambda m: " - " if " " in m.group(0) else "-", text)
    text = _PNC_LEADING_PUNCT_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    if capitalize_after_number_expansion and numbers_to_words and text:
        if had_leading_digit and text[0].islower():
            text = text[0].upper() + text[1:]
        text = re.sub(
            r"([.?!]\s+)([a-z])",
            lambda m: m.group(1) + m.group(2).upper(),
            text,
        )
    return text


def normalize_text_for_mode(
    text: str,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> str:
    """Dispatch text normalization according to `text_mode` (`'lowercase'` or `'pnc'`)."""
    expand_nums = (text_mode == "pnc") if numbers_to_words is None else bool(numbers_to_words)
    if text_mode == "pnc":
        return normalize_indonesian_pnc_text(text, numbers_to_words=expand_nums)
    if text_mode == "lowercase":
        return normalize_indonesian_text(text, numbers_to_words=expand_nums)
    raise ValueError(f"Unsupported text_mode={text_mode!r}; expected 'lowercase' or 'pnc'.")


def count_adjacent_repeats(token_ids: Sequence[int]) -> int:
    """Count adjacent identical token pairs (CTC requires a blank between repeated symbols)."""
    if len(token_ids) < 2:
        return 0
    return sum(1 for i in range(1, len(token_ids)) if token_ids[i] == token_ids[i - 1])


def is_ctc_length_valid(
    duration_sec: float,
    token_ids: Sequence[int],
    frame_rate_hz: float = 12.5,
    max_length_ratio: float = 1.0,
) -> bool:
    """Return True iff CTC target + mandatory repeat blanks fit safely inside downsampled frames."""
    if not token_ids:
        return False
    max_frames = math.floor(duration_sec * frame_rate_hz)
    if max_frames <= 0:
        return False
    required = len(token_ids) + count_adjacent_repeats(token_ids)
    return required < max_frames and required <= max_length_ratio * max_frames


class IndonesianBPETokenizer:
    """SentencePiece BPE tokenizer reserving ID 0 exclusively for CTC `<blank>`."""

    def __init__(self, model_path: str, blank_id: int = 0) -> None:
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise ImportError(
                "sentencepiece is required for IndonesianBPETokenizer. "
                "Install it with `pip install sentencepiece`."
            ) from exc

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Tokenizer model not found: {model_path}")

        self.model_path = model_path
        self.blank_id = blank_id
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = int(self.sp.get_piece_size())

    @staticmethod
    def train(
        input_txt_path: str,
        model_prefix: str,
        vocab_size: int = 2048,
        character_coverage: float = 1.0,
        input_sentence_size: int = 2_000_000,
        num_threads: Optional[int] = None,
    ) -> str:
        """Train a SentencePiece BPE model with ID 0 reserved for `<blank>`."""
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise ImportError(
                "sentencepiece is required to train the BPE tokenizer. "
                "Install it with `pip install sentencepiece`."
            ) from exc

        out_dir = os.path.dirname(model_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        threads = max(1, int(num_threads)) if num_threads is not None else max(1, os.cpu_count() or 1)
        spm.SentencePieceTrainer.train(
            input=input_txt_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=character_coverage,
            pad_id=0,
            pad_piece="<blank>",
            unk_id=1,
            bos_id=-1,
            eos_id=-1,
            input_sentence_size=input_sentence_size,
            shuffle_input_sentence=True,
            byte_fallback=False,
            num_threads=threads,
        )
        return f"{model_prefix}.model"

    def encode(self, text: str) -> List[int]:
        ids = self.sp.encode(text, out_type=int)
        return [int(i) for i in ids if i != self.blank_id]

    def decode(self, token_ids: Sequence[int]) -> str:
        clean_ids = [int(i) for i in token_ids if int(i) != self.blank_id and 0 <= int(i) < self.vocab_size]
        return self.sp.decode(clean_ids).strip()
