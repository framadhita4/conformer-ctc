"""Indonesian text normalization, CTC length checks, SentencePiece BPE wrapper, and CER/WER metrics."""

import math
import os
import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

# Matches bracketed/angled GigaSpeech/ASR annotations such as [MUSIC], [LAUGH], <UNK>, <SIL>
_ANNOTATION_RE = re.compile(r"(\[[^\]]*\]|<[^>]*>|\([^)]*\))")
# Keep ASCII letters, digits, apostrophes/hyphens inside words, and spaces
_NON_WORD_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_indonesian_text(text: str, keep_digits: bool = True) -> str:
    """Standardize Indonesian transcript for CTC training and SentencePiece BPE.

    - Unicode NFKC normalization & lowercasing
    - Strips ASR/event annotations such as [MUSIC], [NOISE], <UNK>
    - Strips punctuation and collapses whitespace
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = _ANNOTATION_RE.sub(" ", text)
    text = text.replace("-", " ").replace("'", "")
    if keep_digits:
        text = _NON_WORD_RE.sub(" ", text)
    else:
        text = re.sub(r"[^a-z\s]", " ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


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
    """Return True iff CTC target + mandatory repeat blanks fit safely inside downsampled frames.

    Rejects empty transcripts and any sample where:
        token_count + adjacent_repeats >= floor(duration_sec * frame_rate_hz)
    or exceeds `max_length_ratio * floor(duration_sec * frame_rate_hz)` when
    `max_length_ratio < 1.0` (e.g., 0.75 in training dataloaders to drop tight outliers).
    """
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


def _edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int]:
    """Compute (substitutions, deletions, insertions) via Wagner-Fischer DP."""
    n = len(ref)
    m = len(hyp)
    # dp[j] stores (cost, sub, delete, ins)
    prev: List[Tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr: List[Tuple[int, int, int, int]] = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                sub_c = prev[j - 1]
                del_c = prev[j]
                ins_c = curr[j - 1]
                cand_sub = (sub_c[0] + 1, sub_c[1] + 1, sub_c[2], sub_c[3])
                cand_del = (del_c[0] + 1, del_c[1], del_c[2] + 1, del_c[3])
                cand_ins = (ins_c[0] + 1, ins_c[1], ins_c[2], ins_c[3] + 1)
                curr[j] = min(cand_sub, cand_del, cand_ins, key=lambda x: x[0])
        prev = curr
    _, sub, deletion, insertion = prev[m]
    return sub, deletion, insertion


def compute_cer_wer_breakdown(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> Dict[str, float]:
    """Compute CER and WER with Substitutions / Deletions / Insertions breakdown."""
    total_chars = 0
    char_errs = 0
    total_words = 0
    word_sub = 0
    word_del = 0
    word_ins = 0

    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(ref.strip())
        hyp_chars = list(hyp.strip())
        c_sub, c_del, c_ins = _edit_ops(ref_chars, hyp_chars)
        total_chars += len(ref_chars)
        char_errs += c_sub + c_del + c_ins

        ref_words = ref.strip().split()
        hyp_words = hyp.strip().split()
        w_sub, w_del, w_ins = _edit_ops(ref_words, hyp_words)
        total_words += len(ref_words)
        word_sub += w_sub
        word_del += w_del
        word_ins += w_ins

    denom_c = max(1, total_chars)
    denom_w = max(1, total_words)
    return {
        "cer": char_errs / denom_c,
        "wer": (word_sub + word_del + word_ins) / denom_w,
        "wer_sub": word_sub / denom_w,
        "wer_del": word_del / denom_w,
        "wer_ins": word_ins / denom_w,
        "ref_words": float(total_words),
        "ref_chars": float(total_chars),
    }


def ctc_greedy_collapse(pred_ids: Sequence[int], blank_id: int = 0) -> List[int]:
    """Collapse consecutive duplicates and strip CTC blank tokens."""
    collapsed: List[int] = []
    prev: Optional[int] = None
    for tok in pred_ids:
        t = int(tok)
        if t != prev and t != blank_id:
            collapsed.append(t)
        prev = t
    return collapsed
