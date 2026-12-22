"""Batched punctuation & truecasing restoration (Horizon-Labs) with SQLite resume caching."""

import hashlib
import os
import re
import sqlite3
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from turboctc.preprocessing.text import _ANNOTATION_RE, normalize_indonesian_numbers

DEFAULT_PNC_MODEL = "Horizon-Labs/multilingual-punctuation-truecase-small"

_MARKS_RE = re.compile(r"[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_HAS_PNC_PUNCT_RE = re.compile(r"[.,?!:;]")
_SINGLE_INITIAL_RE = re.compile(r"^[A-Za-z]\.$")

_ID_ABBREVIATIONS = frozenset(
    {
        "dll",
        "dsb",
        "dkk",
        "dst",
        "tsb",
        "yg",
        "dgn",
        "dr",
        "drs",
        "dra",
        "ir",
        "prof",
        "hj",
        "kh",
        "no",
        "hal",
        "jl",
        "jln",
        "kec",
        "kab",
        "prov",
        "kel",
        "rt",
        "rw",
        "pt",
        "cv",
        "tbk",
        "rp",
        "sd",
        "smp",
        "sma",
        "smk",
        "s1",
        "s2",
        "s3",
        "vs",
        "tgl",
        "bln",
        "thn",
        "wib",
        "wita",
        "wit",
        "alm",
    }
)

# High-precision Indonesian clause-dangling words that rarely terminate a complete sentence.
_DANGLING_END_WORDS = frozenset(
    {
        "dan",
        "atau",
        "tapi",
        "tetapi",
        "namun",
        "sedangkan",
        "melainkan",
        "karena",
        "sebab",
        "bahwa",
        "kalau",
        "jika",
        "apabila",
        "ketika",
        "saat",
        "sebelum",
        "sesudah",
        "setelah",
        "hingga",
        "supaya",
        "agar",
        "sehingga",
        "meskipun",
        "walaupun",
        "walau",
        "biarpun",
        "kecuali",
        "selain",
        "sambil",
        "serta",
        "yaitu",
        "yakni",
        "seperti",
        "di",
        "ke",
        "dari",
        "pada",
        "dalam",
        "untuk",
        "bagi",
        "guna",
        "demi",
        "dengan",
        "tanpa",
        "oleh",
        "tentang",
        "mengenai",
        "terhadap",
        "antara",
        "menuju",
        "sejak",
        "selama",
        "melalui",
        "menurut",
        "sebagai",
        "yang",
        "para",
        "sang",
        "setiap",
        "suatu",
        "sebuah",
        "seorang",
        "sangat",
        "terlalu",
        "agak",
        "kurang",
        "masih",
        "sedang",
        "akan",
        "telah",
        "jangan",
        "harus",
        "wajib",
        "sebesar",
        "sebanyak",
    }
)


def _is_trailing_abbreviation(last_token: str) -> bool:
    """Return True if `last_token` looks like an abbreviation or initial ending in `.`."""
    if not last_token.endswith(".") or len(last_token) < 2:
        return False
    if last_token.endswith(".."):
        return True
    if _SINGLE_INITIAL_RE.match(last_token):
        return True
    core = last_token[:-1]
    if "." in core:
        return True
    return core.lower() in _ID_ABBREVIATIONS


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

    Returns `(adjusted_text, reason)` where `reason` is one of:
    - `"unchanged"`: no trailing `.` removed (either absent, ellipsis, abbreviation, or kept)
    - `"incomplete"`: stripped because the utterance ended on a dangling function word
    - `"prob"`: stripped deterministically according to `strip_trailing_period_prob`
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
    if not words:
        return text, "unchanged"

    last_tok = words[-1]
    if _is_trailing_abbreviation(last_tok):
        return text, "unchanged"

    last_core = last_tok[:-1].lower()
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
    has_upper = any(ch.isupper() for ch in stripped)
    if has_lower and has_upper:
        return True
    if has_lower and bool(_HAS_PNC_PUNCT_RE.search(stripped)):
        return True
    return False


def _strip_sentence_marks(text: str) -> str:
    return _MARKS_RE.sub(
        lambda m: m.group()
        if m.group() in ".,:"
        and 0 < m.start() < len(text) - 1
        and text[m.start() - 1].isdigit()
        and text[m.start() + 1].isdigit()
        else "",
        text,
    )


def _lower_keep_len(text: str) -> str:
    return "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in text)


def _apply_case(word: str, case: str) -> str:
    if case == "UPPER":
        up = word.upper()
        return up if len(up) == len(word) else word
    if case == "Cap":
        for idx, ch in enumerate(word):
            if ch.lower() != ch.upper():
                up = ch.upper()
                return (word[:idx] + up + word[idx + 1 :]) if len(up) == 1 else word
    return word


def _resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


class PncCacheStore:
    """Single-file SQLite resume cache mapping `utt_id` -> restored P&C transcript."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path, timeout=60.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA temp_store=MEMORY;")
        self._conn.execute("PRAGMA cache_size=-64000;")
        self._conn.execute("PRAGMA busy_timeout=60000;")
        self._conn.execute("""
                CREATE TABLE IF NOT EXISTS pnc_cache (
                    utt_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL
                )
                """)
        self._conn.commit()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM pnc_cache").fetchone()
        return int(row[0]) if row is not None else 0

    def get_many(self, utt_ids: Sequence[str]) -> Dict[str, str]:
        if not utt_ids:
            return {}
        found: Dict[str, str] = {}
        chunk_size = 900
        for start in range(0, len(utt_ids), chunk_size):
            batch = list(utt_ids[start : start + chunk_size])
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT utt_id, text FROM pnc_cache WHERE utt_id IN ({placeholders})",
                batch,
            ).fetchall()
            for uid, txt in rows:
                found[str(uid)] = str(txt)
        return found

    def put_batch(self, rows: Sequence[Tuple[str, str]]) -> None:
        if not rows:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO pnc_cache (utt_id, text) VALUES (?, ?)",
            [(str(uid), str(txt)) for uid, txt in rows],
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def build_token_budget_batches(
    lengths: Sequence[int],
    max_tokens_per_batch: int = 32768,
    max_batch_size: int = 512,
) -> List[List[int]]:
    """Group sequence indices sorted descending by length within a token budget per batch."""
    sorted_idx = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: List[List[int]] = []
    current_batch: List[int] = []
    batch_max_len = 0

    for idx in sorted_idx:
        seq_len = max(1, int(lengths[idx]))
        if not current_batch:
            current_batch = [idx]
            batch_max_len = seq_len
        elif (
            (len(current_batch) + 1) * batch_max_len <= max_tokens_per_batch
            and len(current_batch) < max_batch_size
        ):
            current_batch.append(idx)
        else:
            batches.append(current_batch)
            current_batch = [idx]
            batch_max_len = seq_len

    if current_batch:
        batches.append(current_batch)
    return batches


class _WindowDataset(Dataset):
    """Lightweight indexable dataset of tokenized window IDs for DataLoader prefetching."""

    def __init__(self, window_ids: Sequence[Sequence[int]]) -> None:
        self.window_ids = window_ids

    def __len__(self) -> int:
        return len(self.window_ids)

    def __getitem__(self, idx: int) -> Tuple[int, Sequence[int]]:
        return idx, self.window_ids[idx]


class _WindowBatchCollator:
    """Pad a batch of token ID windows with CLS/SEP and optional Tensor Core alignment."""

    def __init__(
        self,
        cls_id: int,
        sep_id: int,
        pad_id: int,
        pad_to_multiple_of: int = 8,
    ) -> None:
        self.cls_id = int(cls_id)
        self.sep_id = int(sep_id)
        self.pad_id = int(pad_id)
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))

    def __call__(
        self, batch: Sequence[Tuple[int, Sequence[int]]]
    ) -> Tuple[List[int], List[int], torch.Tensor, torch.Tensor]:
        indices = [idx for idx, _ in batch]
        lengths = [len(ids) for _, ids in batch]
        max_len = max(lengths) + 2
        mult = self.pad_to_multiple_of
        padded_len = ((max_len + mult - 1) // mult) * mult

        bsz = len(batch)
        input_ids = torch.full((bsz, padded_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, padded_len), dtype=torch.long)

        for row_idx, ((_, ids), seq_len) in enumerate(zip(batch, lengths)):
            input_ids[row_idx, 0] = self.cls_id
            if seq_len > 0:
                input_ids[row_idx, 1 : 1 + seq_len] = torch.as_tensor(ids, dtype=torch.long)
            input_ids[row_idx, 1 + seq_len] = self.sep_id
            attention_mask[row_idx, : 2 + seq_len] = 1

        return indices, lengths, input_ids, attention_mask


class BatchedPunctuationTruecaser:
    """Batched wrapper for Horizon-Labs token-classification P&C models (e.g. `multilingual-punctuation-truecase-small`)."""

    def __init__(
        self,
        model_name: str = DEFAULT_PNC_MODEL,
        device: Optional[str] = None,
        dtype: str = "auto",
        batch_size: int = 512,
        max_tokens_per_batch: Optional[int] = None,
        chunk_tokens: int = 400,
        overlap_tokens: int = 50,
        numbers_to_words: bool = True,
        compile_model: bool = False,
        num_workers: Optional[int] = None,
        prefetch_factor: int = 2,
        tokenizer: Optional[Any] = None,
        model: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = max(1, int(batch_size))
        eff_max_tokens = (
            max(65536, self.batch_size * 64)
            if max_tokens_per_batch is None
            else int(max_tokens_per_batch)
        )
        self.max_tokens_per_batch = max(512, eff_max_tokens)
        self.chunk_tokens = max(16, int(chunk_tokens))
        self.overlap_tokens = max(
            0, min(int(overlap_tokens), self.chunk_tokens // 2)
        )
        self.numbers_to_words = numbers_to_words

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.torch_dtype = _resolve_dtype(dtype, self.device)
        if num_workers is None:
            self.num_workers = min(2, os.cpu_count() or 1) if self.device.type == "cuda" else 0
        else:
            self.num_workers = max(0, int(num_workers))
        self.prefetch_factor = max(1, int(prefetch_factor))

        if tokenizer is None or model is None:
            from transformers import AutoModelForTokenClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            model_kwargs: Dict[str, Any] = {}
            if self.device.type == "cuda":
                model_kwargs["torch_dtype"] = self.torch_dtype
            self.model = AutoModelForTokenClassification.from_pretrained(
                model_name, **model_kwargs
            )
            self.model = self.model.to(self.device).eval()
        else:
            self.tokenizer = tokenizer
            self.model = model.to(self.device).eval()

        if (
            compile_model
            and self.device.type == "cuda"
            and hasattr(torch, "compile")
        ):
            try:
                self.model = torch.compile(self.model, dynamic=True)
            except Exception:
                pass

        raw_id2label = (
            getattr(getattr(self.model, "config", None), "id2label", None) or {}
        )
        self.id2label: Dict[int, str] = {
            int(k): str(v) for k, v in raw_id2label.items()
        }

        self.cls_id = self._resolve_special_id(
            "cls_token_id", "bos_token_id", default=1
        )
        self.sep_id = self._resolve_special_id(
            "sep_token_id", "eos_token_id", default=2
        )
        self.pad_id = self._resolve_special_id(
            "pad_token_id", "eos_token_id", default=0
        )

    def _resolve_special_id(self, primary: str, fallback: str, default: int) -> int:
        val = getattr(self.tokenizer, primary, None)
        if val is None:
            val = getattr(self.tokenizer, fallback, None)
        if val is None:
            cfg = getattr(self.model, "config", None)
            if cfg is not None:
                val = getattr(cfg, primary, None)
                if val is None:
                    val = getattr(cfg, fallback, None)
        return int(val) if val is not None else default

    def prepare_input_text(self, raw_text: str) -> str:
        """Strip annotations/old marks, optionally expand numbers, and lowercase for Truecaser."""
        txt = unicodedata.normalize("NFKC", str(raw_text))
        txt = _ANNOTATION_RE.sub(" ", txt)
        if self.numbers_to_words:
            txt = normalize_indonesian_numbers(txt)
        txt = _strip_sentence_marks(txt)
        txt = _MULTI_SPACE_RE.sub(" ", txt).strip()
        return _lower_keep_len(txt)
    
    def _apply_labels(self, clean_text: str, labs: Dict[int, str]) -> str:
        res: List[str] = []
        prev = 0
        text_len = len(clean_text)
        for end_pos in sorted(labs):
            if end_pos <= 0 or end_pos > text_len:
                continue
            if not (end_pos == text_len or clean_text[end_pos] == " "):
                continue
            raw_label = labs[end_pos]
            mark, case = raw_label.split("|", 1) if "|" in raw_label else (raw_label, "lower")
            word_start = max(prev, clean_text.rfind(" ", 0, end_pos) + 1)
            word = clean_text[word_start:end_pos]
            punct = "" if mark == "0" else (" -" if mark == "-" else mark)
            res.append(clean_text[prev:word_start] + _apply_case(word, case) + punct)
            prev = end_pos
        return "".join(res) + clean_text[prev:]

    def restore_batch(self, texts: Sequence[str]) -> List[str]:
        cleaned = [self.prepare_input_text(t) for t in texts]
        non_empty_indices = [i for i, t in enumerate(cleaned) if t]
        results = list(cleaned)
        if not non_empty_indices:
            return results

        enc = self.tokenizer(
            [cleaned[i] for i in non_empty_indices],
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        all_ids: List[List[int]] = enc["input_ids"]
        all_offs: List[List[Tuple[int, int]]] = enc["offset_mapping"]

        window_meta: List[Tuple[int, int, int]] = []
        window_ids: List[List[int]] = []
        for pos, ids in enumerate(all_ids):
            if not ids:
                continue
            if len(ids) <= self.chunk_tokens:
                window_meta.append((pos, 0, len(ids)))
                window_ids.append(ids)
                continue
            start = 0
            while start < len(ids):
                end = min(len(ids), start + self.chunk_tokens)
                keep_to = end if end == len(ids) else end - self.overlap_tokens
                window_meta.append((pos, start, keep_to))
                window_ids.append(ids[start:end])
                if end == len(ids):
                    break
                start = keep_to

        if not window_ids:
            return results

        # Kelompokkan window descending berdasarkan token-budget per batch (fail-fast OOM + prefetch DataLoader)
        batches = build_token_budget_batches(
            [len(w) + 2 for w in window_ids],
            max_tokens_per_batch=self.max_tokens_per_batch,
            max_batch_size=self.batch_size,
        )

        is_cuda = self.device.type == "cuda"
        eff_workers = self.num_workers if (is_cuda and len(batches) > 1) else 0
        collator = _WindowBatchCollator(
            cls_id=self.cls_id,
            sep_id=self.sep_id,
            pad_id=self.pad_id,
            pad_to_multiple_of=8 if is_cuda else 1,
        )
        loader = DataLoader(
            _WindowDataset(window_ids),
            batch_sampler=batches,
            num_workers=eff_workers,
            pin_memory=is_cuda,
            collate_fn=collator,
            prefetch_factor=self.prefetch_factor if eff_workers > 0 else None,
        )

        per_item_labels: List[Dict[int, str]] = [{} for _ in non_empty_indices]
        use_autocast = is_cuda and self.torch_dtype in (
            torch.float16,
            torch.bfloat16,
        )
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.torch_dtype,
            enabled=use_autocast,
        ):
            for batch_indices, lengths, input_ids, attention_mask in loader:
                input_ids = input_ids.to(self.device, non_blocking=True)
                attention_mask = attention_mask.to(self.device, non_blocking=True)
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits if hasattr(out, "logits") else out[0]
                pred_ids = logits.argmax(dim=-1).cpu().tolist()

                for win_idx, seq_len, pred_seq in zip(batch_indices, lengths, pred_ids):
                    pos, start_tok, keep_to = window_meta[win_idx]
                    offs = all_offs[pos]
                    item_labs = per_item_labels[pos]
                    win_preds = pred_seq[1 : 1 + seq_len]
                    for tok_idx in range(start_tok, keep_to):
                        s_off, e_off = offs[tok_idx]
                        if e_off > s_off:
                            pid = win_preds[tok_idx - start_tok]
                            item_labs[e_off] = self.id2label.get(pid, "0|lower")

        for pos, orig_idx in enumerate(non_empty_indices):
            results[orig_idx] = self._apply_labels(
                cleaned[orig_idx], per_item_labels[pos]
            )
        return results

    def restore_with_cache(
        self,
        items: Sequence[Tuple[str, str]],
        cache_store: Optional[PncCacheStore] = None,
    ) -> List[str]:
        """Restore `(utt_id, text)` items using an optional SQLite cache to resume across interruptions."""
        if not items:
            return []
        if cache_store is None:
            return self.restore_batch([txt for _, txt in items])

        utt_ids = [uid for uid, _ in items]
        cached = cache_store.get_many(utt_ids)
        missing_indices = [
            idx for idx, uid in enumerate(utt_ids) if uid not in cached
        ]
        outputs = [cached.get(uid, "") for uid in utt_ids]

        if missing_indices:
            missing_texts = [items[idx][1] for idx in missing_indices]
            restored_missing = self.restore_batch(missing_texts)
            to_cache: List[Tuple[str, str]] = []
            for idx, restored_txt in zip(missing_indices, restored_missing):
                outputs[idx] = restored_txt
                to_cache.append((utt_ids[idx], restored_txt))
            cache_store.put_batch(to_cache)
        return outputs