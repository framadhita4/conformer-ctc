"""Batched punctuation & truecasing restoration (Horizon-Labs) with SQLite resume caching."""

import os
import re
import sqlite3
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from turboctc.preprocessing.text import _ANNOTATION_RE, normalize_indonesian_numbers

DEFAULT_PNC_MODEL = "Horizon-Labs/multilingual-punctuation-truecase-small"

_MARKS_RE = re.compile(r"[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_HAS_PNC_PUNCT_RE = re.compile(r"[.,?!:;]")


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

        if tokenizer is None or model is None:
            from transformers import AutoModelForTokenClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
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

    def _forward_windows(
        self, window_token_lists: Sequence[Sequence[int]]
    ) -> List[List[int]]:
        if not window_token_lists:
            return []
        bsz = len(window_token_lists)
        lengths = [len(ids) for ids in window_token_lists]
        max_len = max(lengths) + 2

        pin = self.device.type == "cuda"
        rows = [
            [self.cls_id, *ids, self.sep_id, *([self.pad_id] * (max_len - l - 2))]
            for ids, l in zip(window_token_lists, lengths)
        ]
        mask_rows = [
            [1] * (l + 2) + [0] * (max_len - l - 2)
            for l in lengths
        ]
        input_ids = torch.tensor(rows, dtype=torch.long)
        attention_mask = torch.tensor(mask_rows, dtype=torch.long)
        if pin:
            input_ids = input_ids.pin_memory()
            attention_mask = attention_mask.pin_memory()

        input_ids = input_ids.to(self.device, non_blocking=True)
        attention_mask = attention_mask.to(self.device, non_blocking=True)

        use_autocast = self.device.type == "cuda" and self.torch_dtype in (
            torch.float16,
            torch.bfloat16,
        )
        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.torch_dtype,
                enabled=use_autocast,
            ):
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = out.logits if hasattr(out, "logits") else out[0]
            pred_ids = logits.argmax(dim=-1).tolist()

        return [pred_ids[i][1 : 1 + l] for i, l in enumerate(lengths)]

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

        # Urutkan window berdasarkan panjang token agar padding minimal
        sorted_order = sorted(
            range(len(window_ids)), key=lambda idx: len(window_ids[idx])
        )
        sorted_window_ids = [window_ids[i] for i in sorted_order]
        sorted_window_meta = [window_meta[i] for i in sorted_order]

        per_item_labels: List[Dict[int, str]] = [{} for _ in non_empty_indices]
        idx = 0
        total_windows = len(sorted_window_ids)

        while idx < total_windows:
            curr_max_len = len(sorted_window_ids[idx]) + 2
            dynamic_bsz = max(
                1, min(self.batch_size, self.max_tokens_per_batch // curr_max_len)
            )
            b_ids = sorted_window_ids[idx : idx + dynamic_bsz]
            b_meta = sorted_window_meta[idx : idx + dynamic_bsz]

            preds = self._forward_windows(b_ids)
            for (pos, start_tok, keep_to), pred_seq in zip(b_meta, preds):
                offs = all_offs[pos]
                item_labs = per_item_labels[pos]
                for tok_idx in range(start_tok, keep_to):
                    s_off, e_off = offs[tok_idx]
                    if e_off > s_off:
                        pid = pred_seq[tok_idx - start_tok]
                        item_labs[e_off] = self.id2label.get(pid, "0|lower")

            idx += dynamic_bsz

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