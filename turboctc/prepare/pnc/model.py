"""Batched Horizon-Labs punctuation & truecasing model wrapper."""

import os
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from turboctc.prepare.pnc.batching import WindowBatchCollator, WindowDataset, build_token_budget_batches
from turboctc.prepare.pnc.cache import PncCacheStore
from turboctc.prepare.pnc.rules import MULTI_SPACE_RE, apply_case, lower_keep_len, strip_sentence_marks
from turboctc.preprocessing.text import _ANNOTATION_RE, normalize_indonesian_numbers

DEFAULT_PNC_MODEL = "Horizon-Labs/multilingual-punctuation-truecase-small"


def _resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    mapping = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if dtype_arg in mapping:
        return mapping[dtype_arg]
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.float32


class BatchedPunctuationTruecaser:
    """Batched wrapper for Horizon-Labs token-classification P&C models."""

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
        eff_max_tokens = max(65536, self.batch_size * 64) if max_tokens_per_batch is None else int(max_tokens_per_batch)
        self.max_tokens_per_batch = max(512, eff_max_tokens)
        self.chunk_tokens = max(16, int(chunk_tokens))
        self.overlap_tokens = max(0, min(int(overlap_tokens), self.chunk_tokens // 2))
        self.numbers_to_words = numbers_to_words

        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.torch_dtype = _resolve_dtype(dtype, self.device)
        self.num_workers = (
            max(0, int(num_workers))
            if num_workers is not None
            else (min(2, os.cpu_count() or 1) if self.device.type == "cuda" else 0)
        )
        self.prefetch_factor = max(1, int(prefetch_factor))

        if tokenizer is None or model is None:
            from transformers import AutoModelForTokenClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            model_kwargs = {"torch_dtype": self.torch_dtype} if self.device.type == "cuda" else {}
            self.model = AutoModelForTokenClassification.from_pretrained(model_name, **model_kwargs).to(self.device).eval()
        else:
            self.tokenizer = tokenizer
            self.model = model.to(self.device).eval()

        if compile_model and self.device.type == "cuda" and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model, dynamic=True)
            except Exception:
                pass

        raw_id2label = getattr(getattr(self.model, "config", None), "id2label", None) or {}
        self.id2label: Dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}
        self.cls_id = self._resolve_special_id("cls_token_id", "bos_token_id", default=1)
        self.sep_id = self._resolve_special_id("sep_token_id", "eos_token_id", default=2)
        self.pad_id = self._resolve_special_id("pad_token_id", "eos_token_id", default=0)

    def _resolve_special_id(self, primary: str, fallback: str, default: int) -> int:
        cfg = getattr(self.model, "config", None)
        for obj in (self.tokenizer, cfg):
            if obj is None:
                continue
            for attr in (primary, fallback):
                val = getattr(obj, attr, None)
                if val is not None:
                    return int(val)
        return default

    def prepare_input_text(self, raw_text: str) -> str:
        """Strip annotations/old marks, optionally expand numbers, and lowercase for Truecaser."""
        txt = _ANNOTATION_RE.sub(" ", unicodedata.normalize("NFKC", str(raw_text)))
        if self.numbers_to_words:
            txt = normalize_indonesian_numbers(txt)
        return lower_keep_len(MULTI_SPACE_RE.sub(" ", strip_sentence_marks(txt)).strip())

    def _apply_labels(self, clean_text: str, labs: Dict[int, str]) -> str:
        res: List[str] = []
        prev = 0
        text_len = len(clean_text)
        for end_pos in sorted(labs):
            if end_pos <= 0 or end_pos > text_len or (end_pos != text_len and clean_text[end_pos] != " "):
                continue
            raw_label = labs[end_pos]
            mark, case = raw_label.split("|", 1) if "|" in raw_label else (raw_label, "lower")
            word_start = max(prev, clean_text.rfind(" ", 0, end_pos) + 1)
            punct = "" if mark == "0" else (" -" if mark == "-" else mark)
            res.append(clean_text[prev:word_start] + apply_case(clean_text[word_start:end_pos], case) + punct)
            prev = end_pos
        return "".join(res) + clean_text[prev:]

    def _build_windows(self, all_ids: Sequence[List[int]]) -> Tuple[List[Tuple[int, int, int]], List[List[int]]]:
        meta: List[Tuple[int, int, int]] = []
        win_ids: List[List[int]] = []
        for pos, ids in enumerate(all_ids):
            if not ids:
                continue
            if len(ids) <= self.chunk_tokens:
                meta.append((pos, 0, len(ids)))
                win_ids.append(ids)
                continue
            start = 0
            while start < len(ids):
                end = min(len(ids), start + self.chunk_tokens)
                keep_to = end if end == len(ids) else end - self.overlap_tokens
                meta.append((pos, start, keep_to))
                win_ids.append(ids[start:end])
                if end == len(ids):
                    break
                start = keep_to
        return meta, win_ids

    def restore_batch(self, texts: Sequence[str]) -> List[str]:
        cleaned = [self.prepare_input_text(t) for t in texts]
        non_empty = [i for i, t in enumerate(cleaned) if t]
        results = list(cleaned)
        if not non_empty:
            return results

        enc = self.tokenizer(
            [cleaned[i] for i in non_empty], return_offsets_mapping=True, add_special_tokens=False
        )
        window_meta, window_ids = self._build_windows(enc["input_ids"])
        if not window_ids:
            return results

        all_offs: List[List[Tuple[int, int]]] = enc["offset_mapping"]
        batches = build_token_budget_batches(
            [len(w) + 2 for w in window_ids],
            max_tokens_per_batch=self.max_tokens_per_batch,
            max_batch_size=self.batch_size,
        )
        is_cuda = self.device.type == "cuda"
        eff_workers = self.num_workers if (is_cuda and len(batches) > 1) else 0
        loader = DataLoader(
            WindowDataset(window_ids),
            batch_sampler=batches,
            num_workers=eff_workers,
            pin_memory=is_cuda,
            collate_fn=WindowBatchCollator(self.cls_id, self.sep_id, self.pad_id, 8 if is_cuda else 1),
            prefetch_factor=self.prefetch_factor if eff_workers > 0 else None,
        )

        per_item_labels: List[Dict[int, str]] = [{} for _ in non_empty]
        use_autocast = is_cuda and self.torch_dtype in (torch.float16, torch.bfloat16)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type, dtype=self.torch_dtype, enabled=use_autocast
        ):
            for batch_indices, lengths, input_ids, attention_mask in loader:
                out = self.model(
                    input_ids=input_ids.to(self.device, non_blocking=True),
                    attention_mask=attention_mask.to(self.device, non_blocking=True),
                )
                logits = out.logits if hasattr(out, "logits") else out[0]
                for win_idx, seq_len, pred_seq in zip(batch_indices, lengths, logits.argmax(dim=-1).cpu().tolist()):
                    pos, start_tok, keep_to = window_meta[win_idx]
                    offs, item_labs = all_offs[pos], per_item_labels[pos]
                    win_preds = pred_seq[1 : 1 + seq_len]
                    for tok_idx in range(start_tok, keep_to):
                        s_off, e_off = offs[tok_idx]
                        if e_off > s_off:
                            item_labs[e_off] = self.id2label.get(win_preds[tok_idx - start_tok], "0|lower")

        for pos, orig_idx in enumerate(non_empty):
            results[orig_idx] = self._apply_labels(cleaned[orig_idx], per_item_labels[pos])
        return results

    def restore_with_cache(
        self, items: Sequence[Tuple[str, str]], cache_store: Optional[PncCacheStore] = None
    ) -> List[str]:
        """Restore `(utt_id, text)` items using an optional SQLite cache to resume across interruptions."""
        if not items:
            return []
        if cache_store is None:
            return self.restore_batch([txt for _, txt in items])

        utt_ids = [uid for uid, _ in items]
        cached = cache_store.get_many(utt_ids)
        missing_idx = [i for i, uid in enumerate(utt_ids) if uid not in cached]
        outputs = [cached.get(uid, "") for uid in utt_ids]
        if missing_idx:
            restored = self.restore_batch([items[i][1] for i in missing_idx])
            to_cache = [(utt_ids[i], txt) for i, txt in zip(missing_idx, restored)]
            for i, txt in zip(missing_idx, restored):
                outputs[i] = txt
            cache_store.put_batch(to_cache)
        return outputs
