"""Streaming Hugging Face YODAS OWSM v4 iterator with coalesced byte-range fetching."""

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
import warnings

from turboctc.data.streaming import _STREAM_READ_ERRORS, fetch_byte_range, iter_stream_lines, open_binary_stream
from turboctc.prepare.sources.common import ResumableSampleIterator
from turboctc.prepare.sources.yodas_ark import (
    DEFAULT_YODAS_OWSMV4_REPO,
    DEFAULT_YODAS_OWSMV4_SUBSET,
    build_owsmv4_sample_from_raw,
    parse_kaldi_ark_record,
    plan_owsmv4_utterance_chunks,
    resolve_yodas_owsmv4_lang,
    resolve_yodas_owsmv4_subset_dir,
)


def _fetch_owsmv4_window(
    repo_id: str,
    ark_rel_path: str,
    win_items: List[Tuple[int, str, int, List[Dict[str, Any]]]],
    tail_pad_bytes: int = 1024 * 1024,
) -> List[Tuple[int, Dict[str, Any]]]:
    """Fetch one coalesced byte window from a `data_wav.ark` file and decode matching samples."""
    from huggingface_hub import hf_hub_url

    uri = hf_hub_url(repo_id, ark_rel_path, repo_type="dataset")
    win_start = win_items[0][2]
    win_end = win_items[-1][2] + tail_pad_bytes - 1
    results: List[Tuple[int, Dict[str, Any]]] = []
    try:
        buf = fetch_byte_range(uri, win_start, win_end)
    except _STREAM_READ_ERRORS as exc:
        warnings.warn(f"Skipping YODAS OWSM v4 window '{ark_rel_path}' [{win_start}:{win_end}]: {exc}", RuntimeWarning, stacklevel=2)
        return results

    for order_idx, utt_id, offset, chunks in win_items:
        raw_audio, needed_total = parse_kaldi_ark_record(buf, offset - win_start)
        if raw_audio is None and needed_total is not None and needed_total > 0:
            try:
                raw_audio, _ = parse_kaldi_ark_record(fetch_byte_range(uri, offset, offset + needed_total - 1), 0)
            except _STREAM_READ_ERRORS:
                raw_audio = None
        if raw_audio:
            results.extend((order_idx, smp) for smp in build_owsmv4_sample_from_raw(utt_id, raw_audio, chunks))
    return results


def _materialize_owsmv4_batch(
    batch: List[Tuple[str, str, int, List[Dict[str, Any]]]],
    repo_id: str,
    pool: Optional[ThreadPoolExecutor] = None,
    max_gap_bytes: int = 2 * 1024 * 1024,
    max_window_bytes: int = 8 * 1024 * 1024,
) -> List[Dict[str, Any]]:
    """Coalesce nearby `data_wav.ark` offsets into Range windows and fetch/decode in parallel."""
    if not batch:
        return []
    by_ark: Dict[str, List[Tuple[int, str, int, List[Dict[str, Any]]]]] = {}
    for order_idx, (utt_id, ark_rel_path, offset, chunks) in enumerate(batch):
        by_ark.setdefault(ark_rel_path, []).append((order_idx, utt_id, offset, chunks))

    windows: List[Tuple[str, List[Tuple[int, str, int, List[Dict[str, Any]]]]]] = []
    for ark_rel_path, items in by_ark.items():
        items.sort(key=lambda x: x[2])
        cur_win = [items[0]]
        win_start = prev_off = items[0][2]
        for it in items[1:]:
            off = it[2]
            if (off - prev_off) <= max_gap_bytes and (off - win_start) <= max_window_bytes:
                cur_win.append(it)
            else:
                windows.append((ark_rel_path, cur_win))
                cur_win = [it]
                win_start = off
            prev_off = off
        windows.append((ark_rel_path, cur_win))

    ordered_samples: List[Tuple[int, Dict[str, Any]]] = []
    if pool is not None and len(windows) > 1:
        for fut in [pool.submit(_fetch_owsmv4_window, repo_id, ap, wi) for ap, wi in windows]:
            ordered_samples.extend(fut.result())
    else:
        for ap, wi in windows:
            ordered_samples.extend(_fetch_owsmv4_window(repo_id, ap, wi))
    ordered_samples.sort(key=lambda x: x[0])
    return [smp for _, smp in ordered_samples]


def _next_kaldi_entry(line_iter: Iterator[bytes]) -> Optional[Tuple[bytes, bytes]]:
    for raw in line_iter:
        parts = raw.split(None, 1)
        if len(parts) == 2:
            return parts[0], parts[1]
    return None


class _YodasOwsmV4Iterator(ResumableSampleIterator):
    """Streaming iterator over `espnet/yodas_owsmv4` (`wav.scp` + `text` + Range-fetched `data_wav.ark`)."""

    def __init__(
        self,
        repo_id: str = DEFAULT_YODAS_OWSMV4_REPO,
        config_names: Union[str, Sequence[str]] = ("id",),
        subset: str = DEFAULT_YODAS_OWSMV4_SUBSET,
        min_words: int = 2,
        require_pnc: bool = False,
        max_hours: Optional[float] = None,
        max_samples: Optional[int] = None,
        max_segment_sec: Optional[float] = 25.0,
        hf_slice: Optional[Tuple[int, int]] = None,
        decode_workers: Optional[int] = None,
        batch_size: int = 128,
    ) -> None:
        super().__init__(max_hours=max_hours, max_samples=max_samples)
        raw_configs = config_names.split(",") if isinstance(config_names, str) else config_names
        configs = [str(c).strip() for c in raw_configs if str(c).strip()]
        if not configs:
            raise ValueError("Provide at least one YODAS language config (e.g. 'id').")
        self.repo_id = repo_id
        self.subset_dir = resolve_yodas_owsmv4_subset_dir(subset)
        self.min_words = min_words
        self.require_pnc = require_pnc
        self.max_segment_sec = max_segment_sec
        self.hf_slice = hf_slice
        self.decode_workers = decode_workers
        self.batch_size = max(1, int(batch_size))
        self.suffix_to_tag = {
            f"_{owsm}_asr".encode("ascii"): tag
            for cfg in configs
            for tag, owsm in (resolve_yodas_owsmv4_lang(cfg),)
        }
        self.target_suffixes = tuple(self.suffix_to_tag.keys())

    def _plan_entry(self, w_uid_b: bytes, w_val_b: bytes, t_val_b: bytes) -> Optional[Tuple[str, str, int, List[Dict[str, Any]]]]:
        if not w_uid_b.endswith(self.target_suffixes):
            return None
        ark_spec = w_val_b.decode("utf-8", errors="replace").strip()
        if ":" not in ark_spec:
            return None
        ark_rel_path, off_str = ark_spec.rsplit(":", 1)
        try:
            offset = int(off_str)
        except ValueError:
            return None
        if offset < 0:
            return None
        lang_tag = next(tag for sfx, tag in self.suffix_to_tag.items() if w_uid_b.endswith(sfx))
        utt_id = w_uid_b.decode("utf-8", errors="replace")
        planned = plan_owsmv4_utterance_chunks(
            utt_id=utt_id,
            body=t_val_b.decode("utf-8", errors="replace"),
            lang_tag=lang_tag,
            min_words=self.min_words,
            require_pnc=self.require_pnc,
            max_segment_sec=self.max_segment_sec,
        )
        return (utt_id, ark_rel_path, offset, planned) if planned else None

    def _generate(self) -> Iterator[Dict[str, Any]]:
        from huggingface_hub import hf_hub_url

        wav_url = hf_hub_url(self.repo_id, f"{self.subset_dir}/wav.scp", repo_type="dataset")
        text_url = hf_hub_url(self.repo_id, f"{self.subset_dir}/text", repo_type="dataset")
        slice_idx, num_slices = self.hf_slice if self.hf_slice is not None else (0, 1)
        workers = max(1, int(self.decode_workers)) if self.decode_workers is not None else min(8, max(1, os.cpu_count() or 4))
        eff_batch = min(self.batch_size, max(1, int(self.max_samples))) if self.max_samples is not None else self.batch_size

        planned_idx = 0
        batch: List[Tuple[str, str, int, List[Dict[str, Any]]]] = []
        pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            with open_binary_stream(wav_url) as ws, open_binary_stream(text_url) as ts:
                w_lines, t_lines = iter_stream_lines(ws), iter_stream_lines(ts)
                w_entry, t_entry = _next_kaldi_entry(w_lines), _next_kaldi_entry(t_lines)
                while w_entry is not None and t_entry is not None:
                    if w_entry[0] == t_entry[0]:
                        entry = self._plan_entry(w_entry[0], w_entry[1], t_entry[1])
                        if entry is not None:
                            utt_id, ark_rel_path, offset, planned = entry
                            kept: List[Dict[str, Any]] = []
                            for ch in planned:
                                keep = (num_slices <= 1) or ((planned_idx % num_slices) == slice_idx)
                                planned_idx += 1
                                if not keep:
                                    continue
                                if self._skip_remaining > 0:
                                    self._skip_remaining -= 1
                                    continue
                                kept.append(ch)
                            if kept:
                                batch.append((utt_id, ark_rel_path, offset, kept))
                                if len(batch) >= eff_batch:
                                    yield from _materialize_owsmv4_batch(batch, self.repo_id, pool=pool)
                                    batch.clear()
                        w_entry, t_entry = _next_kaldi_entry(w_lines), _next_kaldi_entry(t_lines)
                    elif w_entry[0] < t_entry[0]:
                        w_entry = _next_kaldi_entry(w_lines)
                    else:
                        t_entry = _next_kaldi_entry(t_lines)
            if batch:
                yield from _materialize_owsmv4_batch(batch, self.repo_id, pool=pool)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)


def iter_yodas_hf(
    repo_id: str = DEFAULT_YODAS_OWSMV4_REPO,
    config_names: Union[str, Sequence[str]] = ("id",),
    split: str = "train",
    subset: str = DEFAULT_YODAS_OWSMV4_SUBSET,
    min_words: int = 2,
    require_pnc: bool = False,
    max_hours: Optional[float] = None,
    max_samples: Optional[int] = None,
    max_segment_sec: Optional[float] = 25.0,
    hf_slice: Optional[Tuple[int, int]] = None,
    streaming: bool = True,
    decode_workers: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream speech utterances from Hugging Face YODAS OWSM v4 (`espnet/yodas_owsmv4`, `yodas0.10`, e.g. `id`)."""
    del split, streaming
    return _YodasOwsmV4Iterator(
        repo_id=repo_id, config_names=config_names, subset=subset, min_words=min_words,
        require_pnc=require_pnc, max_hours=max_hours, max_samples=max_samples,
        max_segment_sec=max_segment_sec, hf_slice=hf_slice, decode_workers=decode_workers,
    )
