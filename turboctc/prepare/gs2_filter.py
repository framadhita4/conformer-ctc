"""CPU filtering, multiprocessing preparation, and tokenizer training for GigaSpeech 2."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from typing import Callable, Dict, Iterable, Optional, Tuple

from turboctc.prepare.io import (
    TarAndManifestWriter,
    configure_worker_threads,
    make_progress_bar,
    prepare_single_sample,
    resolve_num_workers,
)
from turboctc.preprocessing.text import IndonesianBPETokenizer, normalize_indonesian_text

_WORKER_TOKENIZER: Optional[IndonesianBPETokenizer] = None


def _init_cpu_worker(tokenizer_model_path: str) -> None:
    global _WORKER_TOKENIZER
    configure_worker_threads()
    _WORKER_TOKENIZER = IndonesianBPETokenizer(tokenizer_model_path)


def _cpu_worker_task(
    task: Tuple[Dict, float, float, float, bool, str, int],
) -> Tuple[str, Optional[Tuple[str, float, str, Optional[bytes], Optional[str]]]]:
    sample, min_dur, max_dur, frame_rate_hz, write_tar_shards, split_name, fallback_idx = task
    assert _WORKER_TOKENIZER is not None
    return prepare_single_sample(
        sample=sample,
        tokenizer=_WORKER_TOKENIZER,
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
        frame_rate_hz=frame_rate_hz,
        write_tar_shards=write_tar_shards,
        split_name=split_name,
        fallback_idx=fallback_idx,
    )


def _record_result(writer: TarAndManifestWriter, status: str, payload) -> bool:
    if status == "kept":
        assert payload is not None
        return writer.try_add_kept(payload)
    writer.add_drop(status)
    return True


def filter_and_prepare_records(
    samples: Iterable[Dict],
    tokenizer: IndonesianBPETokenizer,
    output_dir: str,
    split_name: str = "train",
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    max_hours: Optional[float] = None,
    write_tar_shards: bool = False,
    shard_size_mb: int = 1024,
    frame_rate_hz: float = 12.5,
    log_every: int = 1000,
    num_workers: Optional[int] = None,
    shard_subdir: Optional[str] = None,
    manifest_name: Optional[str] = None,
    on_shard_closed: Optional[Callable[[str], None]] = None,
) -> Dict[str, float]:
    """Filter samples on CPU and export either JSONL manifest or WebDataset `.tar` shards."""
    workers = resolve_num_workers(num_workers)
    tok_model_path = getattr(tokenizer, "model_path", None)
    can_parallelize = (
        workers > 1
        and isinstance(tok_model_path, str)
        and os.path.exists(tok_model_path)
        and not (hasattr(samples, "__len__") and len(samples) < 32)  # type: ignore[arg-type]
    )
    active_workers = workers if can_parallelize else 1
    print(
        f"[Gate 1] Filtering & preparing `{split_name}` "
        f"(write_tar_shards={write_tar_shards}, max_hours={max_hours}, workers={active_workers})...",
        flush=True,
    )

    with TarAndManifestWriter(
        output_dir=output_dir,
        split_name=split_name,
        write_tar_shards=write_tar_shards,
        shard_size_mb=shard_size_mb,
        max_hours=max_hours,
        log_every=log_every,
        shard_subdir=shard_subdir,
        manifest_name=manifest_name,
        on_shard_closed=on_shard_closed,
    ) as writer:
        if not can_parallelize:
            for idx, sample in enumerate(samples):
                status, payload = prepare_single_sample(
                    sample=sample,
                    tokenizer=tokenizer,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_duration_sec,
                    frame_rate_hz=frame_rate_hz,
                    write_tar_shards=write_tar_shards,
                    split_name=split_name,
                    fallback_idx=idx,
                )
                if not _record_result(writer, status, payload):
                    break
            writer.maybe_log_progress(force=True)
            return writer.stats

        assert tok_model_path is not None
        max_in_flight = active_workers * 4
        pending = deque()
        sample_iter = iter(samples)
        exhausted = False
        idx = 0
        executor = ProcessPoolExecutor(
            max_workers=active_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_cpu_worker,
            initargs=(tok_model_path,),
        )
        try:
            while not exhausted or pending:
                while not exhausted and len(pending) < max_in_flight:
                    try:
                        sample = next(sample_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.append(
                        executor.submit(
                            _cpu_worker_task,
                            (sample, min_duration_sec, max_duration_sec, frame_rate_hz, write_tar_shards, split_name, idx),
                        )
                    )
                    idx += 1
                if not pending:
                    break
                status, payload = pending.popleft().result()
                if not _record_result(writer, status, payload):
                    for rem in pending:
                        rem.cancel()
                    pending.clear()
                    break
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

        writer.maybe_log_progress(force=True)
        return writer.stats


def train_tokenizer_from_texts(
    texts: Iterable[str],
    output_prefix: str,
    vocab_size: int = 2560,
    max_lines: int = 2_000_000,
    num_threads: Optional[int] = None,
) -> str:
    """Normalize transcripts to a temporary corpus file and train SentencePiece BPE."""
    out_dir = os.path.dirname(output_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    corpus_path = f"{output_prefix}.corpus.txt"
    count = seen_raw = pending_pbar = 0
    pbar = make_progress_bar("[Gate 1] Normalizing corpus", total=max_lines, unit="lines")
    try:
        with open(corpus_path, "w", encoding="utf-8") as f:
            for raw in texts:
                seen_raw += 1
                norm = normalize_indonesian_text(str(raw))
                if not norm:
                    continue
                f.write(norm + "\n")
                count += 1
                pending_pbar += 1
                if pbar is not None and pending_pbar >= 2000:
                    pbar.update(pending_pbar)
                    pending_pbar = 0
                elif pbar is None and seen_raw % 250_000 == 0:
                    print(f"[Gate 1] Corpus normalization progress: {count:,}/{max_lines:,} lines...", flush=True)
                if count >= max_lines:
                    break
        if pbar is not None and pending_pbar > 0:
            pbar.update(pending_pbar)
    finally:
        if pbar is not None:
            pbar.close()
    if count == 0:
        raise ValueError("No non-empty normalized transcripts were found to train the tokenizer.")
    return IndonesianBPETokenizer.train(
        input_txt_path=corpus_path,
        model_prefix=output_prefix,
        vocab_size=vocab_size,
        input_sentence_size=min(count, max_lines),
        num_threads=num_threads,
    )
