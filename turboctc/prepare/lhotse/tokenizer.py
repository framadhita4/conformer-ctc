"""Lazy Lhotse transcript iteration, text corpus export, and SentencePiece BPE training."""

import glob
import os
import tempfile
from typing import Any, Iterable, Iterator, Optional, Sequence, Tuple

from turboctc.data.lhotse import (
    _extract_cut_text,
    _require_lhotse,
    _resolve_manifest_paths,
    _resolve_shar_dirs,
    is_hf_shar_uri,
    load_lhotse_cuts,
)
from turboctc.data.lhotse.hf_source import download_hf_shar_cuts_only
from turboctc.preprocessing.text import IndonesianBPETokenizer, normalize_text_for_mode


def _iter_shar_cut_entries(shar_dir: str) -> Iterator[Any]:
    lhotse, _ = _require_lhotse()
    if is_hf_shar_uri(shar_dir):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_pairs, _ = download_hf_shar_cuts_only(shar_dir, dest_dir=tmpdir, max_workers=8)
            shar_cuts = [local_cached for local_cached, _ in manifest_pairs]
            for manifest_file in shar_cuts:
                yield from lhotse.CutSet.from_jsonl_lazy(manifest_file)
        return
    else:
        shar_cuts = sorted(glob.glob(os.path.join(shar_dir, "cuts*.jsonl*")))
        if not shar_cuts:
            raise FileNotFoundError(f"No Lhotse Shar cut manifests found in: {shar_dir}")
    for manifest_file in shar_cuts:
        yield from lhotse.CutSet.from_jsonl_lazy(manifest_file)


def _round_robin_iters(iterables: Sequence[Iterable[Any]]) -> Iterator[Any]:
    active = [iter(it) for it in iterables]
    while active:
        next_active = []
        for it in active:
            try:
                yield next(it)
                next_active.append(it)
            except StopIteration:
                continue
        active = next_active


def iter_lhotse_texts(
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    normalize: bool = True,
    max_samples: Optional[int] = None,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> Iterator[Tuple[str, str]]:
    """Yield `(utt_id, text)` lazily from Lhotse manifests or Shar metadata (comma-list aware) without decoding audio."""
    lhotse, _ = _require_lhotse()
    yielded = 0

    def _clean(raw: str) -> str:
        if normalize:
            return normalize_text_for_mode(raw, text_mode=text_mode, numbers_to_words=numbers_to_words)
        return raw.strip()

    if supervisions_path is not None:
        sups = lhotse.SupervisionSet.from_jsonl_lazy(supervisions_path)
        for sup in sups:
            if max_samples is not None and yielded >= max_samples:
                return
            text = _clean(str(getattr(sup, "text", "") or ""))
            if not text:
                continue
            yield str(sup.id), text
            yielded += 1
        return

    if shar_dir is not None and cuts is None:
        # Read only `cuts.*.jsonl.gz` in Shar dir(s) so audio `.tar` archives are never opened.
        shar_dirs = _resolve_shar_dirs(shar_dir)
        if not shar_dirs:
            raise FileNotFoundError(f"No Lhotse Shar directory found: {shar_dir}")
        cut_stream = (
            _iter_shar_cut_entries(shar_dirs[0])
            if len(shar_dirs) == 1
            else _round_robin_iters([_iter_shar_cut_entries(d) for d in shar_dirs])
        )
        for cut in cut_stream:
            if max_samples is not None and yielded >= max_samples:
                return
            text = _clean(_extract_cut_text(cut))
            if not text:
                continue
            yield str(cut.id), text
            yielded += 1
        return

    if cuts is None and cuts_path is not None:
        resolved = _resolve_manifest_paths(cuts_path)
        if not resolved:
            raise FileNotFoundError(f"No Lhotse CutSet manifest matched: {cuts_path}")
        if len(resolved) > 1:
            cut_stream = _round_robin_iters([lhotse.CutSet.from_jsonl_lazy(p) for p in resolved])
            for cut in cut_stream:
                if max_samples is not None and yielded >= max_samples:
                    return
                text = _clean(_extract_cut_text(cut))
                if not text:
                    continue
                yield str(cut.id), text
                yielded += 1
            return

    if cuts is None:
        cuts = load_lhotse_cuts(cuts_path=cuts_path)

    for cut in cuts:
        if max_samples is not None and yielded >= max_samples:
            return
        text = _clean(_extract_cut_text(cut))
        if not text:
            continue
        yield str(cut.id), text
        yielded += 1


def export_lhotse_text_corpus(
    corpus_path: str,
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    max_lines: int = 2_000_000,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> int:
    """Write normalized Lhotse transcripts to a plain-text corpus file for SentencePiece training."""
    out_dir = os.path.dirname(os.path.abspath(corpus_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    count = 0
    with open(corpus_path, "w", encoding="utf-8") as f:
        for _, text in iter_lhotse_texts(
            cuts=cuts,
            cuts_path=cuts_path,
            supervisions_path=supervisions_path,
            shar_dir=shar_dir,
            normalize=True,
            max_samples=max_lines,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        ):
            f.write(text + "\n")
            count += 1
            if count >= max_lines:
                break

    if count == 0:
        raise ValueError("No non-empty normalized transcripts found in Lhotse manifest.")
    return count


def train_tokenizer_from_lhotse(
    output_prefix: str,
    vocab_size: int = 2560,
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    max_lines: int = 2_000_000,
    num_threads: Optional[int] = None,
    corpus_txt_path: Optional[str] = None,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> str:
    """Train a SentencePiece BPE tokenizer (e.g. 512 / 1024 / 2048 / 2560 / 4096) directly from Lhotse manifests."""
    corpus_path = corpus_txt_path or f"{output_prefix}.corpus.txt"
    if corpus_txt_path is None or not os.path.exists(corpus_path):
        count = export_lhotse_text_corpus(
            corpus_path=corpus_path,
            cuts=cuts,
            cuts_path=cuts_path,
            supervisions_path=supervisions_path,
            shar_dir=shar_dir,
            max_lines=max_lines,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
    else:
        with open(corpus_path, "r", encoding="utf-8") as f:
            count = sum(1 for _ in f)

    return IndonesianBPETokenizer.train(
        input_txt_path=corpus_path,
        model_prefix=output_prefix,
        vocab_size=vocab_size,
        input_sentence_size=(0 if count <= 100 else min(count, max_lines)),
        num_threads=num_threads,
    )
