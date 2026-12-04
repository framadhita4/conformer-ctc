"""Lhotse GigaSpeech 2 preparation, proxy subset filtering, and manifest conversion."""

import json
import os
import random
from typing import Any, Dict, Optional, Sequence

from turboctc.data.lhotse import _require_lhotse, filter_cuts_for_ctc, load_lhotse_cuts
from turboctc.preprocessing.text import IndonesianBPETokenizer


def prepare_gigaspeech2_lhotse(
    corpus_dir: str,
    output_dir: str,
    languages: Sequence[str] = ("id",),
    num_jobs: int = 1,
    write_cuts: bool = True,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Run Lhotse's built-in GigaSpeech 2 recipe (`lhotse prepare gigaspeech2`) and build lazy CutSets."""
    lhotse, _ = _require_lhotse()
    from lhotse.recipes import prepare_gigaspeech2

    os.makedirs(output_dir, exist_ok=True)
    manifests = prepare_gigaspeech2(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        languages=list(languages),
        num_jobs=max(1, int(num_jobs)),
    )

    result: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for lang, parts in manifests.items():
        result[lang] = {}
        for part, part_manifests in parts.items():
            recs = part_manifests.get("recordings")
            sups = part_manifests.get("supervisions")
            entry: Dict[str, Any] = {
                "recordings": recs,
                "supervisions": sups,
            }
            if write_cuts and recs is not None and sups is not None:
                raw_cuts_path = os.path.join(output_dir, f".raw_gigaspeech2-{lang}_cuts_{part}.jsonl.gz")
                cuts_path = os.path.join(output_dir, f"gigaspeech2-{lang}_cuts_{part}.jsonl.gz")
                try:
                    raw_cuts = lhotse.CutSet.from_manifests(
                        recordings=recs,
                        supervisions=sups,
                        output_path=raw_cuts_path,
                        lazy=True,
                    )
                    trimmed = raw_cuts.trim_to_supervisions(keep_overlapping=False)
                    trimmed.to_file(cuts_path)
                finally:
                    if os.path.exists(raw_cuts_path):
                        os.remove(raw_cuts_path)
                entry["cuts_path"] = cuts_path
            result[lang][part] = entry
    return result


def create_lhotse_proxy_subset(
    cuts: Optional[Any] = None,
    cuts_path: Optional[str] = None,
    recordings_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    output_manifest: str = "proxy_cuts.jsonl.gz",
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 15.0,
    max_hours: Optional[float] = 150.0,
    max_cuts: Optional[int] = None,
    shuffle: bool = True,
    shuffle_buffer_size: int = 10000,
    seed: int = 42,
    tokenizer: Optional[IndonesianBPETokenizer] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> Dict[str, Any]:
    """Filter and sample a proxy subset manifest without duplicating audio files on disk."""
    lhotse, _ = _require_lhotse()
    if cuts is None:
        cuts = load_lhotse_cuts(
            cuts_path=cuts_path,
            recordings_path=recordings_path,
            supervisions_path=supervisions_path,
            shar_dir=shar_dir,
        )

    filtered = filter_cuts_for_ctc(
        cuts,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        tokenizer=tokenizer,
        filter_ctc_invalid=filter_ctc_invalid,
        frame_rate_hz=frame_rate_hz,
        max_ctc_length_ratio=max_ctc_length_ratio,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
    )
    if shuffle:
        filtered = filtered.shuffle(rng=random.Random(seed), buffer_size=shuffle_buffer_size)

    out_dir = os.path.dirname(os.path.abspath(output_manifest))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
    kept = 0
    kept_sec = 0.0
    with lhotse.CutSet.open_writer(output_manifest) as writer:
        for cut in filtered:
            if max_cuts is not None and kept >= max_cuts:
                break
            dur = float(cut.duration)
            if kept > 0 and kept_sec + dur > max_sec:
                break
            if kept == 0 and dur > max_sec:
                continue
            writer.write(cut)
            kept += 1
            kept_sec += dur

    return {
        "output_manifest": output_manifest,
        "kept_cuts": kept,
        "kept_hours": round(kept_sec / 3600.0, 4),
    }


def convert_manifest_to_lhotse_cuts(
    manifest_path: str,
    output_cuts_path: str,
    default_dataset: str = "gigaspeech2_id",
) -> Dict[str, Any]:
    """Convert a `turboctc` JSONL manifest (with local `audio_path`) into a Lhotse CutSet manifest."""
    lhotse, _ = _require_lhotse()
    out_dir = os.path.dirname(os.path.abspath(output_cuts_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    kept = 0
    kept_sec = 0.0
    skipped = 0
    with open(manifest_path, "r", encoding="utf-8") as mf, lhotse.CutSet.open_writer(output_cuts_path) as writer:
        for idx, line in enumerate(mf):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            audio_path = str(obj.get("audio_path") or "").strip()
            if not audio_path or not os.path.exists(audio_path):
                skipped += 1
                continue
            utt_id = str(
                obj.get("id")
                or os.path.splitext(os.path.basename(audio_path))[0]
                or f"utt_{idx:08d}"
            )
            rec = lhotse.Recording.from_file(audio_path, recording_id=utt_id)
            dur = float(obj.get("duration") or rec.duration)
            sup = lhotse.SupervisionSegment(
                id=utt_id,
                recording_id=utt_id,
                start=0.0,
                duration=dur,
                channel=0,
                language="id",
                text=str(obj.get("text") or "").strip(),
            )
            custom: Dict[str, Any] = {"dataset": str(obj.get("dataset") or default_dataset)}
            if obj.get("token_ids") is not None:
                custom["token_ids"] = [int(t) for t in obj["token_ids"]]
            cut = lhotse.MonoCut(
                id=utt_id,
                start=0.0,
                duration=dur,
                channel=0,
                recording=rec,
                supervisions=[sup],
                custom=custom,
            )
            writer.write(cut)
            kept += 1
            kept_sec += dur

    return {
        "output_cuts_path": output_cuts_path,
        "kept_cuts": kept,
        "skipped": skipped,
        "kept_hours": round(kept_sec / 3600.0, 4),
    }
