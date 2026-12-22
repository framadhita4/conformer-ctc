"""Factory mapping `--source` names (`gs2`, `cv`, `yodas`, `lemas`, `hf`) to sample iterators."""

from typing import Any, Dict, Iterable, Optional, Tuple

from turboctc.prepare.hf_gs2 import parse_hf_slice


def _clean_opt(val: Optional[str]) -> Optional[str]:
    return val.strip() if isinstance(val, str) and val.strip() else None


def _build_hf_sample_iterator(
    source: str,
    split: Optional[str] = None,
    max_samples: Optional[int] = None,
    hf_slice_spec: Optional[str] = None,
    yodas_repo: str = "espnet/yodas_owsmv4",
    yodas_subset: str = "yodas0.10",
    yodas_config: str = "id",
    yodas_require_pnc: bool = False,
    lemas_repo: str = "LEMAS-Project/LEMAS-Dataset-train",
    lemas_config: str = "id",
    max_duration_sec: float = 25.0,
    decode_workers: Optional[int] = None,
    cv_source: str = "hf",
    cv_dir: Optional[str] = None,
    cv_tsv: str = "validated.tsv",
    cv_hf_repo: str = "fsicoli/common_voice_17_0",
    cv_hf_config: str = "id",
    cv_min_up_votes: int = 1,
    cv_max_down_votes: int = 0,
    hf_dataset: Optional[str] = None,
    hf_config: Optional[str] = None,
    hf_text_column: Optional[str] = None,
    hf_audio_column: Optional[str] = None,
    hf_dataset_name: Optional[str] = None,
    hf_trust_remote_code: bool = False,
    hf_streaming: bool = True,
) -> Tuple[Iterable[Dict[str, Any]], str]:
    from turboctc.prepare.gigaspeech2 import _iter_hf_gigaspeech2_id
    from turboctc.prepare.sources import (
        iter_common_voice_hf,
        iter_common_voice_tsv,
        iter_hf_asr_dataset,
        iter_lemas_hf,
        iter_yodas_hf,
    )
    from turboctc.prepare.sources.common import resolve_repo_dataset_name, sanitize_dataset_tag

    hf_slice = parse_hf_slice(hf_slice_spec)
    src = source.strip().lower()

    if src == "gs2":
        resolved_split = split or "train"
        return _iter_hf_gigaspeech2_id(split=resolved_split, max_samples=max_samples, hf_slice=hf_slice), f"gigaspeech2_id_{resolved_split}"

    if src == "cv":
        if cv_source == "tsv":
            if not cv_dir:
                raise ValueError("--cv_dir is required when --cv_source tsv")
            return (
                iter_common_voice_tsv(
                    cv_dir=cv_dir, tsv_name=cv_tsv, min_up_votes=cv_min_up_votes,
                    max_down_votes=cv_max_down_votes, max_samples=max_samples,
                ),
                "common_voice_id",
            )
        return (
            iter_common_voice_hf(
                repo_id=cv_hf_repo, config_name=cv_hf_config, split=(split or "validated"),
                min_up_votes=cv_min_up_votes, max_down_votes=cv_max_down_votes,
                max_samples=max_samples, hf_slice=hf_slice,
            ),
            "common_voice_id",
        )

    if src == "yodas":
        cfg_tag = yodas_config.split(",")[0].strip() or "id"
        return (
            iter_yodas_hf(
                repo_id=yodas_repo, config_names=yodas_config, split=(split or "train"),
                subset=yodas_subset, require_pnc=yodas_require_pnc, max_samples=max_samples,
                max_segment_sec=max_duration_sec, hf_slice=hf_slice, decode_workers=decode_workers,
            ),
            f"yodas_owsmv4_{cfg_tag}",
        )

    if src == "lemas":
        cfg_clean = lemas_config.strip() or "id"
        ds_tag = _clean_opt(hf_dataset_name) or sanitize_dataset_tag(f"lemas_{cfg_clean}")
        return (
            iter_lemas_hf(
                repo_id=lemas_repo, config_name=cfg_clean, split=(split or "train"),
                dataset_name=ds_tag, max_samples=max_samples, hf_slice=hf_slice,
            ),
            ds_tag,
        )

    if src == "hf":
        if not hf_dataset or not str(hf_dataset).strip():
            raise ValueError("`--hf_dataset` (or `lhotse.hf_dataset`) is required when `--source hf`.")
        cfg_clean = _clean_opt(hf_config)
        default_ds = _clean_opt(hf_dataset_name) or resolve_repo_dataset_name(hf_dataset, cfg_clean)
        return (
            iter_hf_asr_dataset(
                repo_id=hf_dataset, config_name=cfg_clean, split=(split or "train"),
                text_column=hf_text_column, audio_column=hf_audio_column, dataset_name=default_ds,
                trust_remote_code=hf_trust_remote_code, max_samples=max_samples,
                hf_slice=hf_slice, streaming=hf_streaming,
            ),
            default_ds,
        )

    raise ValueError(f"Unsupported source {source!r}; expected 'gs2', 'cv', 'yodas', 'lemas', or 'hf'.")
