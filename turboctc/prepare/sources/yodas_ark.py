"""YODAS OWSM v4 text cleaning, segment planning, and Kaldi ark audio parsing."""

from collections import Counter
import re
from typing import Any, Dict, List, Optional, Tuple

from turboctc.prepare.pnc import has_pnc_formatting
from turboctc.prepare.sources.common import MULTI_SPACE_RE
from turboctc.preprocessing.audio import (
    decode_audio_to_float32_mono,
    probe_audio_bytes_info,
    resample_audio_array_mono,
)
from turboctc.preprocessing.text import normalize_indonesian_text

DEFAULT_YODAS_OWSMV4_REPO = "espnet/yodas_owsmv4"
DEFAULT_YODAS_OWSMV4_SUBSET = "yodas0.10"

_ANNOTATION_ONLY_RE = re.compile(r"(\[[^\]]*\]|<[^>]*>|\([^)]*\))")
_OWSMV4_SEG_RE = re.compile(r"<([0-9]+(?:\.[0-9]+)?)>\s*([^<]+?)\s*<([0-9]+(?:\.[0-9]+)?)>")
_OWSMV4_TAG_RE = re.compile(r"<[^>]+>")

_YODAS_OWSMV4_LANG_ALIASES: Dict[str, str] = {
    "id": "ind", "id_id": "ind", "ind": "ind", "en": "eng", "eng": "eng",
    "vi": "vie", "vie": "vie", "ja": "jpn", "jpn": "jpn", "ko": "kor", "kor": "kor",
    "zh": "zho", "zho": "zho", "fr": "fra", "fra": "fra", "de": "deu", "deu": "deu",
    "es": "spa", "spa": "spa", "pt": "por", "por": "por", "ru": "rus", "rus": "rus",
    "it": "ita", "ita": "ita", "tr": "tur", "tur": "tur", "nl": "nld", "nld": "nld",
    "pl": "pol", "pol": "pol", "uk": "ukr", "ukr": "ukr", "th": "tha", "tha": "tha",
    "hi": "hin", "hin": "hin", "ar": "ara", "ara": "ara",
}


def is_yodas_text_clean(text: str, min_words: int = 2, max_non_latin_ratio: float = 0.25) -> bool:
    """Filter YODAS YouTube captions against stage-tag-only, non-Indonesian script, or spam."""
    cleaned = MULTI_SPACE_RE.sub(" ", _ANNOTATION_ONLY_RE.sub(" ", str(text or ""))).strip()
    if not cleaned:
        return False
    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    if not alpha_chars:
        return False
    if (sum(1 for ch in alpha_chars if ord(ch) > 0x024F) / float(len(alpha_chars))) > max_non_latin_ratio:
        return False
    words = normalize_indonesian_text(cleaned).split()
    if len(words) < min_words:
        return False
    if len(words) >= 6 and (Counter(words).most_common(1)[0][1] / float(len(words))) > 0.6:
        return False
    return True


def resolve_yodas_owsmv4_lang(cfg_name: str) -> Tuple[str, str]:
    """Map a YODAS config name (e.g. `'id'`, `'id000'`, `'ind'`) to `(dataset_tag, owsm_lang_code)`."""
    raw = cfg_name.strip().lower()
    if raw.endswith("_metadata"):
        raw = raw[: -len("_metadata")]
    base = re.sub(r"\d+$", "", raw) or raw
    owsm_lang = _YODAS_OWSMV4_LANG_ALIASES.get(raw) or _YODAS_OWSMV4_LANG_ALIASES.get(base) or base
    return (base if base in _YODAS_OWSMV4_LANG_ALIASES else owsm_lang), owsm_lang


def resolve_yodas_owsmv4_subset_dir(subset: str) -> str:
    cleaned = str(subset or DEFAULT_YODAS_OWSMV4_SUBSET).strip().strip("/")
    if not cleaned:
        return f"dump/raw/{DEFAULT_YODAS_OWSMV4_SUBSET}"
    return cleaned if "/" in cleaned else f"dump/raw/{cleaned}"


def _parse_owsmv4_utt_duration(utt_id: str) -> Optional[float]:
    parts = utt_id.rsplit("_", 4)
    if len(parts) < 5:
        return None
    try:
        dur = (int(parts[-3]) - int(parts[-4])) / 1000.0
    except ValueError:
        return None
    return dur if dur > 0.0 else None


def _is_chunk_valid(text: str, min_words: int, require_pnc: bool) -> bool:
    return bool(text) and is_yodas_text_clean(text, min_words=min_words) and (
        not require_pnc or has_pnc_formatting(text)
    )


def _make_chunk(
    sub_idx: Optional[int], start_sec: Optional[float], end_sec: Optional[float],
    text: str, est_dur: Optional[float], lang_tag: str,
) -> Dict[str, Any]:
    return {
        "sub_idx": sub_idx, "start_sec": start_sec, "end_sec": end_sec,
        "text": text, "est_dur": est_dur, "lang_tag": lang_tag,
    }


def plan_owsmv4_utterance_chunks(
    utt_id: str,
    body: str,
    lang_tag: str,
    min_words: int,
    require_pnc: bool,
    max_segment_sec: Optional[float],
    max_gap_sec: float = 2.0,
) -> List[Dict[str, Any]]:
    """Plan clean output chunks for one OWSM v4 utterance before fetching audio bytes."""
    segments: List[Tuple[float, float, str]] = []
    for start_s, txt, end_s in _OWSMV4_SEG_RE.findall(body):
        cleaned = MULTI_SPACE_RE.sub(" ", txt).strip()
        s_f, e_f = float(start_s), float(end_s)
        if cleaned and e_f > s_f:
            segments.append((s_f, e_f, cleaned))

    utt_dur = _parse_owsmv4_utt_duration(utt_id)
    if not segments:
        plain = MULTI_SPACE_RE.sub(" ", _OWSMV4_TAG_RE.sub(" ", body)).strip()
        if not _is_chunk_valid(plain, min_words, require_pnc):
            return []
        if max_segment_sec is not None and utt_dur is not None and utt_dur > max_segment_sec:
            return []
        return [_make_chunk(None, None, None, plain, utt_dur, lang_tag)]

    total_dur = utt_dur if utt_dur is not None else max(e for _, e, _ in segments)
    if max_segment_sec is None or total_dur <= max_segment_sec:
        full_text = MULTI_SPACE_RE.sub(" ", " ".join(t for _, _, t in segments)).strip()
        return [_make_chunk(None, None, None, full_text, total_dur, lang_tag)] if _is_chunk_valid(full_text, min_words, require_pnc) else []

    groups: List[Tuple[float, float, List[str]]] = []
    gs, ge, gtexts = segments[0][0], segments[0][1], [segments[0][2]]
    for s, e, txt in segments[1:]:
        if (e - gs) <= max_segment_sec and (s - ge) <= max_gap_sec:
            ge = e
            gtexts.append(txt)
        else:
            groups.append((gs, ge, gtexts))
            gs, ge, gtexts = s, e, [txt]
    groups.append((gs, ge, gtexts))

    planned: List[Dict[str, Any]] = []
    for idx, (gs, ge, gtexts) in enumerate(groups):
        gtext = MULTI_SPACE_RE.sub(" ", " ".join(gtexts)).strip()
        if _is_chunk_valid(gtext, min_words, require_pnc):
            planned.append(_make_chunk(idx, gs, ge, gtext, ge - gs, lang_tag))
    return planned


def parse_kaldi_ark_record(buf: bytes, rel_offset: int) -> Tuple[Optional[bytes], Optional[int]]:
    """Extract embedded audio bytes (`AUDIO` or `RIFF` Kaldi ark record) starting at `rel_offset`."""
    if rel_offset < 0 or rel_offset >= len(buf):
        return None, None
    if buf[rel_offset : rel_offset + 5] == b"AUDIO":
        if rel_offset + 6 > len(buf):
            return None, None
        len_bytes = buf[rel_offset + 5]
        header_len = 6 + len_bytes
        if not (1 <= len_bytes <= 8) or rel_offset + header_len > len(buf):
            return None, None
        payload_len = int.from_bytes(buf[rel_offset + 6 : rel_offset + header_len], "little")
        total_needed = header_len + payload_len
        if payload_len <= 0:
            return None, None
        return (buf[rel_offset + header_len : rel_offset + total_needed], total_needed) if rel_offset + total_needed <= len(buf) else (None, total_needed)
    if buf[rel_offset : rel_offset + 4] == b"RIFF":
        if rel_offset + 8 > len(buf):
            return None, None
        payload_len = int.from_bytes(buf[rel_offset + 4 : rel_offset + 8], "little") + 8
        if payload_len <= 8:
            return None, None
        return (buf[rel_offset : rel_offset + payload_len], payload_len) if rel_offset + payload_len <= len(buf) else (None, payload_len)
    return None, None


def _make_array_sample(utt_id: str, lang_tag: str, text: str, wav: Any) -> Dict[str, Any]:
    return {
        "id": f"yodas_owsmv4_{utt_id}",
        "dataset": f"yodas_owsmv4_{lang_tag}",
        "text": text,
        "duration": float(len(wav) / 16000.0),
        "audio_array": wav,
        "sample_rate": 16000,
    }


def build_owsmv4_sample_from_raw(
    utt_id: str, raw_audio: bytes, chunks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Convert raw Kaldi ark audio bytes and planned text chunks into canonical sample dicts."""
    if not raw_audio or not chunks:
        return []
    if len(chunks) == 1 and chunks[0]["sub_idx"] is None:
        ch = chunks[0]
        sr, channels, probed_dur = probe_audio_bytes_info(raw_audio)
        if sr and sr > 0 and probed_dur and probed_dur > 0.0:
            return [{
                "id": f"yodas_owsmv4_{utt_id}",
                "dataset": f"yodas_owsmv4_{ch['lang_tag']}",
                "text": ch["text"],
                "duration": float(probed_dur),
                "audio_bytes": raw_audio,
                "audio_ext": "wav" if raw_audio[:4] == b"RIFF" else "flac",
                "sample_rate": int(sr),
                "channels": int(channels or 1),
            }]

    try:
        arr, sr_dec, _ = decode_audio_to_float32_mono(raw_audio)
    except Exception:
        return []
    mono_16k = arr if sr_dec == 16000 else resample_audio_array_mono(arr, sr_dec, target_sr=16000)
    if len(mono_16k) == 0:
        return []

    if len(chunks) == 1 and chunks[0]["sub_idx"] is None:
        return [_make_array_sample(utt_id, chunks[0]["lang_tag"], chunks[0]["text"], mono_16k)]

    out: List[Dict[str, Any]] = []
    for ch in chunks:
        start_i = max(0, int(round(float(ch["start_sec"]) * 16000.0)))
        end_i = min(len(mono_16k), int(round(float(ch["end_sec"]) * 16000.0)))
        seg_wav = mono_16k[start_i:end_i]
        if len(seg_wav) > 0:
            sub_tag = f"_{int(ch['sub_idx']):02d}" if ch["sub_idx"] is not None else ""
            out.append(_make_array_sample(f"{utt_id}{sub_tag}", ch["lang_tag"], ch["text"], seg_wav))
    return out
