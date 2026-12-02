"""Balanced data sampling, dynamic duration batching, streaming tar shards, and datasets."""

import contextlib
import glob
import http.client
import io
import json
import lzma
import math
import os
import random
import sqlite3
import tarfile
import time
import warnings
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, Sampler, get_worker_info

from turboctc.augment import RobustDistortionPipeline, add_background_noise
from turboctc.text import is_ctc_length_valid, normalize_indonesian_text


@dataclass
class UtteranceRecord:
    """Metadata entry for a single training utterance."""

    audio_path: Optional[str]
    duration_sec: float
    dataset_name: str
    token_ids: List[int]
    text: Optional[str] = None
    utt_id: Optional[str] = None
    teacher_token_ids: Optional[List[int]] = None
    teacher_topk_ids: Optional[torch.Tensor] = None    # (S, K)
    teacher_topk_probs: Optional[torch.Tensor] = None  # (S, K)


class TeacherTopKStore:
    """Single-file SQLite BLOB store for precomputed LLM teacher tokens and top-K distributions.

    Uses compact int32/float16 NumPy buffers so thousands of utterances can be read quickly
    from Colab/Drive with zero small-file overhead and worker-safe lazy read-only connections.
    """

    def __init__(self, db_path: str, read_only: bool = True) -> None:
        self.db_path = db_path
        self.read_only = read_only
        self._conn: Optional[sqlite3.Connection] = None

    def __getstate__(self) -> Dict[str, Any]:
        return {"db_path": self.db_path, "read_only": self.read_only}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.db_path = state["db_path"]
        self.read_only = state["read_only"]
        self._conn = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.read_only:
                self._conn = sqlite3.connect(
                    f"file:{self.db_path}?mode=ro&immutable=1",
                    uri=True,
                    check_same_thread=False,
                )
            else:
                parent = os.path.dirname(os.path.abspath(self.db_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS teacher_topk (
                        utt_id TEXT PRIMARY KEY,
                        seq_len INTEGER NOT NULL,
                        top_k INTEGER NOT NULL,
                        tokens BLOB NOT NULL,
                        topk_ids BLOB NOT NULL,
                        topk_probs BLOB NOT NULL
                    )
                    """
                )
                self._conn.commit()
        return self._conn

    def set_metadata(self, meta: Dict[str, Any]) -> None:
        conn = self._get_conn()
        conn.executemany(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            [(str(k), json.dumps(v) if not isinstance(v, str) else v) for k, v in meta.items()],
        )
        conn.commit()

    def get_metadata(self) -> Dict[str, str]:
        conn = self._get_conn()
        try:
            rows = conn.execute("SELECT key, value FROM metadata").fetchall()
            return {str(k): str(v) for k, v in rows}
        except sqlite3.OperationalError:
            return {}

    def existing_ids(self) -> Set[str]:
        conn = self._get_conn()
        return {str(r[0]) for r in conn.execute("SELECT utt_id FROM teacher_topk").fetchall()}

    def count(self) -> int:
        conn = self._get_conn()
        row = conn.execute("SELECT COUNT(*) FROM teacher_topk").fetchone()
        return int(row[0]) if row is not None else 0

    def has(self, utt_id: str) -> bool:
        conn = self._get_conn()
        row = conn.execute("SELECT 1 FROM teacher_topk WHERE utt_id = ?", (utt_id,)).fetchone()
        return row is not None

    def put_batch(self, rows: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
        if not rows:
            return
        conn = self._get_conn()
        encoded = []
        for utt_id, tokens, topk_ids, topk_probs in rows:
            tok_arr = np.ascontiguousarray(tokens, dtype=np.int32)
            ids_arr = np.ascontiguousarray(topk_ids, dtype=np.int32)
            probs_arr = np.ascontiguousarray(topk_probs, dtype=np.float16)
            seq_len, top_k = ids_arr.shape
            encoded.append(
                (
                    str(utt_id),
                    int(seq_len),
                    int(top_k),
                    tok_arr.tobytes(),
                    ids_arr.tobytes(),
                    probs_arr.tobytes(),
                )
            )
        conn.executemany(
            """
            INSERT OR REPLACE INTO teacher_topk
                (utt_id, seq_len, top_k, tokens, topk_ids, topk_probs)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            encoded,
        )
        conn.commit()

    def get(self, utt_id: str) -> Optional[Dict[str, torch.Tensor]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT seq_len, top_k, tokens, topk_ids, topk_probs FROM teacher_topk WHERE utt_id = ?",
            (utt_id,),
        ).fetchone()
        if row is None:
            return None
        seq_len, top_k, tok_blob, ids_blob, probs_blob = row
        tok_np = np.frombuffer(tok_blob, dtype=np.int32).copy()
        ids_np = np.frombuffer(ids_blob, dtype=np.int32).reshape(seq_len, top_k).copy()
        probs_np = np.frombuffer(probs_blob, dtype=np.float16).reshape(seq_len, top_k).copy()
        return {
            "teacher_tokens": torch.from_numpy(tok_np).long(),
            "teacher_topk_ids": torch.from_numpy(ids_np).long(),
            "teacher_topk_probs": torch.from_numpy(probs_np).float(),
        }

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def _resample_if_needed(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if wav.ndim > 1:
        # Handle (C, T) or (T, C) by reducing smaller channel axis when possible
        if wav.shape[0] <= 8 and wav.shape[0] < wav.shape[-1]:
            wav = wav.mean(dim=0)
        else:
            wav = wav.mean(dim=-1)
    wav = wav.float()
    if sr != target_sr:
        try:
            import torchaudio

            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, target_sr).squeeze(0)
        except ImportError:
            new_len = max(1, int(round(wav.shape[0] * target_sr / sr)))
            wav = torch.nn.functional.interpolate(
                wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
            ).view(-1)
    return wav


def _load_audio_mono_16k(path: str, target_sr: int = 16000) -> torch.Tensor:
    """Load audio file as 1D float32 tensor at `target_sr` using torchaudio or soundfile fallback."""
    try:
        import torchaudio

        wav, sr = torchaudio.load(path)
        return _resample_if_needed(wav, int(sr), target_sr)
    except ImportError:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32")
        return _resample_if_needed(torch.from_numpy(data), int(sr), target_sr)


def _load_audio_bytes_mono_16k(raw_bytes: bytes, target_sr: int = 16000) -> torch.Tensor:
    """Decode raw audio bytes (wav/flac/ogg/mp3) from memory as 1D float32 tensor."""
    bio = io.BytesIO(raw_bytes)
    try:
        import soundfile as sf

        data, sr = sf.read(bio, dtype="float32")
        return _resample_if_needed(torch.from_numpy(data), int(sr), target_sr)
    except Exception:
        import torchaudio

        bio.seek(0)
        wav, sr = torchaudio.load(bio)
        return _resample_if_needed(wav, int(sr), target_sr)


class ManifestDataset(Dataset):
    """JSONL manifest dataset supporting Stage 1, Stage 2 (distillation), and Stage 3 (robust).

    Each line in the JSONL manifest should have:
      {"audio_path": "...", "duration": 4.2, "dataset": "gigaspeech2_id", "token_ids": [12, 45, ...]}
    or "text" when a `tokenizer` is passed.
    Optional Stage 2 fields:
      "teacher_token_ids": [...], "teacher_topk_pt": "path/to/topk.pt"
    """

    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 16000,
        noise_prob: float = 0.0,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        noise_bank: Optional[List[torch.Tensor]] = None,
        robust_pipeline: Optional[RobustDistortionPipeline] = None,
        min_duration_sec: float = 0.0,
        max_duration_sec: float = float("inf"),
        filter_ctc_invalid: bool = False,
        frame_rate_hz: float = 12.5,
        max_ctc_length_ratio: float = 0.75,
        tokenizer: Optional[Any] = None,
        teacher_store: Optional[TeacherTopKStore] = None,
        require_teacher: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.noise_bank = noise_bank or []
        self.robust_pipeline = robust_pipeline
        self.teacher_store = teacher_store

        self.records: List[UtteranceRecord] = []
        self.raw_entries: List[dict] = []
        self.skipped_count = 0

        existing_teacher_ids = teacher_store.existing_ids() if (teacher_store is not None and require_teacher) else None

        with open(manifest_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                dur = float(obj["duration"])
                if dur < min_duration_sec or dur > max_duration_sec:
                    self.skipped_count += 1
                    continue

                text = obj.get("text")
                if "token_ids" in obj and obj["token_ids"] is not None:
                    token_ids = [int(t) for t in obj["token_ids"]]
                elif tokenizer is not None and text is not None:
                    norm = normalize_indonesian_text(str(text))
                    token_ids = tokenizer.encode(norm)
                    text = norm
                else:
                    self.skipped_count += 1
                    continue

                if filter_ctc_invalid and not is_ctc_length_valid(
                    dur,
                    token_ids,
                    frame_rate_hz=frame_rate_hz,
                    max_length_ratio=max_ctc_length_ratio,
                ):
                    self.skipped_count += 1
                    continue

                audio_path = obj.get("audio_path") or ""
                utt_id = str(
                    obj.get("id")
                    or (os.path.splitext(os.path.basename(audio_path))[0] if audio_path else f"row_{line_idx}")
                )

                if require_teacher:
                    has_store = existing_teacher_ids is not None and utt_id in existing_teacher_ids
                    has_inline = (
                        obj.get("teacher_token_ids") is not None
                        and obj.get("teacher_topk_pt")
                        and os.path.exists(obj["teacher_topk_pt"])
                    )
                    if not (has_store or has_inline):
                        self.skipped_count += 1
                        continue

                self.raw_entries.append(obj)
                self.records.append(
                    UtteranceRecord(
                        audio_path=audio_path,
                        duration_sec=dur,
                        dataset_name=obj.get("dataset", "default"),
                        token_ids=token_ids,
                        text=text,
                        utt_id=utt_id,
                        teacher_token_ids=obj.get("teacher_token_ids"),
                    )
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        raw = self.raw_entries[idx]
        wav = _load_audio_mono_16k(rec.audio_path, target_sr=self.sample_rate)

        if self.robust_pipeline is not None:
            clean_wav, distorted_wav = self.robust_pipeline(wav)
            return {
                "clean_waveform": clean_wav,
                "distorted_waveform": distorted_wav,
                "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
            }

        if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
            noise = (
                self.noise_bank[int(torch.randint(len(self.noise_bank), (1,)).item())]
                if self.noise_bank
                else None
            )
            wav = add_background_noise(wav, noise=noise, snr_range=self.noise_snr_range)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
        }
        if rec.text is not None:
            item["text"] = rec.text

        if self.teacher_store is not None and rec.utt_id is not None:
            t_data = self.teacher_store.get(rec.utt_id)
            if t_data is not None:
                item.update(t_data)
                return item

        if rec.teacher_token_ids is not None:
            item["teacher_tokens"] = torch.tensor(rec.teacher_token_ids, dtype=torch.long)
        if "teacher_topk_pt" in raw and raw["teacher_topk_pt"] and os.path.exists(raw["teacher_topk_pt"]):
            topk_data = torch.load(raw["teacher_topk_pt"], map_location="cpu", weights_only=True)
            item["teacher_topk_ids"] = topk_data["ids"]
            item["teacher_topk_probs"] = topk_data["probs"]

        return item


class SyntheticSmokeDataset(Dataset):
    """In-memory synthetic ASR dataset for verifying and testing all 3 training stages."""

    def __init__(
        self,
        num_samples: int = 32,
        sample_rate: int = 16000,
        min_dur_sec: float = 1.5,
        max_dur_sec: float = 4.0,
        ctc_vocab_size: int = 16384,
        teacher_vocab_size: int = 100_000,
        teacher_top_k: int = 10,
        include_distill: bool = False,
        robust_pipeline: Optional[RobustDistortionPipeline] = None,
        noise_prob: float = 0.25,
    ) -> None:
        self.sample_rate = sample_rate
        self.include_distill = include_distill
        self.robust_pipeline = robust_pipeline
        self.noise_prob = noise_prob
        self.ctc_vocab_size = ctc_vocab_size
        self.teacher_vocab_size = teacher_vocab_size
        self.teacher_top_k = teacher_top_k

        datasets = ["MLS", "YODAS", "Librispeech", "AMI"]
        g = torch.Generator().manual_seed(42)
        self.records: List[UtteranceRecord] = []
        for i in range(num_samples):
            dur = float(torch.empty(1).uniform_(min_dur_sec, max_dur_sec, generator=g).item())
            num_toks = max(3, int(dur * 3))
            toks = torch.randint(1, ctc_vocab_size, (num_toks,), generator=g).tolist()
            t_toks = (
                torch.randint(1, teacher_vocab_size, (num_toks,), generator=g).tolist()
                if include_distill
                else None
            )
            self.records.append(
                UtteranceRecord(
                    audio_path=None,
                    duration_sec=dur,
                    dataset_name=datasets[i % len(datasets)],
                    token_ids=toks,
                    text=f"sampel uji {i}",
                    teacher_token_ids=t_toks,
                )
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        num_samples = int(rec.duration_sec * self.sample_rate)
        t = torch.linspace(0.0, rec.duration_sec, num_samples)
        # Harmonic synthetic speech-like waveform
        wav = 0.2 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.05 * torch.randn(num_samples)

        if self.robust_pipeline is not None:
            clean_wav, distorted_wav = self.robust_pipeline(wav)
            return {
                "clean_waveform": clean_wav,
                "distorted_waveform": distorted_wav,
                "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
            }

        if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
            wav = add_background_noise(wav)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
        }
        if rec.text is not None:
            item["text"] = rec.text

        if self.include_distill and rec.teacher_token_ids is not None:
            seq_len = len(rec.teacher_token_ids)
            item["teacher_tokens"] = torch.tensor(rec.teacher_token_ids, dtype=torch.long)
            topk_ids = torch.randint(0, self.teacher_vocab_size, (seq_len, self.teacher_top_k))
            raw_logits = torch.randn(seq_len, self.teacher_top_k)
            topk_probs = torch.softmax(raw_logits, dim=-1)
            item["teacher_topk_ids"] = topk_ids
            item["teacher_topk_probs"] = topk_probs

        return item


class BalancedDurationBatchSampler(Sampler[List[int]]):
    """Balanced multi-corpus sampling (p_d ~ H_d^alpha) with dynamic duration-budget batching.

    Matches Section 3.1 (alpha=0.8, max 448s/GPU) and Section 3.3 (alpha=0.9).
    """

    def __init__(
        self,
        records: Sequence[UtteranceRecord],
        max_batch_duration_sec: float = 448.0,
        alpha: float = 0.8,
        num_batches: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.records = records
        self.max_batch_duration_sec = max_batch_duration_sec
        self.alpha = alpha
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

        # Group indices by dataset name and compute total hours per dataset
        self.dataset_indices: Dict[str, List[int]] = {}
        dataset_durations: Dict[str, float] = {}
        for idx, rec in enumerate(records):
            self.dataset_indices.setdefault(rec.dataset_name, []).append(idx)
            dataset_durations[rec.dataset_name] = (
                dataset_durations.get(rec.dataset_name, 0.0) + rec.duration_sec
            )

        self.dataset_names = sorted(self.dataset_indices.keys())
        weights = torch.tensor(
            [max(dataset_durations[name], 1e-6) ** alpha for name in self.dataset_names],
            dtype=torch.float64,
        )
        self.dataset_probs = weights / weights.sum()

        total_dur = sum(r.duration_sec for r in records)
        self.num_batches = num_batches or max(1, math.ceil(total_dur / max_batch_duration_sec / world_size))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        gen = torch.Generator().manual_seed(self.seed + self.epoch * 10007 + self.rank)

        for _ in range(self.num_batches):
            batch: List[int] = []
            cur_dur = 0.0
            while True:
                ds_choice = int(torch.multinomial(self.dataset_probs, 1, generator=gen).item())
                ds_name = self.dataset_names[ds_choice]
                pool = self.dataset_indices[ds_name]
                sample_idx = pool[int(torch.randint(len(pool), (1,), generator=gen).item())]
                rec_dur = self.records[sample_idx].duration_sec

                if batch and (cur_dur + rec_dur > self.max_batch_duration_sec):
                    break
                batch.append(sample_idx)
                cur_dur += rec_dur
                if cur_dur >= self.max_batch_duration_sec:
                    break
            yield batch


class BucketedDurationBatchSampler(Sampler[List[int]]):
    """Length-bucketed dynamic duration batch sampler to minimize padding waste.

    Sorts utterances by duration (with small stochastic jitter), packs consecutive similar-length
    utterances up to `max_batch_duration_sec`, shuffles batch order, and shards across DDP ranks.
    """

    def __init__(
        self,
        records: Sequence[UtteranceRecord],
        max_batch_duration_sec: float = 150.0,
        num_batches: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        length_jitter: float = 0.15,
    ) -> None:
        self.records = records
        self.max_batch_duration_sec = max_batch_duration_sec
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.shuffle = shuffle
        self.length_jitter = length_jitter
        self.epoch = 0

        self._cached_len = num_batches or len(self._build_batches(epoch=0))

    def _build_batches(self, epoch: int) -> List[List[int]]:
        rng = random.Random(self.seed + epoch * 10007)
        indices = list(range(len(self.records)))
        if self.shuffle:
            indices.sort(
                key=lambda idx: self.records[idx].duration_sec * (1.0 + rng.uniform(-self.length_jitter, self.length_jitter))
            )
        else:
            indices.sort(key=lambda idx: self.records[idx].duration_sec)

        batches: List[List[int]] = []
        cur_batch: List[int] = []
        cur_max_dur = 0.0
        for idx in indices:
            dur = self.records[idx].duration_sec
            cand_max = max(cur_max_dur, dur)
            # Budget accounts for padded batch duration: (len + 1) * max_dur_in_batch
            if cur_batch and (len(cur_batch) + 1) * cand_max > self.max_batch_duration_sec:
                batches.append(cur_batch)
                cur_batch = [idx]
                cur_max_dur = dur
            else:
                cur_batch.append(idx)
                cur_max_dur = cand_max
        if cur_batch:
            batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)

        # Shard across DDP ranks evenly
        if self.world_size > 1 and len(batches) >= self.world_size:
            batches = batches[self.rank :: self.world_size]
        return batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self._cached_len

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._build_batches(self.epoch)
        if self._cached_len <= len(batches):
            yield from batches[: self._cached_len]
        else:
            # Repeat with new epoch seed when fixed num_batches > 1 epoch
            yielded = 0
            sub_epoch = self.epoch
            while yielded < self._cached_len:
                for b in batches:
                    yield b
                    yielded += 1
                    if yielded >= self._cached_len:
                        break
                sub_epoch += 1
                batches = self._build_batches(sub_epoch)


def resolve_shard_urls(shard_spec: str) -> List[str]:
    """Expand a shard specification (glob, comma-separated list, or brace pattern) to paths/URLs."""
    spec = shard_spec.strip()
    if "," in spec:
        paths: List[str] = []
        for part in spec.split(","):
            paths.extend(resolve_shard_urls(part))
        return paths

    # Support simple numeric brace expansion e.g. shard-{000000..000099}.tar
    if "{" in spec and ".." in spec and "}" in spec:
        prefix, rest = spec.split("{", 1)
        rng_str, suffix = rest.split("}", 1)
        start_s, end_s = rng_str.split("..", 1)
        width = len(start_s)
        expanded = [f"{prefix}{i:0{width}d}{suffix}" for i in range(int(start_s), int(end_s) + 1)]
        if "://" in spec:
            return expanded
        return [p for p in expanded if os.path.exists(p)]

    if "://" in spec:
        return [spec]
    matched = sorted(glob.glob(spec))
    if matched:
        return matched
    return [spec] if os.path.exists(spec) else []


_STREAM_READ_ERRORS = (
    tarfile.TarError,
    EOFError,
    OSError,
    http.client.HTTPException,
    zlib.error,
    lzma.LZMAError,
)


@contextlib.contextmanager
def _open_tar_stream(uri: str):
    if "://" in uri:
        import urllib.request

        resp = urllib.request.urlopen(uri, timeout=60)
        try:
            with tarfile.open(fileobj=resp, mode="r|*") as tf:
                yield tf
        finally:
            resp.close()
    else:
        with tarfile.open(uri, mode="r|*") as tf:
            yield tf


_AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".opus"}


def _flush_bucketed_batches(
    pool: List[Tuple[float, Dict[str, object]]],
    max_batch_duration_sec: float,
    rng: random.Random,
) -> Iterator[Dict[str, object]]:
    pool.sort(key=lambda x: x[0])
    batches: List[List[Dict[str, object]]] = []
    cur: List[Dict[str, object]] = []
    cur_max = 0.0
    for dur, item in pool:
        cand_max = max(cur_max, dur)
        if cur and (len(cur) + 1) * cand_max > max_batch_duration_sec:
            batches.append(cur)
            cur = [item]
            cur_max = dur
        else:
            cur.append(item)
            cur_max = cand_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    for b in batches:
        yield collate_ctc_batch(b)


def _iter_shuffle_bucketed_batches(
    sample_iter: Iterator[Tuple[float, Dict[str, object]]],
    shuffle_buffer_size: int,
    bucket_pool_size: int,
    max_batch_duration_sec: float,
    rng: random.Random,
    return_raw_items: bool = False,
) -> Iterator[Any]:
    shuffle_buf: List[Tuple[float, Dict[str, object]]] = []
    bucket_pool: List[Tuple[float, Dict[str, object]]] = []

    for sample in sample_iter:
        shuffle_buf.append(sample)
        if len(shuffle_buf) < shuffle_buffer_size:
            continue
        pop_idx = rng.randrange(len(shuffle_buf))
        chosen = shuffle_buf.pop(pop_idx)
        if return_raw_items:
            yield chosen[1]
            continue
        bucket_pool.append(chosen)
        if len(bucket_pool) >= bucket_pool_size:
            yield from _flush_bucketed_batches(bucket_pool, max_batch_duration_sec, rng)
            bucket_pool.clear()

    rng.shuffle(shuffle_buf)
    if return_raw_items:
        for _, item in shuffle_buf:
            yield item
    else:
        bucket_pool.extend(shuffle_buf)
        if bucket_pool:
            yield from _flush_bucketed_batches(bucket_pool, max_batch_duration_sec, rng)


class WebDatasetTarStreamDataset(IterableDataset):
    """Stream WebDataset `.tar` shards into shuffle-buffered, duration-bucketed CTC batches.

    Each sample inside a `.tar` shard shares a key prefix:
      `<key>.wav` (or `.flac`/`.ogg`/`.mp3`) + `<key>.json` (with `duration`, `token_ids` or `text`)
      or `<key>.txt` (when `tokenizer` is supplied).
    Use with `DataLoader(dataset, batch_size=None, num_workers=...)`.
    """

    def __init__(
        self,
        shard_urls: str,
        sample_rate: int = 16000,
        max_batch_duration_sec: float = 150.0,
        min_duration_sec: float = 0.5,
        max_duration_sec: float = 25.0,
        filter_ctc_invalid: bool = True,
        frame_rate_hz: float = 12.5,
        max_ctc_length_ratio: float = 0.75,
        tokenizer: Optional[Any] = None,
        shuffle_buffer_size: int = 1000,
        bucket_pool_size: int = 512,
        noise_prob: float = 0.0,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        infinite: bool = False,
        return_raw_items: bool = False,
        teacher_store: Optional[TeacherTopKStore] = None,
        require_teacher: bool = False,
    ) -> None:
        self.shards = resolve_shard_urls(shard_urls)
        if not self.shards:
            raise FileNotFoundError(f"No tar shards matched: {shard_urls}")
        self.sample_rate = sample_rate
        self.max_batch_duration_sec = max_batch_duration_sec
        self.min_duration_sec = min_duration_sec
        self.max_duration_sec = max_duration_sec
        self.filter_ctc_invalid = filter_ctc_invalid
        self.frame_rate_hz = frame_rate_hz
        self.max_ctc_length_ratio = max_ctc_length_ratio
        self.tokenizer = tokenizer
        self.shuffle_buffer_size = max(1, shuffle_buffer_size)
        self.bucket_pool_size = max(1, bucket_pool_size)
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.infinite = infinite
        self.return_raw_items = return_raw_items
        self.teacher_store = teacher_store
        self.require_teacher = require_teacher
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _iter_shard_samples(self, shard_list: List[str], rng: random.Random) -> Iterator[Tuple[float, Dict[str, object]]]:
        yielded_total = 0
        last_error: Optional[Exception] = None
        last_failed_uri: Optional[str] = None

        for shard_uri in shard_list:
            is_remote = "://" in shard_uri
            max_attempts = 3 if is_remote else 1

            for attempt in range(max_attempts):
                grouped: Dict[str, Dict[str, bytes]] = {}
                yielded_in_shard = 0
                try:
                    with _open_tar_stream(shard_uri) as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            data = fobj.read()
                            name = member.name
                            stem, ext = os.path.splitext(name)
                            ext = ext.lower()
                            bucket = grouped.setdefault(stem, {})
                            bucket[ext] = data

                            # Yield as soon as both audio and metadata/text are present
                            audio_ext = next((e for e in _AUDIO_EXTS if e in bucket), None)
                            meta_ext = ".json" if ".json" in bucket else (".txt" if ".txt" in bucket else None)
                            if audio_ext is not None and meta_ext is not None:
                                sample_files = grouped.pop(stem)
                                try:
                                    parsed = self._parse_sample(
                                        sample_files,
                                        audio_ext,
                                        meta_ext,
                                        rng,
                                        sample_id=os.path.basename(stem),
                                    )
                                except Exception as exc:
                                    warnings.warn(
                                        f"Skipping corrupt sample '{stem}' in shard '{shard_uri}': {exc}",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
                                    continue
                                if parsed is not None:
                                    yielded_in_shard += 1
                                    yielded_total += 1
                                    yield parsed
                    break
                except _STREAM_READ_ERRORS as exc:
                    last_error = exc
                    last_failed_uri = shard_uri
                    # Retry transient remote open/stream errors only before any sample is yielded
                    if is_remote and yielded_in_shard == 0 and attempt + 1 < max_attempts:
                        time.sleep(min(2.0 ** attempt, 5.0))
                        continue
                    warnings.warn(
                        f"Truncated or unreadable tar shard '{shard_uri}' "
                        f"(yielded {yielded_in_shard} sample(s) before error: {exc}); skipping remainder.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break

        if yielded_total == 0 and last_error is not None:
            raise RuntimeError(
                f"Failed to read any valid samples from {len(shard_list)} shard(s); "
                f"last error on '{last_failed_uri}': {last_error}"
            ) from last_error

    def _parse_sample(
        self,
        sample_files: Dict[str, bytes],
        audio_ext: str,
        meta_ext: str,
        rng: random.Random,
        sample_id: Optional[str] = None,
    ) -> Optional[Tuple[float, Dict[str, object]]]:
        meta: Dict[str, Any] = {}
        if meta_ext == ".json":
            meta = json.loads(sample_files[".json"].decode("utf-8"))
        else:
            meta = {"text": sample_files[".txt"].decode("utf-8")}

        utt_id = str(meta.get("id") or sample_id or "")
        teacher_data: Optional[Dict[str, torch.Tensor]] = None
        if self.teacher_store is not None and utt_id:
            teacher_data = self.teacher_store.get(utt_id)
        if self.require_teacher and teacher_data is None:
            if "teacher_token_ids" in meta and "teacher_topk_ids" in meta and "teacher_topk_probs" in meta:
                teacher_data = {
                    "teacher_tokens": torch.tensor(meta["teacher_token_ids"], dtype=torch.long),
                    "teacher_topk_ids": torch.tensor(meta["teacher_topk_ids"], dtype=torch.long),
                    "teacher_topk_probs": torch.tensor(meta["teacher_topk_probs"], dtype=torch.float32),
                }
            else:
                return None

        wav = _load_audio_bytes_mono_16k(sample_files[audio_ext], target_sr=self.sample_rate)
        dur = float(meta.get("duration", wav.shape[0] / float(self.sample_rate)))
        if dur < self.min_duration_sec or dur > self.max_duration_sec:
            return None

        text = meta.get("text")
        if "token_ids" in meta and meta["token_ids"] is not None:
            token_ids = [int(t) for t in meta["token_ids"]]
        elif self.tokenizer is not None and text is not None:
            norm = normalize_indonesian_text(str(text))
            token_ids = self.tokenizer.encode(norm)
            text = norm
        else:
            return None

        if self.filter_ctc_invalid and not is_ctc_length_valid(
            dur,
            token_ids,
            frame_rate_hz=self.frame_rate_hz,
            max_length_ratio=self.max_ctc_length_ratio,
        ):
            return None

        if self.noise_prob > 0.0 and rng.random() < self.noise_prob:
            wav = add_background_noise(wav, snr_range=self.noise_snr_range)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(token_ids, dtype=torch.long),
        }
        if text is not None:
            item["text"] = str(text)
        if teacher_data is not None:
            item.update(teacher_data)
        return dur, item

    def __iter__(self) -> Iterator[Any]:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1

        total_consumers = self.world_size * num_workers
        consumer_idx = self.rank * num_workers + worker_id

        epoch = self.epoch
        while True:
            rng = random.Random(self.seed + epoch * 10007 + consumer_idx)
            shards = list(self.shards)
            rng.shuffle(shards)
            my_shards = shards[consumer_idx::total_consumers]
            if not my_shards:
                my_shards = shards[:1]

            yielded_in_epoch = False
            for batch in _iter_shuffle_bucketed_batches(
                self._iter_shard_samples(my_shards, rng),
                shuffle_buffer_size=self.shuffle_buffer_size,
                bucket_pool_size=self.bucket_pool_size,
                max_batch_duration_sec=self.max_batch_duration_sec,
                rng=rng,
                return_raw_items=self.return_raw_items,
            ):
                yielded_in_epoch = True
                yield batch

            if not self.infinite or not yielded_in_epoch:
                break
            epoch += 1


def collate_ctc_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Collate variable-length waveforms and target CTC token sequences."""
    wavs = [item["waveform"] for item in batch]
    tokens = [item["tokens"] for item in batch]

    wav_lengths = torch.tensor([w.shape[0] for w in wavs], dtype=torch.long)
    max_wav = int(wav_lengths.max().item())
    padded_wavs = torch.zeros((len(wavs), max_wav), dtype=wavs[0].dtype)
    for i, w in enumerate(wavs):
        padded_wavs[i, : w.shape[0]] = w

    target_lengths = torch.tensor([t.shape[0] for t in tokens], dtype=torch.long)
    max_tgt = int(target_lengths.max().item())
    padded_targets = torch.zeros((len(tokens), max_tgt), dtype=torch.long)
    for i, t in enumerate(tokens):
        padded_targets[i, : t.shape[0]] = t

    out: Dict[str, object] = {
        "waveforms": padded_wavs,
        "waveform_lengths": wav_lengths,
        "targets": padded_targets,
        "target_lengths": target_lengths,
    }

    if "text" in batch[0]:
        out["texts"] = [str(item.get("text", "")) for item in batch]

    if "teacher_tokens" in batch[0]:
        t_toks = [item["teacher_tokens"] for item in batch]
        t_lens = torch.tensor([t.shape[0] for t in t_toks], dtype=torch.long)
        max_t_len = int(t_lens.max().item())
        padded_t = torch.zeros((len(t_toks), max_t_len), dtype=torch.long)
        for i, t in enumerate(t_toks):
            padded_t[i, : t.shape[0]] = t
        out["teacher_tokens"] = padded_t
        out["teacher_lengths"] = t_lens

    if "teacher_topk_ids" in batch[0]:
        k = batch[0]["teacher_topk_ids"].shape[-1]
        max_t_len = out["teacher_tokens"].shape[1]
        topk_ids = torch.zeros((len(batch), max_t_len, k), dtype=torch.long)
        topk_probs = torch.zeros((len(batch), max_t_len, k), dtype=torch.float32)
        for i, item in enumerate(batch):
            s = item["teacher_topk_ids"].shape[0]
            topk_ids[i, :s] = item["teacher_topk_ids"]
            topk_probs[i, :s] = item["teacher_topk_probs"]
        out["teacher_topk_ids"] = topk_ids
        out["teacher_topk_probs"] = topk_probs

    return out


def collate_robust_pair_batch(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    """Collate paired clean and distorted waveforms + shared target transcriptions (Stage 3)."""
    clean_wavs = [item["clean_waveform"] for item in batch]
    dist_wavs = [item["distorted_waveform"] for item in batch]
    tokens = [item["tokens"] for item in batch]

    clean_lengths = torch.tensor([w.shape[0] for w in clean_wavs], dtype=torch.long)
    dist_lengths = torch.tensor([w.shape[0] for w in dist_wavs], dtype=torch.long)
    max_clean = int(clean_lengths.max().item())
    max_dist = int(dist_lengths.max().item())

    padded_clean = torch.zeros((len(batch), max_clean), dtype=clean_wavs[0].dtype)
    padded_dist = torch.zeros((len(batch), max_dist), dtype=dist_wavs[0].dtype)
    for i in range(len(batch)):
        padded_clean[i, : clean_wavs[i].shape[0]] = clean_wavs[i]
        padded_dist[i, : dist_wavs[i].shape[0]] = dist_wavs[i]

    target_lengths = torch.tensor([t.shape[0] for t in tokens], dtype=torch.long)
    max_tgt = int(target_lengths.max().item())
    padded_targets = torch.zeros((len(tokens), max_tgt), dtype=torch.long)
    for i, t in enumerate(tokens):
        padded_targets[i, : t.shape[0]] = t

    return {
        "clean_waveforms": padded_clean,
        "clean_lengths": clean_lengths,
        "distorted_waveforms": padded_dist,
        "distorted_lengths": dist_lengths,
        "targets": padded_targets,
        "target_lengths": target_lengths,
    }
