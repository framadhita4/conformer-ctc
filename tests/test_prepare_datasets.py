"""Unit tests for Stage 1 dataset preparation pipelines (GS2, P&C, YODAS, MUSAN)."""

import io
import json
import os
import queue as queue_mod
import sys
import tarfile
import tempfile
import threading
import types
from types import SimpleNamespace
from typing import Tuple
import unittest
from unittest import mock
import wave

import numpy as np
import torch

from turboctc.prepare.audio_banks import scan_musan_directory
from turboctc.prepare.gigaspeech2 import (
    _hf_shard_worker,
    _iter_hf_gigaspeech2_id,
    _iter_hf_gigaspeech2_texts,
    filter_and_prepare_records,
    parse_hf_slice,
    train_tokenizer_from_texts,
)
from turboctc.prepare.io import HFShardUploader, TsvLookup, build_sqlite_tsv_index
from turboctc.prepare.pnc import (
    BatchedPunctuationTruecaser,
    PncCacheStore,
    adjust_trailing_period_bias,
    has_pnc_formatting,
)
from turboctc.prepare.sources import is_yodas_text_clean, iter_hf_asr_dataset, iter_yodas_hf
from turboctc.preprocessing import IndonesianBPETokenizer


class TestPrepareDatasets(unittest.TestCase):
    def test_prepare_gigaspeech2_skips_none_audio_and_uses_tsv_fallback(self):
        class _FakeStreamDataset(list):
            column_names = ["audio"]

            def cast_column(self, col, feat):
                return self

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.sin(2 * np.pi * 220.0 * np.arange(16000) / 16000) * 8000).astype(np.int16).tobytes())
        raw_wav_bytes = wav_buf.getvalue()

        fake_rows = _FakeStreamDataset(
            [
                {"audio": None, "__key__": "seg_none"},
                {"audio": {"array": None, "sampling_rate": 16000, "path": "seg_null.wav"}},
                {"audio": {"bytes": b"not-a-wav", "path": "seg_corrupt.wav"}},
                {"audio": {"array": np.zeros(0, dtype=np.float32), "sampling_rate": 16000, "path": "seg_empty.wav"}},
                {
                    "audio": {
                        "array": np.ones(16000, dtype=np.float32) * 0.1,
                        "sampling_rate": 16000,
                        "path": "audio/seg_001.wav",
                    }
                },
                {
                    "audio": {
                        "bytes": raw_wav_bytes,
                        "path": "tar://audio/seg_002.wav::https://huggingface.co/datasets/speechcolab/gigaspeech2/resolve/main/data/id/train/0.tar.gz",
                    }
                },
            ]
        )

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Audio = lambda sampling_rate=16000, decode=True: ("Audio", sampling_rate, decode)
        fake_datasets.load_dataset = lambda *args, **kwargs: fake_rows

        with tempfile.TemporaryDirectory() as tmpdir:
            tsv_file = os.path.join(tmpdir, "train_refined.tsv")
            with open(tsv_file, "w", encoding="utf-8") as f:
                f.write("seg_001\tSelamat pagi Indonesia\n")
                f.write("seg_002\tApa kabar semua\n")

            fake_hf_hub = types.ModuleType("huggingface_hub")
            fake_hf_hub.hf_hub_download = lambda **kwargs: tsv_file

            with mock.patch.dict(sys.modules, {"datasets": fake_datasets, "huggingface_hub": fake_hf_hub}):
                samples = list(_iter_hf_gigaspeech2_id(split="train"))
                self.assertEqual(len(samples), 2)
                self.assertEqual(samples[0]["id"], "seg_001")
                self.assertEqual(samples[0]["text"], "Selamat pagi Indonesia")
                self.assertAlmostEqual(samples[0]["duration"], 1.0, places=4)
                self.assertEqual(samples[1]["id"], "seg_002")
                self.assertEqual(samples[1]["text"], "Apa kabar semua")
                self.assertIn("audio_bytes", samples[1])

                class _DummyTok:
                    def encode(self, text):
                        return [2, 3, 4]

                stats = filter_and_prepare_records(
                    samples=samples,
                    tokenizer=_DummyTok(),
                    output_dir=os.path.join(tmpdir, "out"),
                    split_name="train",
                    write_tar_shards=True,
                    log_every=1,
                )
                self.assertEqual(stats["kept"], 2)
                self.assertTrue(os.path.exists(os.path.join(tmpdir, "out", "train_shards", "shard-000000.tar")))

                texts = list(_iter_hf_gigaspeech2_texts(split="train", max_samples=2))
                self.assertEqual(texts, ["Selamat pagi Indonesia", "Apa kabar semua"])

            with self.assertRaises(ValueError):
                train_tokenizer_from_texts(["   ", "[MUSIC]"], output_prefix=os.path.join(tmpdir, "tok"))

    def test_prepare_gigaspeech2_multiprocess_and_sqlite_tsv_lookup(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmpdir:
            tok_prefix = os.path.join(tmpdir, "spm_test")
            tok_path = train_tokenizer_from_texts(
                [
                    "selamat pagi indonesia apa kabar semua hari ini",
                    "saya mau makan nasi goreng di jakarta",
                    "terima kasih banyak atas bantuannya",
                ]
                * 50,
                output_prefix=tok_prefix,
                vocab_size=64,
                num_threads=2,
            )
            tokenizer = IndonesianBPETokenizer(tok_path)

            sr_in = 48000
            t = np.arange(sr_in) / sr_in
            mono = (np.sin(2 * np.pi * 220.0 * t) * 0.2).astype(np.float32)
            stereo = np.stack([mono, mono], axis=-1)
            wav_buf = io.BytesIO()
            sf.write(wav_buf, stereo, sr_in, format="WAV")
            wav_bytes = wav_buf.getvalue()

            samples = [
                {
                    "id": f"utt_{i:04d}",
                    "sample_rate": sr_in,
                    "duration": 1.0,
                    "text": "selamat pagi indonesia",
                    "audio_bytes": wav_bytes,
                    "audio_ext": "wav",
                    "channels": 2,
                }
                for i in range(40)
            ]
            samples.append({"id": "short", "duration": 0.1, "text": "selamat pagi", "audio_bytes": wav_bytes})
            samples.append({"id": "empty_txt", "duration": 1.0, "text": "[MUSIC]", "audio_bytes": wav_bytes})

            out_dir = os.path.join(tmpdir, "mp_out")
            stats = filter_and_prepare_records(
                samples=samples,
                tokenizer=tokenizer,
                output_dir=out_dir,
                split_name="train",
                max_hours=0.01,
                write_tar_shards=True,
                log_every=20,
                num_workers=2,
            )
            self.assertEqual(stats["kept"], 36)
            self.assertAlmostEqual(stats["kept_hours"], 0.01, places=3)
            shard_file = os.path.join(out_dir, "train_shards", "shard-000000.tar")
            self.assertTrue(os.path.exists(shard_file))
            with tarfile.open(shard_file, "r") as tf:
                first_flac = next(m for m in tf.getmembers() if m.name.endswith(".flac"))
                flac_bytes = tf.extractfile(first_flac).read()
                info = sf.info(io.BytesIO(flac_bytes))
                self.assertEqual(info.samplerate, 16000)
                self.assertEqual(info.channels, 1)

            tsv_path = os.path.join(tmpdir, "refined.tsv")
            with open(tsv_path, "w", encoding="utf-8") as f:
                f.write("seg_match\tselamat pagi indonesia\n")
            db_path = os.path.join(tmpdir, "tsv.sqlite")
            self.assertEqual(build_sqlite_tsv_index(tsv_path, db_path), 1)
            lookup = TsvLookup(sqlite_path=db_path)
            self.assertEqual(lookup.lookup("seg_match"), "selamat pagi indonesia")
            self.assertEqual(lookup.lookup("seg_missing"), "")
            lookup.close()

            q = queue_mod.Queue()
            ev = threading.Event()
            fake_shard = [
                {"audio": None, "wav": {"bytes": b"corrupt", "path": "0/91/seg_missing.wav"}, "__key__": "0/91/seg_missing"},
                {"audio": None, "wav": {"bytes": wav_bytes, "path": "0/91/seg_match.wav"}, "__key__": "0/91/seg_match"},
            ]
            _hf_shard_worker(
                worker_id=0,
                ds_shard=fake_shard,
                split="train",
                tsv_map=None,
                tsv_sqlite_path=db_path,
                tok_model_path=tok_path,
                min_duration_sec=0.5,
                max_duration_sec=25.0,
                frame_rate_hz=12.5,
                write_tar_shards=True,
                result_queue=q,
                stop_event=ev,
            )
            msgs = []
            while not q.empty():
                msgs.append(q.get_nowait())
            kept_msgs = [m for m in msgs if m[0] == "kept"]
            done_msgs = [m for m in msgs if m[0] == "done"]
            self.assertEqual(len(kept_msgs), 1)
            self.assertEqual(kept_msgs[0][1][0], "0_91_seg_match")
            self.assertEqual(done_msgs[0][2], 0)
            self.assertEqual(done_msgs[0][3], 1)

    def test_hf_shard_uploader_deletes_local_shards_and_slices(self):
        self.assertEqual(parse_hf_slice("1/4"), (1, 4))
        with self.assertRaises(ValueError):
            parse_hf_slice("4/4")

        sr = 16000
        samples = [
            {
                "id": f"utt_{i:04d}",
                "sample_rate": sr,
                "duration": 1.0,
                "text": "selamat pagi indonesia",
                "audio_array": (np.sin(2 * np.pi * 220.0 * np.arange(sr) / sr) * 0.1).astype(np.float32),
            }
            for i in range(6)
        ]

        class _DummyTok:
            def encode(self, text):
                return [2, 3, 4]

        uploaded = []
        with tempfile.TemporaryDirectory() as tmpdir:
            uploader = HFShardUploader(
                repo_id="user/test-ds",
                base_dir=tmpdir,
                delete_after_upload=True,
                max_pending=2,
                upload_fn=lambda local_p, repo_p: uploaded.append((local_p, repo_p)),
            )
            stats = filter_and_prepare_records(
                samples=samples,
                tokenizer=_DummyTok(),
                output_dir=tmpdir,
                split_name="train",
                write_tar_shards=True,
                shard_size_mb=1,
                num_workers=1,
                shard_subdir="train_shards/part0",
                manifest_name="train_part0.jsonl",
                on_shard_closed=uploader.enqueue,
            )
            uploader.close(extra_files=[os.path.join(tmpdir, "train_part0.jsonl")])
            self.assertEqual(stats["kept"], 6)
            self.assertTrue(any(repo_p.startswith("train_shards/part0/shard-") for _, repo_p in uploaded))
            self.assertTrue(any(repo_p == "train_part0.jsonl" for _, repo_p in uploaded))
            remaining_tars = os.listdir(os.path.join(tmpdir, "train_shards", "part0"))
            self.assertEqual(remaining_tars, [])

    def test_scan_musan_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000
            for rel in (
                os.path.join("noise", "free-sound", "n1.wav"),
                os.path.join("music", "m1.wav"),
            ):
                path = os.path.join(tmpdir, "musan", rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(np.zeros(sr, dtype=np.int16).tobytes())

            musan_items = scan_musan_directory(os.path.join(tmpdir, "musan"), subsets=("noise", "music"))
            self.assertEqual(len(musan_items), 2)

    def test_batched_pnc_restorer_cache_and_yodas_hf_stream(self):
        self.assertFalse(has_pnc_formatting("selamat pagi semua"))
        self.assertFalse(has_pnc_formatting("SELAMAT PAGI SEMUA"))
        self.assertTrue(has_pnc_formatting("Selamat pagi semua."))
        self.assertTrue(has_pnc_formatting("selamat pagi, semua."))

        self.assertFalse(is_yodas_text_clean("[Musik]"))
        self.assertFalse(is_yodas_text_clean("halo", min_words=2))
        self.assertFalse(is_yodas_text_clean("你好世界 Selamat"))
        self.assertTrue(is_yodas_text_clean("Selamat pagi, nama saya Budi."))

        # Mock Horizon-Labs id2label token classification model + offset tokenizer
        id2label = {0: "0|lower", 1: "0|Cap", 2: ",|lower", 3: ".|lower", 4: "?|lower"}

        class _FakeTok:
            cls_token_id = 1
            sep_token_id = 2
            pad_token_id = 0

            def __call__(self, texts, return_offsets_mapping=True, add_special_tokens=False):
                all_ids, all_offs = [], []
                for t in texts:
                    ids, offs = [], []
                    pos = 0
                    for w in t.split(" "):
                        # Split words >4 chars into 2 subwords to verify word-end alignment
                        if len(w) > 4:
                            mid = len(w) // 2
                            ids.extend([10 + (len(w) % 5), 20 + (len(w) % 5)])
                            offs.extend([(pos, pos + mid), (pos + mid, pos + len(w))])
                        else:
                            ids.append(30 + (len(w) % 5))
                            offs.append((pos, pos + len(w)))
                        pos += len(w) + 1
                    all_ids.append(ids)
                    all_offs.append(offs)
                return {"input_ids": all_ids, "offset_mapping": all_offs}

        class _FakePncModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    id2label=id2label, cls_token_id=1, sep_token_id=2, pad_token_id=0
                )
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, input_ids, attention_mask=None):
                bsz, seqlen = input_ids.shape
                logits = torch.zeros((bsz, seqlen, len(id2label)), dtype=torch.float32)
                logits[..., 0] = 5.0
                for b in range(bsz):
                    valid_positions = (
                        int(attention_mask[b].sum().item()) if attention_mask is not None else seqlen
                    )
                    # Position 1 is first subword of word 0 -> Cap; last real token before SEP -> '.'
                    if valid_positions > 3:
                        logits[b, 1, 0] = -5.0
                        logits[b, 1, 1] = 10.0  # first word capitalized (if single subword)
                        logits[b, 2, 0] = -5.0
                        logits[b, 2, 1] = 10.0  # or 2nd subword of word 0 capitalized
                        logits[b, valid_positions - 2, 0] = -5.0
                        logits[b, valid_positions - 2, 3] = 10.0  # period at sentence end
                return SimpleNamespace(logits=logits)

        restorer = BatchedPunctuationTruecaser(
            device="cpu",
            dtype="fp32",
            batch_size=2,
            chunk_tokens=6,
            overlap_tokens=2,
            numbers_to_words=True,
            tokenizer=_FakeTok(),
            model=_FakePncModel(),
        )
        out = restorer.restore_batch(
            [
                "selamat pagi tahun 2024",
                "ini kalimat yang sangat panjang untuk menguji chunking overlap tokenisasi",
            ]
        )
        self.assertEqual(out[0], "Selamat pagi tahun dua ribu dua puluh empat.")
        self.assertTrue(out[1].startswith("Ini "))
        self.assertTrue(out[1].endswith("."))

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = PncCacheStore(os.path.join(tmpdir, "pnc_cache.sqlite"))
            first = restorer.restore_with_cache([("u1", "selamat pagi")], cache_store=cache)
            self.assertEqual(first, ["Selamat pagi."])
            self.assertEqual(cache.count(), 1)
            # Subsequent call reads directly from cache even if text differs for same id
            second = restorer.restore_with_cache([("u1", "ignored")], cache_store=cache)
            self.assertEqual(second, ["Selamat pagi."])
            cache.close()

    def test_iter_hf_asr_dataset_generic_columns_and_flags(self):
        class _FakeHFDS(list):
            def __init__(self, rows, cols):
                super().__init__(rows)
                self.column_names = cols
                self.cast_calls = []

            def cast_column(self, col, feat):
                self.cast_calls.append(col)
                return self

        rows_fleurs = _FakeHFDS(
            [
                {
                    "id": 10,
                    "audio": {"array": np.ones(16000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "raw_transcription": "Podcast Startup Indonesia 2026!",
                    "transcription": "podcast startup indonesia 2026",
                },
                {
                    "id": 11,
                    "audio": {"array": np.ones(16000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "raw_transcription": "",
                    "transcription": "   ",
                },
            ],
            cols=["id", "audio", "raw_transcription", "transcription"],
        )
        rows_custom = _FakeHFDS(
            [
                {
                    "segment_id": "seg_a",
                    "speech": {"array": np.ones(8000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "transcript": "Halo Jakarta",
                },
                {
                    "segment_id": "seg_b",
                    "speech": {"array": np.ones(8000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "transcript": "Apa kabar?",
                },
            ],
            cols=["segment_id", "speech", "transcript"],
        )

        load_calls = []

        def _fake_load_dataset(*args, **kwargs):
            load_calls.append((args, kwargs))
            return rows_fleurs if args[0] == "google/fleurs" else rows_custom

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Audio = lambda sampling_rate=16000, decode=True: ("Audio", sampling_rate, decode)
        fake_datasets.load_dataset = _fake_load_dataset

        with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
            fleurs_samples = list(
                iter_hf_asr_dataset(
                    repo_id="google/fleurs",
                    config_name="id_id",
                    split="train",
                    text_column="raw_transcription",
                )
            )
            self.assertEqual(len(fleurs_samples), 1)
            self.assertEqual(fleurs_samples[0]["id"], "fleurs_id_id_10")
            self.assertEqual(fleurs_samples[0]["dataset"], "fleurs_id_id")
            self.assertEqual(fleurs_samples[0]["text"], "Podcast Startup Indonesia 2026!")
            self.assertEqual(load_calls[0][0], ("google/fleurs", "id_id"))
            self.assertEqual(load_calls[0][1], {"split": "train", "streaming": True})

            custom_samples = list(
                iter_hf_asr_dataset(
                    repo_id="SEACrowd/asr_indocsc",
                    config_name=None,
                    split="train",
                    audio_column="speech",
                    dataset_name="indocsc",
                    trust_remote_code=True,
                    streaming=False,
                    hf_slice=(1, 2),
                )
            )
            self.assertEqual(len(custom_samples), 1)
            self.assertEqual(custom_samples[0]["id"], "indocsc_seg_b")
            self.assertEqual(custom_samples[0]["dataset"], "indocsc")
            self.assertEqual(custom_samples[0]["text"], "Apa kabar?")
            self.assertIn("speech", rows_custom.cast_calls)
            self.assertEqual(load_calls[1][0], ("SEACrowd/asr_indocsc",))
            self.assertEqual(
                load_calls[1][1],
                {"split": "train", "streaming": False, "trust_remote_code": True},
            )

    def test_datasets_v4_script_error_fallbacks_for_hf_parquet(self):
        class _FakeParquetDS(list):
            column_names = ["id", "audio", "raw_transcription"]

            def cast_column(self, col, feat):
                return self

        fake_pq_rows = _FakeParquetDS(
            [
                {
                    "id": "fl_1",
                    "audio": {"array": np.ones(8000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "raw_transcription": "Podcast teknologi Jakarta",
                }
            ]
        )

        load_calls = []

        def _fake_load_dataset(*args, **kwargs):
            load_calls.append((args, kwargs))
            if args[0] == "parquet":
                return fake_pq_rows
            raise RuntimeError("Dataset scripts are no longer supported, but found dataset.py")

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Audio = lambda sampling_rate=16000, decode=True: ("Audio", sampling_rate, decode)
        fake_datasets.load_dataset = _fake_load_dataset

        class _FakeHfApi:
            def list_repo_files(self, repo_id, repo_type="dataset", revision="main"):
                if repo_id == "google/fleurs" and revision == "main":
                    return ["parquet-data/id_id/train-00000-of-00001.parquet"]
                return ["README.md", "script.py"]

        fake_hf_hub = types.ModuleType("huggingface_hub")
        fake_hf_hub.HfApi = _FakeHfApi
        fake_hf_hub.hf_hub_url = (
            lambda repo_id, path, repo_type="dataset", revision="main": f"https://hf/{repo_id}/{revision}/{path}"
        )

        with mock.patch.dict(sys.modules, {"datasets": fake_datasets, "huggingface_hub": fake_hf_hub}):
            fleurs_samples = list(
                iter_hf_asr_dataset(
                    repo_id="google/fleurs",
                    config_name="id_id",
                    split="train",
                    text_column="raw_transcription",
                )
            )
            self.assertEqual([s["id"] for s in fleurs_samples], ["fleurs_id_id_fl_1"])
            self.assertEqual(load_calls[-1][0], ("parquet",))

            with self.assertRaisesRegex(RuntimeError, "datasets<4.0.0"):
                list(iter_hf_asr_dataset(repo_id="SEACrowd/indspeech_news_lvcsr", split="train"))

    def test_yodas_owsmv4_indonesian_lockstep_and_ark_slicing(self):
        import numpy as np
        from turboctc.preprocessing.audio import array_to_16k_flac

        def _make_kaldi_audio_record(utt_id: str, flac_bytes: bytes) -> Tuple[bytes, int]:
            prefix = f"{utt_id} ".encode("utf-8")
            len_bytes = (len(flac_bytes).bit_length() + 7) // 8 or 1
            header = b"AUDIO" + bytes([len_bytes]) + len(flac_bytes).to_bytes(len_bytes, "little")
            return prefix + header + flac_bytes, len(prefix)

        with tempfile.TemporaryDirectory() as tmpdir:
            ark_path = os.path.join(tmpdir, "data_wav.ark")
            wav_scp_path = os.path.join(tmpdir, "wav.scp")
            text_path = os.path.join(tmpdir, "text")

            flac_2s = array_to_16k_flac(np.full(32000, 0.05, dtype=np.float32), 16000)
            flac_28s = array_to_16k_flac(np.full(28 * 16000, 0.05, dtype=np.float32), 16000)

            entries = [
                (
                    "aaa_000000000_000002000_ind_asr",
                    "<ind><asr><0.00> Selamat pagi, podcast!<2.00>",
                    flac_2s,
                ),
                (
                    "bbb_000000000_000002000_vie_asr",
                    "<vie><asr><0.00> xin chao cac ban<2.00>",
                    flac_2s,
                ),
                (
                    "ccc_000000000_000002000_ind_asr",
                    "<ind><asr><0.00> [Musik]<2.00>",
                    flac_2s,
                ),
                (
                    "ddd_000000000_000028000_ind_asr",
                    (
                        "<ind><asr><0.00> halo dunia baru satu<14.00>"
                        "<14.10> kabar baik hari ini<22.00>"
                        "<22.10> selamat sore semua<28.00>"
                    ),
                    flac_28s,
                ),
            ]

            wav_lines = []
            text_lines = []
            cursor = 0
            with open(ark_path, "wb") as af:
                for uid, txt_body, flac_bytes in entries:
                    rec_bytes, uid_len = _make_kaldi_audio_record(uid, flac_bytes)
                    af.write(rec_bytes)
                    wav_lines.append(f"{uid} dump/raw/org/yodas0.00/data/format.1/data_wav.ark:{cursor + uid_len}")
                    text_lines.append(f"{uid} {txt_body}")
                    cursor += len(rec_bytes)

            with open(wav_scp_path, "w", encoding="utf-8") as wf:
                wf.write("\n".join(wav_lines) + "\n")
            with open(text_path, "w", encoding="utf-8") as tf:
                tf.write("\n".join(text_lines) + "\n")

            path_map = {
                "dump/raw/yodas0.10/wav.scp": wav_scp_path,
                "dump/raw/yodas0.10/text": text_path,
                "dump/raw/org/yodas0.00/data/format.1/data_wav.ark": ark_path,
            }
            fake_hf_hub = types.ModuleType("huggingface_hub")
            fake_hf_hub.hf_hub_url = lambda repo_id, path, repo_type="dataset", revision="main": path_map[path]

            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_hub}):
                samples = list(iter_yodas_hf(config_names="id", subset="yodas0.10", max_segment_sec=25.0))
                self.assertEqual(
                    [s["id"] for s in samples],
                    [
                        "yodas_owsmv4_aaa_000000000_000002000_ind_asr",
                        "yodas_owsmv4_ddd_000000000_000028000_ind_asr_00",
                        "yodas_owsmv4_ddd_000000000_000028000_ind_asr_01",
                    ],
                )
                self.assertEqual(samples[0]["dataset"], "yodas_owsmv4_id")
                self.assertEqual(samples[0]["audio_ext"], "flac")
                self.assertAlmostEqual(samples[0]["duration"], 2.0, places=2)
                self.assertAlmostEqual(samples[1]["duration"], 22.0, places=2)
                self.assertAlmostEqual(samples[2]["duration"], 5.9, places=2)

                pnc_samples = list(
                    iter_yodas_hf(config_names="id", subset="yodas0.10", require_pnc=True, max_segment_sec=25.0)
                )
                self.assertEqual([s["id"] for s in pnc_samples], ["yodas_owsmv4_aaa_000000000_000002000_ind_asr"])

                s0 = list(iter_yodas_hf(config_names="id", hf_slice=(0, 2), max_segment_sec=25.0))
                s1 = list(iter_yodas_hf(config_names="id", hf_slice=(1, 2), max_segment_sec=25.0))
                self.assertEqual([s["id"] for s in s0], [samples[0]["id"], samples[2]["id"]])
                self.assertEqual([s["id"] for s in s1], [samples[1]["id"]])

                resumed_it = iter_yodas_hf(config_names="id", max_segment_sec=25.0)
                resumed_it.skip_initial(2)
                self.assertEqual([s["id"] for s in resumed_it], [samples[2]["id"]])

    def test_open_tar_stream_resumes_http_range_on_mid_stream_drop(self):
        import http.client
        import io
        import tarfile
        import urllib.request
        from turboctc.data.streaming import open_tar_stream

        tar_buf = io.BytesIO()
        payload = b"hello-resumable-tar-stream-" * 200
        with tarfile.open(fileobj=tar_buf, mode="w") as tf:
            info = tarfile.TarInfo("sample.txt")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        full_bytes = tar_buf.getvalue()
        split_at = len(full_bytes) // 2
        seen_ranges = []

        class _FakeHTTPResp:
            def __init__(self, data, total_len, status=200, raise_incomplete=False):
                self._buf = io.BytesIO(data)
                self.headers = {"Content-Length": str(total_len)}
                self.status = status
                self._raise_incomplete = raise_incomplete

            def read(self, size=-1):
                chunk = self._buf.read(size)
                if not chunk and self._raise_incomplete:
                    self._raise_incomplete = False
                    raise http.client.IncompleteRead(b"")
                return chunk

            def close(self):
                self._buf.close()

        def _fake_urlopen(req, timeout=60):
            range_hdr = req.headers.get("Range")
            seen_ranges.append(range_hdr)
            if range_hdr is None:
                return _FakeHTTPResp(full_bytes[:split_at], len(full_bytes), status=200, raise_incomplete=True)
            offset = int(range_hdr.split("=")[1].rstrip("-"))
            return _FakeHTTPResp(full_bytes[offset:], len(full_bytes), status=206)

        with mock.patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
            with open_tar_stream("https://example.com/shard.tar") as tf:
                members = [(m.name, tf.extractfile(m).read()) for m in tf if m.isfile()]

        self.assertEqual(seen_ranges, [None, f"bytes={split_at}-"])
        self.assertEqual(members, [("sample.txt", payload)])

    def test_fetch_byte_range_resumes_http_partial_and_retries(self):
        import http.client
        import urllib.request
        from turboctc.data.streaming import fetch_byte_range

        payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
        seen_ranges = []

        class _FakeRangeResp:
            def __init__(self, chunk, total_expected, raise_partial=b""):
                self._data = chunk
                self._pos = 0
                self._raise_partial = raise_partial
                self.status = 206
                self.headers = {"Content-Length": str(total_expected)}

            def read(self, size=-1):
                if self._raise_partial:
                    part = self._raise_partial
                    self._raise_partial = b""
                    raise http.client.IncompleteRead(part)
                if self._pos >= len(self._data):
                    return b""
                end = len(self._data) if size < 0 else self._pos + size
                out = self._data[self._pos : end]
                self._pos = end
                return out

            def close(self):
                pass

        def _fake_urlopen(req, timeout=60):
            range_hdr = req.headers["Range"]
            seen_ranges.append(range_hdr)
            bounds = range_hdr.split("=", 1)[1]
            s_str, e_str = bounds.split("-", 1)
            s_i, e_i = int(s_str), int(e_str)
            if len(seen_ranges) == 1:
                return _FakeRangeResp(b"", e_i - s_i + 1, raise_partial=payload[s_i : s_i + 6])
            return _FakeRangeResp(payload[s_i : e_i + 1], e_i - s_i + 1)

        with mock.patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen), \
             mock.patch("turboctc.data.streaming.time.sleep"):
            got = fetch_byte_range("https://example.com/data_wav.ark", 4, 19)

        self.assertEqual(got, payload[4:20])
        self.assertEqual(seen_ranges, ["bytes=4-19", "bytes=10-19"])

    def test_adjust_trailing_period_bias(self):
        # Dangling function words are stripped when strip_incomplete_trailing_period=True
        txt, reason = adjust_trailing_period_bias(
            "Saya pergi ke pasar dan.",
            utt_id="gs2_1",
            strip_incomplete_trailing_period=True,
        )
        self.assertEqual(txt, "Saya pergi ke pasar dan")
        self.assertEqual(reason, "incomplete")

        # Abbreviations, initials, and ellipses are preserved even at prob=1.0
        for preserved in ("Hadir Budi, dll.", "Nama lengkapnya Dr. A.", "Tunggu sebentar..."):
            out, r = adjust_trailing_period_bias(
                preserved,
                utt_id="gs2_abbr",
                strip_trailing_period_prob=1.0,
                strip_incomplete_trailing_period=True,
            )
            self.assertEqual(out, preserved)
            self.assertEqual(r, "unchanged")

        # Non-period endings stay untouched
        out_q, r_q = adjust_trailing_period_bias(
            "Apa kabar?",
            utt_id="gs2_q",
            strip_trailing_period_prob=1.0,
            strip_incomplete_trailing_period=True,
        )
        self.assertEqual(out_q, "Apa kabar?")
        self.assertEqual(r_q, "unchanged")

        # Deterministic probabilistic stripping hits approximate target ratio
        stripped_a = [
            adjust_trailing_period_bias(
                f"Ini kalimat lengkap nomor {i}.",
                utt_id=f"gs2_{i}",
                strip_trailing_period_prob=0.4,
                seed=123,
            )
            for i in range(500)
        ]
        stripped_b = [
            adjust_trailing_period_bias(
                f"Ini kalimat lengkap nomor {i}.",
                utt_id=f"gs2_{i}",
                strip_trailing_period_prob=0.4,
                seed=123,
            )
            for i in range(500)
        ]
        self.assertEqual(stripped_a, stripped_b)
        drop_rate = sum(1 for _, r in stripped_a if r == "prob") / 500.0
        self.assertGreater(drop_rate, 0.25)
        self.assertLess(drop_rate, 0.55)

        with self.assertRaises(ValueError):
            adjust_trailing_period_bias("Halo dunia.", strip_trailing_period_prob=1.5)


if __name__ == "__main__":
    unittest.main()
