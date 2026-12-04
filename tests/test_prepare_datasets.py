"""Unit tests for dataset preparation pipelines (Stages 1, 2, 3 & teacher top-K extraction)."""

import csv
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
import unittest
from unittest import mock
import wave

import numpy as np
import torch

from turboctc.config import DistillTrainConfig, RobustTrainConfig, TurboCTCConfig
from turboctc.data import TeacherTopKStore, WebDatasetTarStreamDataset
from turboctc.distillation import train_stage2
from turboctc.finetuning import train_stage3
from turboctc.prepare.distill_teacher import (
    extract_topk_from_causal_lm,
    iter_utterance_texts_from_shards,
    save_teacher_head,
)
from turboctc.prepare.gigaspeech2 import (
    _hf_shard_worker,
    _iter_hf_gigaspeech2_id,
    _iter_hf_gigaspeech2_texts,
    filter_and_prepare_records,
    parse_hf_slice,
    train_tokenizer_from_texts,
)
from turboctc.prepare.io import HFShardUploader, TsvLookup, build_sqlite_tsv_index
from turboctc.prepare.pnc import BatchedPunctuationTruecaser, PncCacheStore, has_pnc_formatting
from turboctc.prepare.sources import (
    is_stage2_text_clean,
    is_yodas_text_clean,
    iter_common_voice_tsv,
    iter_gigaspeech2_shards,
    iter_yodas_hf,
)
from turboctc.prepare.stage2_dataset import prepare_stage2_mixed_dataset
from turboctc.prepare.stage3_dataset import (
    prepare_noise_and_rir_banks,
    prepare_stage3_eval_dataset,
    prepare_stage3_speech_dataset,
    scan_musan_directory,
    scan_slr28_directory,
)
from turboctc.preprocessing import IndonesianBPETokenizer, load_audio_bank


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

    def test_prepare_distill_teacher_and_stage2_tar_shards_and_resume(self):
        class _DummyTokenizer:
            bos_token_id = 1
            pad_token_id = 0
            eos_token_id = 2

            def encode(self, text, add_special_tokens=False):
                return [3 + (ord(ch) % 20) for ch in text.split()[0][:4]] + [4, 5]

        class _DummyCausalLM(torch.nn.Module):
            def __init__(self, vocab_size=32, hidden_size=24):
                super().__init__()
                self.emb = torch.nn.Embedding(vocab_size, hidden_size)
                self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids, attention_mask=None):
                return SimpleNamespace(logits=self.lm_head(self.emb(input_ids)))

        with tempfile.TemporaryDirectory() as tmpdir:
            shard_path = os.path.join(tmpdir, "shard-000000.tar")
            sr = 16000
            samples = (np.sin(2 * np.pi * 220.0 * np.arange(sr) / sr) * 0.2 * 32767).astype(np.int16)
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())
            wav_bytes = wav_buf.getvalue()

            with tarfile.open(shard_path, "w") as tf:
                for idx in range(4):
                    meta = json.dumps(
                        {"id": f"utt_{idx}", "duration": 1.0, "text": f"halo_{idx} dunia", "token_ids": [2, 3, 4]}
                    ).encode("utf-8")
                    for name, data in [(f"utt_{idx}.wav", wav_bytes), (f"utt_{idx}.json", meta)]:
                        info = tarfile.TarInfo(name=name)
                        info.size = len(data)
                        tf.addfile(info, io.BytesIO(data))

            items = list(iter_utterance_texts_from_shards(shard_path))
            self.assertEqual(len(items), 4)

            dummy_lm = _DummyCausalLM(vocab_size=32, hidden_size=24)
            dummy_tok = _DummyTokenizer()
            head_path = os.path.join(tmpdir, "teacher_head.pt")
            db_path = os.path.join(tmpdir, "teacher_topk.sqlite")

            head_meta = save_teacher_head(dummy_lm, dummy_tok, "dummy-granite-3b", head_path)
            self.assertEqual((head_meta["vocab_size"], head_meta["hidden_size"]), (32, 24))

            store = TeacherTopKStore(db_path, read_only=False)
            written_first = extract_topk_from_causal_lm(
                dummy_lm, dummy_tok, items, store, top_k=5, batch_size=2, device=torch.device("cpu")
            )
            self.assertEqual(written_first, 4)
            written_second = extract_topk_from_causal_lm(
                dummy_lm, dummy_tok, items, store, top_k=5, batch_size=2, device=torch.device("cpu")
            )
            self.assertEqual(written_second, 0)
            store.close()

            model_cfg = TurboCTCConfig(
                hidden_dim=48,
                num_layers=4,
                num_heads=2,
                head_dim=24,
                intermediate_layer_idx=1,
                vocab_size=32,
                attention_block_size=16,
            )
            s2_dir = os.path.join(tmpdir, "s2_out")
            distill_cfg = DistillTrainConfig(
                shard_urls=shard_path,
                val_shard_urls=shard_path,
                teacher_topk_path=db_path,
                teacher_head_path=head_path,
                output_dir=s2_dir,
                use_amp=False,
                device="cpu",
                decoder_layers=2,
                decoder_dim=32,
                decoder_heads=4,
                top_k_tokens=5,
                max_batch_duration_sec=2.5,
                grad_accum_steps=1,
                epochs=1,
                eval_every_steps=1,
                save_every_steps=1,
                log_every_steps=1,
            )
            ckpt_e1 = train_stage2(model_cfg=model_cfg, distill_cfg=distill_cfg)
            self.assertTrue(os.path.exists(ckpt_e1))
            last_ckpt = torch.load(os.path.join(s2_dir, "last.pt"), map_location="cpu", weights_only=False)
            step_e1 = last_ckpt["global_step"]
            self.assertGreaterEqual(step_e1, 1)
            self.assertEqual(last_ckpt["epoch"], 1)

            distill_cfg.epochs = 2
            distill_cfg.resume_from = "auto"
            ckpt_e2 = train_stage2(model_cfg=model_cfg, distill_cfg=distill_cfg)
            resumed_ckpt = torch.load(os.path.join(s2_dir, "last.pt"), map_location="cpu", weights_only=False)
            self.assertGreater(resumed_ckpt["global_step"], step_e1)
            self.assertEqual(resumed_ckpt["epoch"], 2)
            exported = torch.load(ckpt_e2, map_location="cpu", weights_only=False)
            self.assertIn("model_state_dict", exported)
            self.assertNotIn("wrapper_state_dict", exported)

    def test_prepare_stage2_dataset_filters_and_mixes_gs2_and_common_voice(self):
        self.assertFalse(is_stage2_text_clean("halo dunia", min_words=5))
        self.assertFalse(is_stage2_text_clean("iya iya iya benar sekali ini", min_words=5))
        self.assertFalse(is_stage2_text_clean("satu satu satu satu satu dua", min_words=5, max_consecutive_repeats=10))
        self.assertTrue(is_stage2_text_clean("saya pergi ke pasar pagi ini", min_words=5))

        class _DummyBPE:
            def encode(self, text: str):
                return [2 + (i % 10) for i, _ in enumerate(text.split())]

        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000

            def _make_wav_bytes(dur_sec: float) -> bytes:
                samples = (np.sin(2 * np.pi * 220.0 * np.arange(int(sr * dur_sec)) / sr) * 0.2 * 32767).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(samples.tobytes())
                return buf.getvalue()

            wav_good = _make_wav_bytes(2.5)
            wav_short = _make_wav_bytes(1.0)

            gs2_shard = os.path.join(tmpdir, "gs2-000000.tar")
            with tarfile.open(gs2_shard, "w") as tf:
                entries = [
                    ("g_good", wav_good, {"id": "0_1", "duration": 2.5, "text": "petugas menurunkan alat berat di lokasi"}),
                    ("g_short", wav_short, {"id": "0_2", "duration": 1.0, "text": "kalimat ini cukup panjang tapi audio pendek"}),
                    ("g_few", wav_good, {"id": "0_3", "duration": 2.5, "text": "terlalu singkat"}),
                ]
                for stem, wav_b, meta in entries:
                    meta_b = json.dumps(meta).encode("utf-8")
                    for fname, blob in ((f"{stem}.wav", wav_b), (f"{stem}.json", meta_b)):
                        info = tarfile.TarInfo(name=fname)
                        info.size = len(blob)
                        tf.addfile(info, io.BytesIO(blob))

            cv_dir = os.path.join(tmpdir, "cv_id")
            clips_dir = os.path.join(cv_dir, "clips")
            os.makedirs(clips_dir, exist_ok=True)
            for fname, blob in [("cv_good.wav", wav_good), ("cv_downvoted.wav", wav_good), ("cv_repeat.wav", wav_good)]:
                with open(os.path.join(clips_dir, fname), "wb") as f:
                    f.write(blob)

            with open(os.path.join(cv_dir, "validated.tsv"), "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(["client_id", "path", "sentence", "up_votes", "down_votes"])
                writer.writerow(["c1", "cv_good.wav", "Saya membaca buku di perpustakaan kota.", "2", "0"])
                writer.writerow(["c2", "cv_downvoted.wav", "Kalimat ini ditolak karena banyak downvote.", "2", "1"])
                writer.writerow(["c3", "cv_repeat.wav", "halo halo halo dunia ini tes", "3", "0"])

            out_dir = os.path.join(tmpdir, "stage2_ready")
            stats = prepare_stage2_mixed_dataset(
                tokenizer=_DummyBPE(),
                output_dir=out_dir,
                gs2_samples=iter_gigaspeech2_shards(gs2_shard),
                cv_samples=iter_common_voice_tsv(cv_dir, min_up_votes=1, max_down_votes=0),
                min_duration_sec=2.0,
                max_duration_sec=20.0,
                min_words=5,
                write_tar_shards=True,
                shard_size_mb=10,
                log_every=100,
            )

            self.assertEqual(stats["kept"], 2)
            self.assertEqual(stats["per_source_kept"]["gigaspeech2_id"], 1)
            self.assertEqual(stats["per_source_kept"]["common_voice_id"], 1)

            manifest_path = os.path.join(out_dir, "stage2_train.jsonl")
            self.assertTrue(os.path.exists(manifest_path))
            with open(manifest_path, "r", encoding="utf-8") as mf:
                rows = [json.loads(line) for line in mf if line.strip()]
            self.assertEqual(len(rows), 2)
            ids = {r["id"] for r in rows}
            self.assertEqual(ids, {"gs2_0_1", "cv_cv_good"})

            ds = WebDatasetTarStreamDataset(
                shard_urls=os.path.join(out_dir, "stage2_shards", "shard-*.tar"),
                max_batch_duration_sec=10.0,
                min_duration_sec=2.0,
                max_duration_sec=20.0,
                shuffle_buffer_size=1,
                bucket_pool_size=4,
            )
            batches = list(ds)
            self.assertEqual(sum(b["waveforms"].shape[0] for b in batches), 2)

    def test_prepare_stage3_musan_and_slr28_banks_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000

            def _write_wav(path: str, samples: np.ndarray) -> None:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                pcm = np.clip(np.round(samples * 32767.0), -32768.0, 32767.0).astype(np.int16)
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())

            musan_dir = os.path.join(tmpdir, "musan")
            t_long = np.arange(int(sr * 2.4)) / sr
            _write_wav(
                os.path.join(musan_dir, "noise", "free-sound", "n1.wav"),
                0.2 * np.sin(2 * np.pi * 150.0 * t_long),
            )
            _write_wav(
                os.path.join(musan_dir, "noise", "sound-bible", "silent.wav"),
                np.zeros(sr, dtype=np.float32),
            )
            _write_wav(
                os.path.join(musan_dir, "music", "m1.wav"),
                0.2 * np.sin(2 * np.pi * 330.0 * np.arange(sr) / sr),
            )

            slr_dir = os.path.join(tmpdir, "RIRS_NOISES")
            rir_wave = np.zeros(int(sr * 0.5), dtype=np.float32)
            rir_wave[0] = 0.8
            rir_wave[400] = 0.3
            _write_wav(os.path.join(slr_dir, "simulated_rirs", "sim1.wav"), rir_wave)
            _write_wav(os.path.join(slr_dir, "real_rirs_isotropic_noises", "air_binaural_1.wav"), rir_wave)
            _write_wav(
                os.path.join(slr_dir, "real_rirs_isotropic_noises", "RVB2014_type1_noise_1.wav"),
                0.15 * np.sin(2 * np.pi * 240.0 * np.arange(sr) / sr),
            )
            _write_wav(
                os.path.join(slr_dir, "pointsource_noises", "pts1.wav"),
                0.15 * np.sin(2 * np.pi * 420.0 * np.arange(sr) / sr),
            )

            musan_items = scan_musan_directory(musan_dir, subsets=("noise",))
            self.assertEqual(len(musan_items), 2)

            rir_items, slr_noise_items = scan_slr28_directory(slr_dir, include_pointsource_noise=True)
            self.assertEqual(len(rir_items), 2)
            self.assertEqual(len(slr_noise_items), 2)

            out_dir = os.path.join(tmpdir, "stage3_banks")
            stats = prepare_noise_and_rir_banks(
                output_dir=out_dir,
                noise_items=musan_items + slr_noise_items,
                rir_items=rir_items,
                min_noise_sec=0.5,
                max_noise_clip_sec=1.0,
                max_chunks_per_noise_file=4,
                max_rir_sec=1.0,
            )

            self.assertEqual(stats["noise_clips_kept"], 4)
            self.assertEqual(stats["noise_dropped"], 1)
            self.assertEqual(stats["rir_clips_kept"], 2)

            noise_pt = load_audio_bank(stats["noise_bank_pt"])
            noise_jsonl = load_audio_bank(stats["noise_manifest"])
            noise_dir = load_audio_bank(os.path.join(out_dir, "noise_clips"))
            self.assertEqual(len(noise_pt), 4)
            self.assertEqual(len(noise_jsonl), 4)
            self.assertEqual(len(noise_dir), 4)
            self.assertEqual(noise_pt[0].dtype, torch.float32)

            rir_pt = load_audio_bank(stats["rir_bank_pt"])
            self.assertEqual(len(rir_pt), 2)
            self.assertAlmostEqual(float(rir_pt[0].abs().max().item()), 1.0, places=3)

    def test_prepare_stage3_speech_eval_and_train_with_banks(self):
        class _DummyBPE:
            def encode(self, text: str):
                return [2 + (i % 10) for i, _ in enumerate(text.split())]

        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000

            def _make_wav_bytes(dur_sec: float, freq: float = 220.0) -> bytes:
                samples = (
                    np.sin(2 * np.pi * freq * np.arange(int(sr * dur_sec)) / sr) * 0.25 * 32767
                ).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(samples.tobytes())
                return buf.getvalue()

            gs2_shard = os.path.join(tmpdir, "gs2-000000.tar")
            with tarfile.open(gs2_shard, "w") as tf:
                entries = [
                    ("u1", _make_wav_bytes(2.0), {"id": "u1", "duration": 2.0, "text": "selamat pagi semua warga"}),
                    ("u2", _make_wav_bytes(2.0), {"id": "u2", "duration": 2.0, "text": "cuaca cerah hari ini"}),
                    ("u_short", _make_wav_bytes(0.2), {"id": "u_short", "duration": 0.2, "text": "pendek"}),
                ]
                for stem, wav_b, meta in entries:
                    meta_b = json.dumps(meta).encode("utf-8")
                    for fname, blob in ((f"{stem}.wav", wav_b), (f"{stem}.json", meta_b)):
                        info = tarfile.TarInfo(name=fname)
                        info.size = len(blob)
                        tf.addfile(info, io.BytesIO(blob))

            noise_raw = os.path.join(tmpdir, "noise_raw", "n.wav")
            rir_raw = os.path.join(tmpdir, "rir_raw", "r.wav")
            os.makedirs(os.path.dirname(noise_raw), exist_ok=True)
            os.makedirs(os.path.dirname(rir_raw), exist_ok=True)
            with open(noise_raw, "wb") as f:
                f.write(_make_wav_bytes(1.5, freq=110.0))
            with open(rir_raw, "wb") as f:
                f.write(_make_wav_bytes(0.5, freq=500.0))

            out_dir = os.path.join(tmpdir, "stage3_out")
            bank_stats = prepare_noise_and_rir_banks(
                output_dir=out_dir,
                noise_items=[(noise_raw, "musan_noise")],
                rir_items=[(rir_raw, "slr28_real_rir")],
            )
            noise_bank = load_audio_bank(bank_stats["noise_bank_pt"])
            rir_bank = load_audio_bank(bank_stats["rir_bank_pt"])

            speech_stats = prepare_stage3_speech_dataset(
                tokenizer=_DummyBPE(),
                output_dir=out_dir,
                gs2_samples=iter_gigaspeech2_shards(gs2_shard),
                sample_prob=1.0,
                write_tar_shards=True,
                shard_size_mb=10,
            )
            self.assertEqual(speech_stats["kept"], 2)

            ds = WebDatasetTarStreamDataset(
                shard_urls=os.path.join(out_dir, "stage3_shards", "shard-*.tar"),
                max_batch_duration_sec=10.0,
                shuffle_buffer_size=1,
                bucket_pool_size=4,
            )
            self.assertEqual(sum(b["waveforms"].shape[0] for b in ds), 2)

            eval_dir_1 = os.path.join(tmpdir, "eval1")
            eval_dir_2 = os.path.join(tmpdir, "eval2")
            for eval_dir in (eval_dir_1, eval_dir_2):
                eval_stats = prepare_stage3_eval_dataset(
                    tokenizer=_DummyBPE(),
                    output_dir=eval_dir,
                    dev_samples=iter_gigaspeech2_shards(gs2_shard),
                    noise_bank=noise_bank,
                    rir_bank=rir_bank,
                    write_tar_shards=False,
                    eval_seed=123,
                )
                self.assertEqual(eval_stats["kept"], 2)

            b1 = list(
                WebDatasetTarStreamDataset(
                    shard_urls=os.path.join(out_dir, "stage3_shards", "shard-*.tar"),
                    shuffle_buffer_size=1,
                    bucket_pool_size=4,
                )
            )
            self.assertGreater(len(b1), 0)
            eval_clip_1 = load_audio_bank(os.path.join(eval_dir_1, "stage3_dev_distorted_clips"))
            eval_clip_2 = load_audio_bank(os.path.join(eval_dir_2, "stage3_dev_distorted_clips"))
            self.assertEqual(len(eval_clip_1), 2)
            self.assertTrue(torch.allclose(eval_clip_1[0], eval_clip_2[0]))

            model_cfg = TurboCTCConfig(
                hidden_dim=64,
                num_layers=4,
                num_heads=2,
                head_dim=32,
                intermediate_layer_idx=1,
                vocab_size=128,
                attention_block_size=16,
            )
            s3_ckpt = train_stage3(
                model_cfg=model_cfg,
                robust_cfg=RobustTrainConfig(
                    manifest_path=None,
                    noise_bank_path=bank_stats["noise_bank_pt"],
                    rir_bank_path=bank_stats["rir_bank_pt"],
                    output_dir=os.path.join(tmpdir, "s3_ckpt"),
                    total_steps=2,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                ),
            )
            self.assertTrue(os.path.exists(s3_ckpt))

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

        # Verify YODAS HF streaming filter & slicing
        class _FakeYodasDS(list):
            column_names = ["id", "utt_id", "audio", "text"]

            def cast_column(self, col, feat):
                return self

        fake_rows = _FakeYodasDS(
            [
                {
                    "id": "0",
                    "utt_id": "yt_0",
                    "audio": {"array": np.ones(16000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "text": "[Musik]",
                },
                {
                    "id": "1",
                    "utt_id": "yt_1",
                    "audio": {"array": np.ones(16000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "text": "selamat pagi semua",
                },
                {
                    "id": "2",
                    "utt_id": "yt_2",
                    "audio": {"array": np.ones(16000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "text": "Selamat pagi, Indonesia!",
                },
            ]
        )
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Audio = lambda sampling_rate=16000, decode=True: ("Audio", sampling_rate, decode)
        fake_datasets.load_dataset = lambda *args, **kwargs: fake_rows

        with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
            all_y = list(iter_yodas_hf(config_names="id000", require_pnc=False))
            self.assertEqual([r["id"] for r in all_y], ["yodas_yt_1", "yodas_yt_2"])
            pnc_only = list(iter_yodas_hf(config_names="id000", require_pnc=True))
            self.assertEqual([r["id"] for r in pnc_only], ["yodas_yt_2"])


if __name__ == "__main__":
    unittest.main()
