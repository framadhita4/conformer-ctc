"""Unit and integration tests for Granite 5.0 TurboCTC PyTorch implementation."""

import io
import json
import os
import tarfile
import tempfile
import unittest
import warnings
import wave

import numpy as np
import torch
from torch.optim import AdamW

from turboctc.config import BaseTrainConfig, DistillTrainConfig, RobustTrainConfig, TurboCTCConfig
from turboctc.data import BucketedDurationBatchSampler, WebDatasetTarStreamDataset, collate_ctc_batch
from turboctc.features import AcousticFrontend, SpecAugment
from turboctc.model import CausalSelfAttention, ChunkedBlockSelfAttention, GraniteTurboCTC
from turboctc.optim import (
    build_optimizer_and_scheduler,
    partition_parameters_for_adamw,
)
from turboctc.text import compute_cer_wer_breakdown, is_ctc_length_valid, normalize_indonesian_text
from turboctc.train_stage1_base import evaluate_validation, train_stage1
from turboctc.train_stage2_distill import train_stage2
from turboctc.train_stage3_robust import interpolate_state_dicts, train_stage3


class TestTurboCTC(unittest.TestCase):
    def test_architecture_subsampling_and_zero_init(self):
        cfg = TurboCTCConfig(
            hidden_dim=128,
            num_layers=6,
            num_heads=4,
            head_dim=32,
            intermediate_layer_idx=2,
            vocab_size=256,
            attention_block_size=16,
        )
        model = GraniteTurboCTC(cfg)

        # Verify Section 3.1 zero-initialization and encoder._out / encoder.out_mid weight names
        self.assertTrue(torch.all(model.encoder._out.bias == 0.0))
        self.assertTrue(torch.all(model.encoder.out_mid.weight == 0.0))
        self.assertTrue(torch.all(model.encoder.out_mid.bias == 0.0))
        sd_keys = set(model.state_dict().keys())
        self.assertIn("encoder._out.weight", sd_keys)
        self.assertIn("encoder._out.bias", sd_keys)
        self.assertIn("encoder.out_mid.weight", sd_keys)
        self.assertIn("encoder.out_mid.bias", sd_keys)

        # Verify 2x frame stack + 4x Conformer subsampling (50Hz -> 12.5Hz)
        frontend = AcousticFrontend(
            sample_rate=cfg.sample_rate,
            n_mels=cfg.n_mels,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            frame_stack=cfg.frame_stack,
        )
        wavs = torch.randn(2, 16000 * 2)  # 2 seconds -> ~200 frames @100Hz -> 100 @50Hz -> 25 @12.5Hz
        wav_lens = torch.tensor([16000, 32000])
        feats, feat_lens = frontend(wavs, wav_lens)
        self.assertEqual(feats.shape[-1], 320)

        out = model(feats, feature_lengths=feat_lens)
        self.assertEqual(out["logits"].shape[-1], cfg.vocab_size)
        self.assertEqual(out["inter_logits"].shape, out["logits"].shape)
        self.assertTrue((out["output_lengths"] < feat_lens).all())

        # Greedy decoding runs cleanly
        decoded = model.greedy_decode(feats, feature_lengths=feat_lens)
        self.assertEqual(len(decoded), 2)

    def test_padding_invariance_in_chunked_attention(self):
        cfg = TurboCTCConfig(
            hidden_dim=64,
            num_layers=4,
            num_heads=2,
            head_dim=32,
            intermediate_layer_idx=1,
            vocab_size=128,
            attention_block_size=16,
            block_dropout=0.0,
            ffn_hidden_dropout=0.0,
            output_dropout=0.0,
        )
        model = GraniteTurboCTC(cfg).eval()
        x_short = torch.randn(1, 20, 320)
        len_short = torch.tensor([20])

        x_padded = torch.cat([x_short, torch.randn(1, 30, 320)], dim=1)
        with torch.no_grad():
            out_short = model(x_short, len_short)["logits"]
            out_padded = model(x_padded, len_short)["logits"]

        valid_t = int(model(x_short, len_short)["output_lengths"].item())
        self.assertTrue(torch.allclose(out_short[:, :valid_t], out_padded[:, :valid_t], atol=1e-4))

    def test_flash_chunked_attention_mixed_blocks_and_backward(self):
        attn = ChunkedBlockSelfAttention(
            hidden_dim=64, num_heads=2, head_dim=32, block_size=8, dropout=0.0
        )
        # Batch with full blocks, partial block, and completely padded trailing blocks
        x = torch.randn(2, 20, 64, requires_grad=True)
        lengths = torch.tensor([16, 11])
        out = attn(x, lengths=lengths)
        self.assertEqual(out.shape, x.shape)
        # Padded positions must remain zero
        self.assertTrue(torch.all(out[0, 16:] == 0.0))
        self.assertTrue(torch.all(out[1, 11:] == 0.0))
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())

    def test_optimizer_partition_and_onecycle_momentum(self):
        cfg = TurboCTCConfig(
            hidden_dim=64, num_layers=4, num_heads=2, head_dim=32, intermediate_layer_idx=1, vocab_size=128
        )
        model = GraniteTurboCTC(cfg)
        groups = partition_parameters_for_adamw(model)
        self.assertGreater(len(groups["decay"]), 0)
        self.assertGreater(len(groups["no_decay"]), 0)
        self.assertEqual(
            len(groups["decay"]) + len(groups["no_decay"]),
            sum(1 for p in model.parameters() if p.requires_grad),
        )

        optimizer, scheduler = build_optimizer_and_scheduler(
            model, warmup_steps=2, anneal_steps=4
        )
        self.assertIsInstance(optimizer, AdamW)
        optimizer.step()
        scheduler.step()

    def test_spec_augment_identical_static_delta_mask(self):
        sa = SpecAugment(freq_mask_skip_prob=0.0)
        sa.train()
        static = torch.ones(2, 100, 80)
        delta = torch.ones(2, 100, 80) * 2.0
        s_out, d_out = sa(static, delta, torch.tensor([100, 80]))
        self.assertTrue(torch.allclose(s_out * 2.0, d_out))

    def test_all_three_training_stages_smoke(self):
        model_cfg = TurboCTCConfig(
            hidden_dim=64,
            num_layers=4,
            num_heads=2,
            head_dim=32,
            intermediate_layer_idx=1,
            vocab_size=128,
            attention_block_size=16,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            s1_ckpt = train_stage1(
                model_cfg=model_cfg,
                train_cfg=BaseTrainConfig(
                    manifest_path=None,
                    output_dir=os.path.join(tmpdir, "s1"),
                    total_steps=2,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                ),
            )
            self.assertTrue(os.path.exists(s1_ckpt))

            s2_ckpt = train_stage2(
                model_cfg=model_cfg,
                distill_cfg=DistillTrainConfig(
                    stage1_ckpt=s1_ckpt,
                    manifest_path=None,
                    output_dir=os.path.join(tmpdir, "s2"),
                    steps_per_epoch=2,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                    decoder_layers=2,
                    decoder_dim=64,
                    decoder_heads=2,
                    teacher_vocab_size=256,
                    epochs=1,
                ),
            )
            self.assertTrue(os.path.exists(s2_ckpt))

            s3_ckpt = train_stage3(
                model_cfg=model_cfg,
                robust_cfg=RobustTrainConfig(
                    stage2_ckpt=s2_ckpt,
                    manifest_path=None,
                    output_dir=os.path.join(tmpdir, "s3"),
                    total_steps=2,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                    epochs=1,
                ),
            )
            self.assertTrue(os.path.exists(s3_ckpt))

    def test_parameter_interpolation(self):
        t0 = {"w": torch.zeros(4, 4)}
        tr = {"w": torch.ones(4, 4)}
        ti = interpolate_state_dicts(t0, tr, gamma=0.4)
        self.assertTrue(torch.allclose(ti["w"], torch.full((4, 4), 0.4)))

    def test_indonesian_70m_config_and_text_utils(self):
        cfg = TurboCTCConfig.indonesian_80m(vocab_size=2048)
        self.assertEqual(cfg.num_layers, 10)
        self.assertEqual(cfg.hidden_dim, 512)
        self.assertEqual(cfg.num_heads, 8)
        self.assertEqual(cfg.head_dim, 64)
        self.assertEqual(cfg.ff_mult, 2)
        self.assertEqual(cfg.intermediate_layer_idx, 4)
        model = GraniteTurboCTC(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertGreater(n_params, 35_000_000)
        self.assertLess(n_params, 48_000_000)

        norm = normalize_indonesian_text("Halo [MUSIC] Dunia! <UNK> Apa-kabar?")
        self.assertEqual(norm, "halo dunia apa kabar")

        # 1.0s -> floor(12.5) = 12 frames; 10 tokens + 2 adjacent repeats = 12 >= 12 (invalid)
        self.assertFalse(is_ctc_length_valid(1.0, [1, 1, 2, 2, 3, 4, 5, 6, 7, 8]))
        # With 0.75 dataloader margin: 0.75 * 12 = 9.0 max required CTC length
        self.assertFalse(is_ctc_length_valid(1.0, list(range(1, 11)), max_length_ratio=0.75))
        self.assertTrue(is_ctc_length_valid(1.0, list(range(1, 10)), max_length_ratio=0.75))
        self.assertTrue(is_ctc_length_valid(1.0, [1, 2, 3, 4, 5]))

        metrics = compute_cer_wer_breakdown(["saya mau makan"], ["saya mau minum"])
        self.assertAlmostEqual(metrics["wer"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(metrics["wer_sub"], 1.0 / 3.0, places=5)
        self.assertEqual(metrics["wer_del"], 0.0)
        self.assertEqual(metrics["wer_ins"], 0.0)

    def test_moderate_specaugment_and_bucketed_sampler(self):
        sa = SpecAugment(
            freq_mask_max=27,
            freq_mask_num_choices=(2,),
            freq_mask_skip_prob=0.0,
            time_mask_max=100,
            time_mask_width_ratio=0.05,
            time_mask_num_range=(2, 5),
        )
        sa.train()
        static = torch.ones(2, 200, 80)
        delta = torch.ones(2, 200, 80) * 3.0
        s_out, d_out = sa(static, delta, torch.tensor([200, 160]))
        self.assertTrue(torch.allclose(s_out * 3.0, d_out))

        from turboctc.data import UtteranceRecord

        records = [
            UtteranceRecord(audio_path=None, duration_sec=d, dataset_name="id", token_ids=[1, 2, 3])
            for d in [1.0, 10.0, 1.2, 9.8, 1.1, 10.2]
        ]
        sampler = BucketedDurationBatchSampler(records, max_batch_duration_sec=15.0, shuffle=False)
        batches = list(sampler)
        # Short clips (~1s) and long clips (~10s) should be separated into distinct batches
        self.assertGreaterEqual(len(batches), 2)
        for batch in batches:
            durs = [records[i].duration_sec for i in batch]
            self.assertLessEqual(max(durs) - min(durs), 2.0)

    def test_stage1_overfit_gate_and_checkpoint_resume(self):
        model_cfg = TurboCTCConfig(
            hidden_dim=64,
            num_layers=4,
            num_heads=2,
            head_dim=32,
            intermediate_layer_idx=1,
            vocab_size=64,
            attention_block_size=16,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            overfit_cfg = BaseTrainConfig.indonesian_overfit(
                output_dir=os.path.join(tmpdir, "gate2"),
                total_steps=3,
                overfit_steps=3,
                overfit_batch_size=4,
                use_amp=False,
                device="cpu",
                smoke_test=True,
                num_workers=0,
                log_every_steps=1,
            )
            ckpt1 = train_stage1(model_cfg=model_cfg, train_cfg=overfit_cfg)
            self.assertTrue(os.path.exists(ckpt1))
            self.assertTrue(os.path.exists(os.path.join(overfit_cfg.output_dir, "metrics.jsonl")))

            # Test mini run + checkpoint resume
            mini_dir = os.path.join(tmpdir, "gate3")
            mini_cfg = BaseTrainConfig.indonesian_mini_50h(
                output_dir=mini_dir,
                total_steps=2,
                grad_accum_steps=1,
                max_batch_duration_sec=10.0,
                use_amp=False,
                device="cpu",
                smoke_test=True,
                num_workers=0,
                log_every_steps=1,
                save_every_steps=2,
            )
            train_stage1(model_cfg=model_cfg, train_cfg=mini_cfg)
            last_ckpt = torch.load(os.path.join(mini_dir, "last.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(last_ckpt["global_step"], 2)
            self.assertEqual(last_ckpt["epoch"], 1)

            resume_cfg = BaseTrainConfig.indonesian_mini_50h(
                output_dir=mini_dir,
                total_steps=4,
                grad_accum_steps=1,
                max_batch_duration_sec=10.0,
                use_amp=False,
                device="cpu",
                smoke_test=True,
                num_workers=0,
                log_every_steps=1,
                resume_from="auto",
            )
            train_stage1(model_cfg=model_cfg, train_cfg=resume_cfg)
            resumed_ckpt = torch.load(os.path.join(mini_dir, "last.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(resumed_ckpt["global_step"], 4)
            self.assertEqual(resumed_ckpt["epoch"], 2)

    def test_tar_shard_streaming_and_eval_loop(self):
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
                for idx in range(3):
                    meta = json.dumps({"duration": 1.0, "text": f"halo {idx}", "token_ids": [2, 3, 4]}).encode("utf-8")
                    for name, data in [(f"utt_{idx}.wav", wav_bytes), (f"utt_{idx}.json", meta)]:
                        info = tarfile.TarInfo(name=name)
                        info.size = len(data)
                        tf.addfile(info, io.BytesIO(data))

            # Verify streaming dataset produces valid collated batches
            ds = WebDatasetTarStreamDataset(
                shard_urls=shard_path,
                max_batch_duration_sec=5.0,
                min_duration_sec=0.5,
                max_duration_sec=25.0,
                shuffle_buffer_size=2,
                bucket_pool_size=3,
            )
            batches = list(ds)
            self.assertGreaterEqual(len(batches), 1)
            self.assertIn("waveforms", batches[0])
            self.assertIn("targets", batches[0])

            cfg = TurboCTCConfig(
                hidden_dim=64,
                num_layers=4,
                num_heads=2,
                head_dim=32,
                intermediate_layer_idx=1,
                vocab_size=32,
                attention_block_size=16,
            )
            model = GraniteTurboCTC(cfg)
            frontend = AcousticFrontend(
                sample_rate=cfg.sample_rate,
                n_mels=cfg.n_mels,
                n_fft=cfg.n_fft,
                win_length=cfg.win_length,
                hop_length=cfg.hop_length,
                frame_stack=cfg.frame_stack,
            )
            eval_res = evaluate_validation(
                raw_model=model,
                frontend=frontend,
                val_batches=batches,
                device=torch.device("cpu"),
                amp_enabled=False,
                amp_dtype=torch.float32,
                tokenizer=None,
                num_fixed_samples=3,
            )
            self.assertIn("val_blank_ratio", eval_res)
            self.assertIn("cer", eval_res)
            self.assertIn("wer", eval_res)
            self.assertIn("wer_sub", eval_res)
            self.assertEqual(len(eval_res["fixed_samples"]), 3)

    def test_prepare_gigaspeech2_skips_none_audio_and_uses_tsv_fallback(self):
        import sys
        import types
        from unittest import mock

        from turboctc.prepare_gigaspeech2 import (
            _iter_hf_gigaspeech2_id,
            _iter_hf_gigaspeech2_texts,
            filter_and_prepare_records,
            train_tokenizer_from_texts,
        )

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
        from turboctc.prepare_gigaspeech2 import (
            _TsvLookup,
            _build_sqlite_tsv_index,
            _hf_shard_worker,
            filter_and_prepare_records,
            train_tokenizer_from_texts,
        )
        from turboctc.text import IndonesianBPETokenizer

        with tempfile.TemporaryDirectory() as tmpdir:
            # Train a tiny real SentencePiece tokenizer so spawned workers can load model_path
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

            # Create stereo 48kHz WAV bytes to test resampling + mono FLAC conversion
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
            # Add samples that should be dropped
            samples.append({"id": "short", "duration": 0.1, "text": "selamat pagi", "audio_bytes": wav_bytes})
            samples.append({"id": "empty_txt", "duration": 1.0, "text": "[MUSIC]", "audio_bytes": wav_bytes})

            out_dir = os.path.join(tmpdir, "mp_out")
            stats = filter_and_prepare_records(
                samples=samples,
                tokenizer=tokenizer,
                output_dir=out_dir,
                split_name="train",
                max_hours=0.01,  # 36s -> caps at 36 kept samples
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

            # Verify SQLite TSV lookup and _hf_shard_worker pre-filtering
            tsv_path = os.path.join(tmpdir, "refined.tsv")
            with open(tsv_path, "w", encoding="utf-8") as f:
                f.write("seg_match\tselamat pagi indonesia\n")
            db_path = os.path.join(tmpdir, "tsv.sqlite")
            self.assertEqual(_build_sqlite_tsv_index(tsv_path, db_path), 1)
            lookup = _TsvLookup(sqlite_path=db_path)
            self.assertEqual(lookup.lookup("seg_match"), "selamat pagi indonesia")
            self.assertEqual(lookup.lookup("seg_missing"), "")
            lookup.close()

            import queue as queue_mod
            import threading

            q = queue_mod.Queue()
            ev = threading.Event()
            fake_shard = [
                {"audio": None, "wav": {"bytes": b"corrupt", "path": "0/91/seg_missing.wav"}, "__key__": "0/91/seg_missing"},  # skipped before sf.info!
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
            self.assertEqual(done_msgs[0][2], 0)  # skipped_audio == 0 because seg_missing skipped before sf.info
            self.assertEqual(done_msgs[0][3], 1)  # matched_tsv == 1

    def test_hf_shard_uploader_deletes_local_shards_and_slices(self):
        from turboctc.prepare_gigaspeech2 import _HFShardUploader, _parse_hf_slice, filter_and_prepare_records

        self.assertEqual(_parse_hf_slice("1/4"), (1, 4))
        with self.assertRaises(ValueError):
            _parse_hf_slice("4/4")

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
            uploader = _HFShardUploader(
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
            # All uploaded tar shards were deleted locally to preserve disk
            self.assertTrue(any(repo_p.startswith("train_shards/part0/shard-") for _, repo_p in uploaded))
            self.assertTrue(any(repo_p == "train_part0.jsonl" for _, repo_p in uploaded))
            remaining_tars = os.listdir(os.path.join(tmpdir, "train_shards", "part0"))
            self.assertEqual(remaining_tars, [])

    def test_comet_logger_init_and_metrics(self):
        import sys
        import types
        from turboctc.train_stage1_base import _init_loggers, _log_metrics

        created = []

        class _FakeExp:
            def __init__(self, key="exp-key-1", **kwargs):
                self._key = key
                self.kwargs = kwargs
                self.params = {}
                self.metrics = []
                self.ended = False
                created.append(("new", kwargs))

            def get_key(self):
                return self._key

            def log_parameters(self, p):
                self.params.update(p)

            def log_metrics(self, m, step=None):
                self.metrics.append((step, dict(m)))

            def end(self):
                self.ended = True

        class _FakeExistingExp(_FakeExp):
            def __init__(self, previous_experiment, **kwargs):
                super().__init__(key=previous_experiment, **kwargs)
                created[-1] = ("existing", {"previous_experiment": previous_experiment, **kwargs})

        fake_comet = types.ModuleType("comet_ml")
        fake_comet.Experiment = _FakeExp
        fake_comet.ExistingExperiment = _FakeExistingExp

        old_mod = sys.modules.get("comet_ml")
        sys.modules["comet_ml"] = fake_comet
        try:
            model_cfg = TurboCTCConfig(hidden_dim=64, num_layers=2, num_heads=2, head_dim=32)
            train_cfg = BaseTrainConfig(
                use_comet=True,
                comet_project="test-proj",
                comet_workspace="test-ws",
            )
            self.assertFalse(hasattr(train_cfg, "use_wandb"))

            _, exp = _init_loggers(train_cfg, model_cfg, is_main=True)
            self.assertIsNotNone(exp)
            self.assertEqual(train_cfg.comet_experiment_key, "exp-key-1")
            self.assertEqual(created[0][0], "new")
            self.assertEqual(created[0][1]["project_name"], "test-proj")
            self.assertEqual(created[0][1]["workspace"], "test-ws")
            self.assertIn("model/hidden_dim", exp.params)

            with tempfile.TemporaryDirectory() as tmpdir:
                jpath = os.path.join(tmpdir, "metrics.jsonl")
                _log_metrics({"train/ctc_total": 1.25}, 10, jpath, None, exp)
                self.assertEqual(exp.metrics, [(10, {"train/ctc_total": 1.25})])

            _, resumed_exp = _init_loggers(train_cfg, model_cfg, is_main=True)
            self.assertEqual(created[1][0], "existing")
            self.assertEqual(created[1][1]["previous_experiment"], "exp-key-1")
        finally:
            if old_mod is None:
                sys.modules.pop("comet_ml", None)
            else:
                sys.modules["comet_ml"] = old_mod

    def test_causal_self_attention_and_backward(self):
        attn = CausalSelfAttention(
            hidden_dim=64, num_heads=2, head_dim=32, max_pos_len=32, dropout=0.0
        )
        # Test also dynamic RoPE extension beyond max_pos_len=32
        x = torch.randn(2, 40, 64, requires_grad=True)
        lengths = torch.tensor([35, 21])
        out = attn(x, lengths=lengths)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.all(out[0, 35:] == 0.0))
        self.assertTrue(torch.all(out[1, 21:] == 0.0))
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())

    def test_strict_causality_end_to_end_train_and_eval(self):
        torch.manual_seed(42)
        cfg = TurboCTCConfig(
            hidden_dim=64,
            num_layers=6,
            num_heads=2,
            head_dim=32,
            intermediate_layer_idx=2,
            vocab_size=128,
            causal=True,
            block_dropout=0.0,
            ffn_hidden_dropout=0.0,
            output_dropout=0.0,
        )
        model = GraniteTurboCTC(cfg)
        frontend = AcousticFrontend(
            sample_rate=cfg.sample_rate,
            n_mels=cfg.n_mels,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            frame_stack=cfg.frame_stack,
            causal=True,
        )

        # 6 output frames @ 12.5Hz = 24 frames @ 50Hz = 48 frames @ 100Hz = 7680 samples (480 ms)
        prefix_samples = 6 * 8 * cfg.hop_length
        total_samples = 16 * 8 * cfg.hop_length  # 1.28s
        wav_a = torch.randn(1, total_samples)
        wav_b = wav_a.clone()
        wav_b[:, prefix_samples:] = torch.randn(1, total_samples - prefix_samples) * 5.0

        for is_train in (True, False):
            model.train(is_train)
            frontend.train(is_train)
            with torch.no_grad():
                feats_a, len_a = frontend(wav_a)
                feats_b, len_b = frontend(wav_b)
                self.assertTrue(torch.allclose(feats_a[:, :24], feats_b[:, :24], atol=1e-5))

                out_a = model(feats_a, len_a)
                out_b = model(feats_b, len_b)
                self.assertTrue(torch.allclose(out_a["encoder_out"][:, :6], out_b["encoder_out"][:, :6], atol=1e-5))
                self.assertTrue(torch.allclose(out_a["inter_logits"][:, :6], out_b["inter_logits"][:, :6], atol=1e-5))
                self.assertTrue(torch.allclose(out_a["logits"][:, :6], out_b["logits"][:, :6], atol=1e-5))

                # Also verify truncated prefix offline call matches full utterance prefix
                feats_trunc, len_trunc = frontend(wav_a[:, :prefix_samples])
                out_trunc = model(feats_trunc, len_trunc)
                self.assertTrue(torch.allclose(out_trunc["logits"], out_a["logits"][:, :6], atol=1e-5))

    def test_indonesian_presets_stability_and_specaugment_warmup(self):
        mini = BaseTrainConfig.indonesian_mini_50h()
        full = BaseTrainConfig.indonesian_full()
        self.assertLessEqual(mini.max_lr, 2.5e-4)
        self.assertGreaterEqual(mini.warmup_steps, 1500)
        self.assertEqual(mini.warmup_strategy, "linear")
        self.assertGreater(mini.spec_augment_warmup_steps, 0)
        self.assertLessEqual(full.max_lr, 2.5e-4)
        self.assertEqual(full.grad_accum_steps, 6)
        self.assertEqual(full.warmup_steps, 3000)
        self.assertEqual(full.anneal_steps, 97_000)
        self.assertEqual(full.warmup_strategy, "linear")
        self.assertLessEqual(full.grad_clip_norm, 2.0)
        self.assertAlmostEqual(full.ctc_max_length_ratio, 0.75)
        self.assertAlmostEqual(full.blank_collapse_threshold, 0.99)
        self.assertEqual(full.blank_collapse_window, 50)
        self.assertGreater(full.spec_augment_warmup_steps, 0)

        model_cfg = TurboCTCConfig(
            hidden_dim=64,
            num_layers=4,
            num_heads=2,
            head_dim=32,
            intermediate_layer_idx=1,
            vocab_size=64,
            attention_block_size=16,
        )
        # Verify linear warmup + cosine decay schedule reaches peak at warmup_steps
        test_model = GraniteTurboCTC(model_cfg)
        opt, sched = build_optimizer_and_scheduler(
            test_model,
            initial_lr=3e-5,
            max_lr=2.5e-4,
            final_lr=1e-6,
            warmup_steps=4,
            anneal_steps=6,
            warmup_strategy="linear",
            anneal_strategy="cos",
        )
        lrs = [opt.param_groups[0]["lr"]]
        for _ in range(10):
            opt.step()
            sched.step()
            lrs.append(opt.param_groups[0]["lr"])
        self.assertAlmostEqual(lrs[0], 3e-5, places=8)
        self.assertAlmostEqual(lrs[2], 1.4e-4, places=8)
        self.assertAlmostEqual(lrs[4], 2.5e-4, places=8)
        self.assertAlmostEqual(lrs[10], 1e-6, places=8)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = BaseTrainConfig.indonesian_mini_50h(
                output_dir=tmpdir,
                total_steps=3,
                grad_accum_steps=1,
                max_batch_duration_sec=10.0,
                spec_augment_warmup_steps=2,
                use_amp=False,
                device="cpu",
                smoke_test=True,
                num_workers=0,
                log_every_steps=1,
                save_every_steps=10,
                abort_on_blank_collapse_step=None,
            )
            ckpt_path = train_stage1(model_cfg=model_cfg, train_cfg=cfg)
            self.assertTrue(os.path.exists(ckpt_path))
            with open(os.path.join(tmpdir, "metrics.jsonl"), "r", encoding="utf-8") as mf:
                metric_rows = [json.loads(line) for line in mf if line.strip()]
            self.assertTrue(any("train/avg_loss" in row for row in metric_rows))

    def test_tar_shard_stream_handles_truncation_and_corrupt_samples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000
            samples = (np.sin(2 * np.pi * 220.0 * np.arange(sr) / sr) * 0.2 * 32767).astype(np.int16)
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())
            wav_bytes = wav_buf.getvalue()

            def _add_entry(tf: tarfile.TarFile, name: str, data: bytes) -> None:
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))

            # Shard 0: 2 valid samples followed by a truncated 3rd sample member
            shard0 = os.path.join(tmpdir, "shard-000000.tar")
            raw_buf = io.BytesIO()
            with tarfile.open(fileobj=raw_buf, mode="w") as tf:
                for idx in range(3):
                    meta = json.dumps({"duration": 1.0, "text": f"satu {idx}", "token_ids": [2, 3, 4]}).encode("utf-8")
                    _add_entry(tf, f"utt_{idx}.wav", wav_bytes)
                    _add_entry(tf, f"utt_{idx}.json", meta)
            # Truncate inside the 3rd sample payload to trigger ReadError("unexpected end of data")
            with open(shard0, "wb") as f:
                f.write(raw_buf.getvalue()[:-5000])

            # Shard 1: 1 corrupt audio entry + 1 valid sample
            shard1 = os.path.join(tmpdir, "shard-000001.tar")
            with tarfile.open(shard1, "w") as tf:
                _add_entry(tf, "bad_0.wav", b"not-valid-audio-bytes")
                _add_entry(tf, "bad_0.json", json.dumps({"duration": 1.0, "text": "rusak", "token_ids": [2, 3]}).encode("utf-8"))
                _add_entry(tf, "good_1.wav", wav_bytes)
                _add_entry(tf, "good_1.json", json.dumps({"duration": 1.0, "text": "bagus", "token_ids": [5, 6]}).encode("utf-8"))

            ds = WebDatasetTarStreamDataset(
                shard_urls=os.path.join(tmpdir, "shard-*.tar"),
                max_batch_duration_sec=5.0,
                min_duration_sec=0.5,
                max_duration_sec=25.0,
                shuffle_buffer_size=1,
                bucket_pool_size=8,
                return_raw_items=True,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                items = list(ds)
            self.assertEqual(len(items), 3)
            self.assertEqual(sorted(item["text"] for item in items), ["bagus", "satu 0", "satu 1"])
            self.assertTrue(any("Truncated or unreadable tar shard" in str(w.message) for w in caught))
            self.assertTrue(any("Skipping corrupt sample" in str(w.message) for w in caught))

            # If all shards are completely truncated with 0 valid samples, raise clearly
            bad_shard = os.path.join(tmpdir, "bad-only.tar")
            with open(bad_shard, "wb") as f:
                f.write(raw_buf.getvalue()[:700])  # truncated in the very first wav member
            bad_ds = WebDatasetTarStreamDataset(
                shard_urls=bad_shard,
                shuffle_buffer_size=1,
                bucket_pool_size=2,
            )
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                with self.assertRaises(RuntimeError):
                    list(bad_ds)

    def test_stage1_cli_save_every_steps_flag(self):
        import sys
        from unittest import mock
        from turboctc import train_stage1_base

        captured = {}

        def _fake_train_stage1(model_cfg, train_cfg):
            captured["train_cfg"] = train_cfg
            return "ok.pt"

        with mock.patch.object(train_stage1_base, "train_stage1", side_effect=_fake_train_stage1):
            with mock.patch.object(
                sys,
                "argv",
                [
                    "train_stage1_base.py",
                    "--preset",
                    "indonesian_full",
                    "--save_every_steps",
                    "200",
                    "--bucket_pool_size",
                    "768",
                ],
            ):
                train_stage1_base.main()
        self.assertEqual(captured["train_cfg"].save_every_steps, 200)
        self.assertEqual(captured["train_cfg"].bucket_pool_size, 768)
        self.assertEqual(BaseTrainConfig().bucket_pool_size, 512)

    def test_distill_projection_and_loss_numerical_equivalence(self):
        import torch.nn.functional as F
        from turboctc.distill import AuxiliaryAEDDecoder, compute_topk_distillation_loss

        torch.manual_seed(0)
        logits = torch.randn(2, 5, 64)
        topk_ids = torch.randint(0, 64, (2, 5, 4))
        topk_probs = torch.softmax(torch.randn(2, 5, 4), dim=-1)
        lengths = torch.tensor([5, 3])

        loss_fast = compute_topk_distillation_loss(logits, topk_ids, topk_probs, lengths)
        full_lp = torch.gather(F.log_softmax(logits.float(), dim=-1), -1, topk_ids)
        t_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
        kl = (t_probs * (torch.log(t_probs) - full_lp)).sum(dim=-1)
        mask = (torch.arange(5).unsqueeze(0) < lengths.unsqueeze(1)).float()
        loss_ref = (kl * mask).sum() / mask.sum()
        self.assertTrue(torch.allclose(loss_fast, loss_ref, atol=1e-5))

        # Verify mismatched encoder_dim (48) -> decoder_dim (32) -> teacher_hidden_size (96)
        cfg = DistillTrainConfig(
            decoder_layers=2,
            decoder_dim=32,
            decoder_heads=4,
            encoder_dim=48,
            teacher_vocab_size=64,
            teacher_hidden_size=96,
        )
        frozen_w = torch.randn(64, 96)
        dec = AuxiliaryAEDDecoder(cfg, frozen_output_weight=frozen_w, bos_token_id=2, pad_token_id=0)
        self.assertFalse(dec.lm_head.weight.requires_grad)
        self.assertTrue(all(p.requires_grad for p in dec.enc_proj.parameters()))
        self.assertTrue(all(p.requires_grad for p in dec.lm_proj.parameters()))
        enc_out = torch.randn(2, 7, 48)
        enc_lens = torch.tensor([7, 5])
        t_toks = torch.randint(1, 64, (2, 4))
        out_logits = dec(enc_out, enc_lens, t_toks, torch.tensor([4, 3]))
        self.assertEqual(out_logits.shape, (2, 4, 64))

    def test_prepare_distill_teacher_and_stage2_tar_shards_and_resume(self):
        from types import SimpleNamespace
        from turboctc.data import TeacherTopKStore
        from turboctc.prepare_distill_teacher import (
            extract_topk_from_causal_lm,
            iter_utterance_texts_from_shards,
            save_teacher_head,
        )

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

            # Resume for a 2nd epoch
            distill_cfg.epochs = 2
            distill_cfg.resume_from = "auto"
            ckpt_e2 = train_stage2(model_cfg=model_cfg, distill_cfg=distill_cfg)
            resumed_ckpt = torch.load(os.path.join(s2_dir, "last.pt"), map_location="cpu", weights_only=False)
            self.assertGreater(resumed_ckpt["global_step"], step_e1)
            self.assertEqual(resumed_ckpt["epoch"], 2)
            exported = torch.load(ckpt_e2, map_location="cpu", weights_only=False)
            self.assertIn("model_state_dict", exported)
            self.assertNotIn("wrapper_state_dict", exported)

    def test_stage2_cli_indonesian_colab_t4_preset(self):
        import sys
        from unittest import mock
        from turboctc import train_stage2_distill

        captured = {}

        def _fake_train_stage2(model_cfg, distill_cfg, base_cfg):
            captured["model_cfg"] = model_cfg
            captured["distill_cfg"] = distill_cfg
            return "ok_s2.pt"

        with mock.patch.object(train_stage2_distill, "train_stage2", side_effect=_fake_train_stage2):
            with mock.patch.object(
                sys,
                "argv",
                [
                    "train_stage2_distill.py",
                    "--preset",
                    "indonesian_colab_t4",
                    "--teacher_topk_db",
                    "teacher.sqlite",
                    "--teacher_head",
                    "teacher_head.pt",
                    "--grad_accum",
                    "2",
                ],
            ):
                train_stage2_distill.main()
        self.assertEqual(captured["model_cfg"].hidden_dim, 512)
        self.assertEqual(captured["distill_cfg"].teacher_vocab_size, 100_352)
        self.assertEqual(captured["distill_cfg"].teacher_hidden_size, 3072)
        self.assertEqual(captured["distill_cfg"].decoder_dim, 512)
        self.assertEqual(captured["distill_cfg"].max_batch_duration_sec, 120.0)
        self.assertEqual(captured["distill_cfg"].grad_accum_steps, 2)

    def test_prepare_stage2_dataset_filters_and_mixes_gs2_and_common_voice(self):
        import csv
        from turboctc.prepare_stage2_dataset import (
            is_stage2_text_clean,
            iter_common_voice_tsv,
            iter_gigaspeech2_shards,
            prepare_stage2_mixed_dataset,
        )

        # Verify text quality filter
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

            # 1. Mock GigaSpeech 2 shard (1 valid >=2s >=5 words, 1 too short, 1 too few words)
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

            # 2. Mock local Mozilla Common Voice directory (validated.tsv + clips/)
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

            # Verify output shards stream cleanly with WebDatasetTarStreamDataset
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


if __name__ == "__main__":
    unittest.main()
