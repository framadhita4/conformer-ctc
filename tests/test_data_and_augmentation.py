"""Unit tests for data samplers, tar shard streaming, and augmentation."""

import io
import json
import os
import random
import tarfile
import tempfile
import unittest
import warnings
import wave

import numpy as np
import torch

from turboctc.augmentation import SpecAugment
from turboctc.config import TurboCTCConfig
from turboctc.data import (
    BucketedDurationBatchSampler,
    UtteranceRecord,
    WebDatasetTarStreamDataset,
)
from turboctc.models import GraniteTurboCTC
from turboctc.preprocessing import AcousticFrontend
from turboctc.training import evaluate_validation


class TestDataAndAugmentation(unittest.TestCase):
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

        records = [
            UtteranceRecord(audio_path=None, duration_sec=d, dataset_name="id", token_ids=[1, 2, 3])
            for d in [1.0, 10.0, 1.2, 9.8, 1.1, 10.2]
        ]
        sampler = BucketedDurationBatchSampler(records, max_batch_duration_sec=15.0, shuffle=False)
        batches = list(sampler)
        self.assertGreaterEqual(len(batches), 2)
        for batch in batches:
            durs = [records[i].duration_sec for i in batch]
            self.assertLessEqual(max(durs) - min(durs), 2.0)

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

            shard0 = os.path.join(tmpdir, "shard-000000.tar")
            raw_buf = io.BytesIO()
            with tarfile.open(fileobj=raw_buf, mode="w") as tf:
                for idx in range(3):
                    meta = json.dumps({"duration": 1.0, "text": f"satu {idx}", "token_ids": [2, 3, 4]}).encode("utf-8")
                    _add_entry(tf, f"utt_{idx}.wav", wav_bytes)
                    _add_entry(tf, f"utt_{idx}.json", meta)
            with open(shard0, "wb") as f:
                f.write(raw_buf.getvalue()[:-5000])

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

            bad_shard = os.path.join(tmpdir, "bad-only.tar")
            with open(bad_shard, "wb") as f:
                f.write(raw_buf.getvalue()[:700])
            bad_ds = WebDatasetTarStreamDataset(
                shard_urls=bad_shard,
                shuffle_buffer_size=1,
                bucket_pool_size=2,
            )
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                with self.assertRaises(RuntimeError):
                    list(bad_ds)

    def test_compose_multi_turn_speech_concatenates_with_gaps_and_normalizes(self):
        from turboctc.augmentation.multi_turn import MultiTurnTurn, compose_multi_turn_speech

        sr16 = 16000
        sr8 = 8000
        t1 = np.arange(int(1.0 * sr16), dtype=np.float32) / sr16
        t2 = np.arange(int(1.2 * sr16), dtype=np.float32) / sr16
        t3 = np.arange(int(0.8 * sr8), dtype=np.float32) / sr8

        quiet_wav = (1e-4 * np.sin(2 * np.pi * 220.0 * t1)).astype(np.float32)
        mid_wav = (0.2 * np.sin(2 * np.pi * 330.0 * t2)).astype(np.float32)
        loud_8k_wav = (0.95 * np.sin(2 * np.pi * 440.0 * t3)).astype(np.float32)

        turns = [
            MultiTurnTurn(waveform=quiet_wav, text="Halo dunia!", sample_rate=sr16, source_group="spk_a"),
            MultiTurnTurn(waveform=mid_wav, text="Apa kabar?", sample_rate=sr16, source_group="spk_b"),
            MultiTurnTurn(waveform=loud_8k_wav, text="Baik.", sample_rate=sr8, source_group="spk_c"),
        ]

        res_pnc = compose_multi_turn_speech(
            turns,
            sample_rate=16000,
            gap_sec_range=(0.2, 0.5),
            fade_sec=0.005,
            normalize_rms=True,
            target_rms=0.08,
            max_gain_db=18.0,
            peak_limit=0.99,
            text_mode="pnc",
            rng=random.Random(123),
        )
        self.assertEqual(res_pnc.sample_rate, 16000)
        self.assertEqual(res_pnc.text, "Halo dunia! Apa kabar? Baik.")
        self.assertEqual(len(res_pnc.segments), 3)
        self.assertAlmostEqual(res_pnc.duration, len(res_pnc.waveform) / 16000.0, places=5)
        self.assertLessEqual(float(np.abs(res_pnc.waveform).max()), 0.99 + 1e-6)

        for idx, seg in enumerate(res_pnc.segments):
            self.assertGreater(seg.duration, 0.5)
            if idx > 0:
                prev_end = res_pnc.segments[idx - 1].start + res_pnc.segments[idx - 1].duration
                gap = seg.start - prev_end
                self.assertGreaterEqual(gap, 0.2 - 1e-3)
                self.assertLessEqual(gap, 0.5 + 1e-3)

        # Quiet turn should be amplified (within max_gain_db=18 dB -> ~7.94x)
        seg0_samples = res_pnc.waveform[: int(round(res_pnc.segments[0].duration * 16000))]
        self.assertGreater(float(np.sqrt(np.mean(seg0_samples**2))), float(np.sqrt(np.mean(quiet_wav**2))) * 2.0)

        res_lc = compose_multi_turn_speech(
            turns,
            sample_rate=16000,
            gap_sec_range=(0.15, 0.3),
            text_mode="lowercase",
            rng=random.Random(123),
        )
        self.assertEqual(res_lc.text, "halo dunia apa kabar baik")

    def test_compose_multi_turn_speech_validation_and_edge_cases(self):
        from turboctc.augmentation.multi_turn import MultiTurnTurn, compose_multi_turn_speech

        wav = np.ones(8000, dtype=np.float32) * 0.1
        with self.assertRaises(ValueError):
            compose_multi_turn_speech([])
        with self.assertRaises(ValueError):
            compose_multi_turn_speech([MultiTurnTurn(waveform=wav, text="halo")], gap_sec_range=(-0.1, 0.2))
        with self.assertRaises(ValueError):
            compose_multi_turn_speech([MultiTurnTurn(waveform=wav, text="halo")], gap_sec_range=(0.5, 0.2))
        with self.assertRaises(ValueError):
            compose_multi_turn_speech([MultiTurnTurn(waveform=np.zeros(0, dtype=np.float32), text="halo")])
        with self.assertRaises(ValueError):
            compose_multi_turn_speech([MultiTurnTurn(waveform=wav, text="   ")])

        single = compose_multi_turn_speech(
            [MultiTurnTurn(waveform=torch.from_numpy(wav), text="satu giliran")],
            sample_rate=16000,
        )
        self.assertEqual(len(single.segments), 1)
        self.assertEqual(single.text, "satu giliran")
        self.assertAlmostEqual(single.duration, 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
