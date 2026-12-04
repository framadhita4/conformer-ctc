"""Unit tests for data samplers, tar shard streaming, and augmentation."""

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


if __name__ == "__main__":
    unittest.main()
