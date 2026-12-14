"""Unit tests for Hydra structured configs, YAML composition, and CLI dispatch."""

import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from turboctc.config import (
    BaseTrainConfig,
    DistillTrainConfig,
    RobustTrainConfig,
    TurboCTCConfig,
)
from turboctc.distillation import stage2_distill
from turboctc.hydra_config import compose_hydra_config, is_hydra_argv, to_dataclass
from turboctc.train import run_from_hydra_config
from turboctc.training import stage1_base


class TestHydraConfig(unittest.TestCase):
    def test_compose_stage1_stage2_stage3_and_preserve_tuples(self):
        cfg1 = compose_hydra_config(
            "stage1",
            [
                "model=indonesian_bpe1024",
                "train=indonesian_mini",
                "data@train=lhotse_shar",
                "train.max_batch_duration_sec=180.0",
            ],
        )
        m1 = to_dataclass(cfg1.model, TurboCTCConfig)
        t1 = to_dataclass(cfg1.train, BaseTrainConfig)
        self.assertEqual(m1.vocab_size, 1024)
        self.assertEqual(m1.num_layers, 10)
        self.assertIsInstance(m1.subsampling_layers, tuple)
        self.assertEqual(m1.subsampling_layers, (0, 1))
        self.assertEqual(t1.mode, "mini")
        self.assertEqual(t1.lhotse_shar_dir, "data/lhotse_gs2/shar_150h")
        self.assertEqual(t1.max_batch_duration_sec, 180.0)
        self.assertIsInstance(t1.adamw_betas, tuple)

        cfg_bpe512 = compose_hydra_config("stage1", ["model=indonesian_bpe512"])
        self.assertEqual(to_dataclass(cfg_bpe512.model, TurboCTCConfig).vocab_size, 512)

        cfg_causal = compose_hydra_config(
            "stage1",
            [
                "model=indonesian_bpe1024",
                "model.causal=true",
                "model.causal_chunk_size=6",
                "model.causal_left_context_chunks=4",
            ],
        )
        m_causal = to_dataclass(cfg_causal.model, TurboCTCConfig)
        self.assertTrue(m_causal.causal)
        self.assertEqual(m_causal.causal_chunk_size, 6)
        self.assertEqual(m_causal.causal_left_context_chunks, 4)
        self.assertEqual(m_causal.causal_input_chunk_size, 24)

        # Verify causal YAML presets & root entrypoints
        s1_causal = compose_hydra_config("stage1_causal")
        m_s1_causal = to_dataclass(s1_causal.model, TurboCTCConfig)
        self.assertTrue(m_s1_causal.causal)
        self.assertEqual(m_s1_causal.num_layers, 16)
        self.assertEqual(m_s1_causal.causal_chunk_size, 8)

        s2_causal = compose_hydra_config("stage2_causal")
        m_s2_causal = to_dataclass(s2_causal.model, TurboCTCConfig)
        self.assertTrue(m_s2_causal.causal)
        self.assertEqual(m_s2_causal.num_layers, 10)
        self.assertEqual(m_s2_causal.vocab_size, 2560)

        s3_causal = compose_hydra_config("stage3_causal")
        m_s3_causal = to_dataclass(s3_causal.model, TurboCTCConfig)
        self.assertTrue(m_s3_causal.causal)
        self.assertEqual(m_s3_causal.num_layers, 10)

        cfg_bpe2560 = compose_hydra_config("stage1", ["model=indonesian_bpe2560"])
        self.assertEqual(to_dataclass(cfg_bpe2560.model, TurboCTCConfig).vocab_size, 2560)

        for preset, expected_vocab in (
            ("indonesian_bpe512_causal", 512),
            ("indonesian_bpe1024_causal", 1024),
            ("indonesian_bpe2048_causal", 2048),
            ("indonesian_bpe2560_causal", 2560),
        ):
            c = compose_hydra_config("stage1", [f"model={preset}"])
            m = to_dataclass(c.model, TurboCTCConfig)
            self.assertTrue(m.causal)
            self.assertEqual(m.vocab_size, expected_vocab)
            self.assertEqual(m.causal_chunk_size, 8)

        for preset, expected_layers, expected_ff, expected_inter, expected_causal in (
            ("indonesian_small", 10, 2, 4, False),
            ("indonesian_small_causal", 10, 2, 4, True),
            ("indonesian_100m", 16, 4, 7, False),
            ("indonesian_100m_causal", 16, 4, 7, True),
            ("indonesian_base", 16, 4, 7, False),
            ("indonesian_base_causal", 16, 4, 7, True),
        ):
            c = compose_hydra_config("stage1", [f"model={preset}"])
            m = to_dataclass(c.model, TurboCTCConfig)
            self.assertEqual(m.num_layers, expected_layers)
            self.assertEqual(m.hidden_dim, 512)
            self.assertEqual(m.ff_mult, expected_ff)
            self.assertEqual(m.intermediate_layer_idx, expected_inter)
            self.assertEqual(m.vocab_size, 2560)
            self.assertEqual(m.max_position_embeddings, 512)
            self.assertEqual(m.causal, expected_causal)
            if expected_causal:
                self.assertEqual(m.causal_chunk_size, 8)
                self.assertEqual(m.causal_left_context_chunks, 15)
                self.assertEqual(m.causal_max_rel_pos, 512)

        cfg2 = compose_hydra_config(
            "stage2",
            ["distill=indonesian_colab_t4", "data@distill=lhotse_cuts"],
        )
        d2 = to_dataclass(cfg2.distill, DistillTrainConfig)
        self.assertEqual(d2.teacher_vocab_size, 151_936)
        self.assertEqual(d2.lhotse_cuts_path, "data/lhotse_gs2/proxy_150h_cuts.jsonl.gz")
        self.assertEqual(d2.max_batch_duration_sec, 180.0)
        self.assertEqual(d2.text_mode, "pnc")
        self.assertTrue(d2.numbers_to_words)

        cfg3 = compose_hydra_config("stage3", ["data@robust=lhotse_cuts"])
        r3 = to_dataclass(cfg3.robust, RobustTrainConfig)
        self.assertEqual(r3.lhotse_cuts_path, "data/lhotse_gs2/proxy_150h_cuts.jsonl.gz")
        self.assertIsInstance(r3.speed_factors, tuple)
        self.assertEqual(r3.speed_factors, (0.8, 0.9, 1.0, 1.1, 1.2))

    def test_run_stage1_and_lhotse_prep_via_hydra_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = compose_hydra_config(
                "stage1",
                [
                    "model=indonesian_bpe512",
                    "model.hidden_dim=32",
                    "model.num_layers=4",
                    "model.num_heads=2",
                    "model.head_dim=16",
                    "model.intermediate_layer_idx=1",
                    "model.attention_block_size=16",
                    "train.smoke_test=true",
                    "train.total_steps=2",
                    "train.use_amp=false",
                    "train.device=cpu",
                    f"train.output_dir={os.path.join(tmpdir, 's1_hydra')}",
                ],
            )
            ckpt = run_from_hydra_config(cfg)
            self.assertTrue(os.path.exists(ckpt))

            # Also verify lhotse_prep stage with Hydra
            from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

            wav_path = os.path.join(tmpdir, "utt.wav")
            sf.write(wav_path, np.zeros(16000 * 3, dtype=np.float32), 16000)
            rec = Recording.from_file(wav_path, recording_id="utt_0")
            sup = SupervisionSegment(
                id="utt_0",
                recording_id="utt_0",
                start=0.0,
                duration=3.0,
                text="selamat pagi indonesia raya",
            )
            cuts_path = os.path.join(tmpdir, "cuts.jsonl.gz")
            CutSet.from_cuts([MonoCut(id="utt_0", start=0.0, duration=3.0, channel=0, recording=rec, supervisions=[sup])]).to_file(cuts_path)

            sub_out = os.path.join(tmpdir, "proxy.jsonl.gz")
            prep_cfg = compose_hydra_config(
                "lhotse_prep",
                [
                    "lhotse.action=subset",
                    f"lhotse.cuts_path={cuts_path}",
                    f"lhotse.output_manifest={sub_out}",
                    "lhotse.min_duration_sec=2.0",
                    "lhotse.max_duration_sec=15.0",
                    "lhotse.max_hours=1.0",
                ],
            )
            run_from_hydra_config(prep_cfg)
            self.assertTrue(os.path.exists(sub_out))

    def test_run_lhotse_augment_multi_turn_via_hydra_config(self):
        from lhotse import CutSet, MonoCut, Recording, SupervisionSegment
        from turboctc.hydra_config import LhotsePrepConfig
        from turboctc.prepare.lhotse import export_lhotse_shar

        preset_cfg = compose_hydra_config("lhotse_prep", ["lhotse=augment_multi_turn"])
        preset_dc = to_dataclass(preset_cfg.lhotse, LhotsePrepConfig)
        self.assertEqual(preset_dc.action, "augment-multi-turn")
        self.assertEqual(preset_dc.min_duration_sec, 1.0)
        self.assertEqual(preset_dc.max_duration_sec, 25.0)
        self.assertIsNone(preset_dc.max_hours)
        self.assertEqual(preset_dc.text_mode, "pnc")

        with tempfile.TemporaryDirectory() as tmpdir:
            cuts = []
            for idx, prefix in enumerate(("spkA", "spkB", "spkC")):
                utt_id = f"{prefix}-0"
                wav_path = os.path.join(tmpdir, f"{utt_id}.wav")
                sf.write(wav_path, np.zeros(16000 * 2, dtype=np.float32), 16000)
                rec = Recording.from_file(wav_path, recording_id=utt_id)
                sup = SupervisionSegment(
                    id=utt_id,
                    recording_id=utt_id,
                    start=0.0,
                    duration=2.0,
                    text=f"Halo pembicara {idx}.",
                )
                cuts.append(MonoCut(id=utt_id, start=0.0, duration=2.0, channel=0, recording=rec, supervisions=[sup]))

            shar_in = os.path.join(tmpdir, "shar_in")
            export_lhotse_shar(CutSet.from_cuts(cuts), output_dir=shar_in, audio_format="flac", shard_size=10)

            shar_out = os.path.join(tmpdir, "shar_mt_out")
            mt_cfg = compose_hydra_config(
                "lhotse_prep",
                [
                    "lhotse.action=augment-multi-turn",
                    f"lhotse.shar_dir={shar_in}",
                    f"lhotse.output_dir={shar_out}",
                    "lhotse.min_turns=2",
                    "lhotse.max_turns=2",
                    "lhotse.min_duration_sec=1.0",
                    "lhotse.max_duration_sec=25.0",
                    f"lhotse.max_hours={10.0 / 3600.0}",
                    "lhotse.text_mode=pnc",
                ],
            )
            run_from_hydra_config(mt_cfg)
            self.assertTrue(os.path.exists(shar_out))
            self.assertTrue(any(f.startswith("cuts.") for f in os.listdir(shar_out)))
            self.assertTrue(any(f.startswith("recording.") and f.endswith(".tar") for f in os.listdir(shar_out)))

    def test_run_lhotse_augment_noise_via_hydra_config(self):
        from lhotse import CutSet, MonoCut, Recording, SupervisionSegment
        from turboctc.hydra_config import LhotsePrepConfig
        from turboctc.prepare.lhotse import export_lhotse_shar

        preset_cfg = compose_hydra_config("lhotse_prep", ["lhotse=augment_noise"])
        preset_dc = to_dataclass(preset_cfg.lhotse, LhotsePrepConfig)
        self.assertEqual(preset_dc.action, "augment-noise")
        self.assertEqual(preset_dc.min_duration_sec, 0.5)
        self.assertEqual(preset_dc.max_duration_sec, 25.0)
        self.assertEqual(preset_dc.max_hours, 300.0)
        self.assertEqual(preset_dc.text_mode, "pnc")
        self.assertEqual(preset_dc.musan_subsets, ("noise", "music"))
        self.assertEqual(preset_dc.id_prefix, "ns")

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "u0.wav")
            sf.write(wav_path, np.ones(16000 * 2, dtype=np.float32) * 0.2, 16000)
            rec = Recording.from_file(wav_path, recording_id="u0")
            sup = SupervisionSegment(id="u0", recording_id="u0", start=0.0, duration=2.0, text="Halo dunia.")
            shar_in = os.path.join(tmpdir, "shar_in")
            export_lhotse_shar(
                CutSet.from_cuts([MonoCut(id="u0", start=0.0, duration=2.0, channel=0, recording=rec, supervisions=[sup])]),
                output_dir=shar_in,
                audio_format="flac",
                shard_size=10,
            )

            musan_dir = os.path.join(tmpdir, "musan")
            os.makedirs(os.path.join(musan_dir, "noise"), exist_ok=True)
            os.makedirs(os.path.join(musan_dir, "music"), exist_ok=True)
            sf.write(os.path.join(musan_dir, "noise", "n.wav"), np.ones(16000 * 2, dtype=np.float32) * 0.1, 16000)
            sf.write(os.path.join(musan_dir, "music", "m.wav"), np.ones(16000 * 2, dtype=np.float32) * 0.1, 16000)

            shar_out = os.path.join(tmpdir, "shar_noise_hydra")
            cfg = compose_hydra_config(
                "lhotse_prep",
                [
                    "lhotse=augment_noise",
                    f"lhotse.shar_dir={shar_in}",
                    f"lhotse.output_dir={shar_out}",
                    f"lhotse.musan_dir={musan_dir}",
                    f"lhotse.max_hours={5.0 / 3600.0}",
                ],
            )
            run_from_hydra_config(cfg)
            self.assertTrue(os.path.exists(shar_out))
            self.assertTrue(any(f.startswith("cuts.") for f in os.listdir(shar_out)))
            self.assertTrue(any(f.startswith("recording.") and f.endswith(".tar") for f in os.listdir(shar_out)))

    def test_is_hydra_argv_and_module_dispatch(self):
        self.assertTrue(is_hydra_argv(["model=indonesian_41m", "train.total_steps=5"]))
        self.assertTrue(is_hydra_argv(["--config-name", "stage1"]))
        self.assertFalse(is_hydra_argv(["--preset", "indonesian_full", "--save_every_steps", "200"]))

        captured = {}

        def _fake_train_stage1(model_cfg, train_cfg):
            captured["model_cfg"] = model_cfg
            captured["train_cfg"] = train_cfg
            return "ok_s1.pt"

        with mock.patch.object(stage1_base, "train_stage1", side_effect=_fake_train_stage1):
            with mock.patch.object(
                sys,
                "argv",
                [
                    "stage1_base.py",
                    "model=indonesian_bpe2048",
                    "train=indonesian_mini",
                    "train.max_batch_duration_sec=180.0",
                    "hydra/job_logging=disabled",
                    "hydra/hydra_logging=disabled",
                    "hydra.output_subdir=null",
                ],
            ):
                stage1_base.main()
        self.assertEqual(captured["model_cfg"].vocab_size, 2048)
        self.assertEqual(captured["train_cfg"].max_batch_duration_sec, 180.0)

        captured2 = {}

        def _fake_train_stage2(model_cfg, distill_cfg, base_cfg):
            captured2["distill_cfg"] = distill_cfg
            return "ok_s2.pt"

        with mock.patch.object(stage2_distill, "train_stage2", side_effect=_fake_train_stage2):
            with mock.patch.object(
                sys,
                "argv",
                [
                    "stage2_distill.py",
                    "distill=indonesian_colab_t4",
                    "distill.max_batch_duration_sec=180.0",
                    "hydra/job_logging=disabled",
                    "hydra/hydra_logging=disabled",
                    "hydra.output_subdir=null",
                ],
            ):
                stage2_distill.main()
        self.assertEqual(captured2["distill_cfg"].teacher_vocab_size, 151_936)
        self.assertEqual(captured2["distill_cfg"].max_batch_duration_sec, 180.0)

    def test_hydra_cli_cfg_print(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "turboctc.train",
                "--config-name",
                "stage1",
                "model=indonesian_bpe1024",
                "data@train=lhotse_shar",
                "--cfg",
                "job",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("vocab_size: 1024", proc.stdout)
        self.assertIn("lhotse_shar_dir: data/lhotse_gs2/shar_150h", proc.stdout)

        cfg_pnc = compose_hydra_config("stage1", ["model=indonesian_41m", "data@train=lhotse_shar_pnc"])
        t_pnc = to_dataclass(cfg_pnc.train, BaseTrainConfig)
        self.assertEqual(t_pnc.text_mode, "pnc")
        self.assertTrue(t_pnc.numbers_to_words)
        self.assertEqual(t_pnc.lhotse_shar_dir, "data/shar_pnc/gs2,data/shar_pnc/cv,data/shar_pnc/yodas")


if __name__ == "__main__":
    unittest.main()
