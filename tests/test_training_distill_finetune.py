"""Unit and integration tests for Stage 1 training, Stage 2 distillation, and Stage 3 fine-tuning."""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from turboctc.config import BaseTrainConfig, DistillTrainConfig, RobustTrainConfig, TurboCTCConfig
from turboctc.distillation import (
    AuxiliaryAEDDecoder,
    compute_topk_distillation_loss,
    stage2_distill,
    train_stage2,
)
from turboctc.finetuning import interpolate_state_dicts, train_stage3
from turboctc.models import GraniteTurboCTC
from turboctc.training import (
    MuonP,
    build_optimizer_and_scheduler,
    create_fabric,
    init_loggers,
    log_metrics,
    partition_parameters_for_adamw,
    partition_parameters_for_muonp,
    polar_express,
    resolve_fabric_precision,
    stage1_base,
    train_stage1,
)


class TestTrainingDistillFinetune(unittest.TestCase):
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

        # Default optimizer: MuonP (PolarExpress + hybrid AdamW)
        muon_groups = partition_parameters_for_muonp(model)
        self.assertGreater(len(muon_groups["muon"]), 0)
        self.assertGreater(len(muon_groups["adamw_decay"]), 0)
        self.assertGreater(len(muon_groups["adamw_no_decay"]), 0)
        self.assertEqual(
            len(muon_groups["muon"]) + len(muon_groups["adamw_decay"]) + len(muon_groups["adamw_no_decay"]),
            sum(1 for p in model.parameters() if p.requires_grad),
        )
        # Heads, embeddings, and 3D depthwise conv must stay in AdamW, not MuonP
        muon_ids = {id(p) for p in muon_groups["muon"]}
        self.assertNotIn(id(model.encoder.input_linear.weight), muon_ids)
        self.assertNotIn(id(model.encoder.out.weight), muon_ids)
        self.assertNotIn(id(model.encoder.out_mid.weight), muon_ids)
        self.assertNotIn(id(model.encoder.layers[0].self_attn.rel_pos_emb.weight), muon_ids)
        self.assertNotIn(id(model.encoder.layers[0].conv.depthwise_conv.weight), muon_ids)
        self.assertIn(id(model.encoder.layers[0].feed_forward1.linear1.weight), muon_ids)
        self.assertIn(id(model.encoder.layers[0].conv.pointwise_lin1.weight), muon_ids)

        # PolarExpress orthogonalization check: singular values close to 1
        g = torch.randn(16, 8)
        orth = polar_express(g, steps=8)
        self.assertEqual(orth.shape, g.shape)
        svals = torch.linalg.svdvals(orth)
        self.assertTrue(torch.allclose(svals, torch.ones_like(svals), atol=1e-2))

        muon_opt, muon_sched = build_optimizer_and_scheduler(
            model, warmup_steps=2, anneal_steps=4, optimizer_type="muonp"
        )
        self.assertIsInstance(muon_opt, MuonP)
        feats = torch.randn(2, 16, 320)
        loss = model(feats)["logits"].pow(2).mean()
        loss.backward()
        muon_opt.step()
        muon_sched.step()
        muon_opt.zero_grad(set_to_none=True)

        # Fallback AdamW option
        optimizer, scheduler = build_optimizer_and_scheduler(
            model, warmup_steps=2, anneal_steps=4, optimizer_type="adamw"
        )
        self.assertIsInstance(optimizer, AdamW)
        optimizer.step()
        scheduler.step()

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

    def test_comet_logger_init_and_metrics(self):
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

            _, exp = init_loggers(train_cfg, model_cfg, is_main=True)
            self.assertIsNotNone(exp)
            self.assertEqual(train_cfg.comet_experiment_key, "exp-key-1")
            self.assertEqual(created[0][0], "new")
            self.assertEqual(created[0][1]["project_name"], "test-proj")
            self.assertEqual(created[0][1]["workspace"], "test-ws")
            self.assertIn("model/hidden_dim", exp.params)

            with tempfile.TemporaryDirectory() as tmpdir:
                jpath = os.path.join(tmpdir, "metrics.jsonl")
                log_metrics({"train/ctc_total": 1.25}, 10, jpath, None, exp)
                self.assertEqual(exp.metrics, [(10, {"train/ctc_total": 1.25})])

            _, resumed_exp = init_loggers(train_cfg, model_cfg, is_main=True)
            self.assertEqual(created[1][0], "existing")
            self.assertEqual(created[1][1]["previous_experiment"], "exp-key-1")
        finally:
            if old_mod is None:
                sys.modules.pop("comet_ml", None)
            else:
                sys.modules["comet_ml"] = old_mod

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

    def test_stage1_cli_save_every_steps_flag(self):
        captured = {}

        def _fake_train_stage1(model_cfg, train_cfg):
            captured["train_cfg"] = train_cfg
            return "ok.pt"

        with mock.patch.object(stage1_base, "train_stage1", side_effect=_fake_train_stage1):
            with mock.patch.object(
                sys,
                "argv",
                [
                    "stage1_base.py",
                    "--preset",
                    "indonesian_full",
                    "--save_every_steps",
                    "200",
                    "--bucket_pool_size",
                    "768",
                ],
            ):
                stage1_base.main()
        self.assertEqual(captured["train_cfg"].save_every_steps, 200)
        self.assertEqual(captured["train_cfg"].bucket_pool_size, 768)
        self.assertEqual(BaseTrainConfig().bucket_pool_size, 512)

    def test_distill_projection_and_loss_numerical_equivalence(self):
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

    def test_stage2_cli_indonesian_colab_t4_preset(self):
        captured = {}

        def _fake_train_stage2(model_cfg, distill_cfg, base_cfg):
            captured["model_cfg"] = model_cfg
            captured["distill_cfg"] = distill_cfg
            return "ok_s2.pt"

        with mock.patch.object(stage2_distill, "train_stage2", side_effect=_fake_train_stage2):
            with mock.patch.object(
                sys,
                "argv",
                [
                    "stage2_distill.py",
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
                stage2_distill.main()
        self.assertEqual(captured["model_cfg"].hidden_dim, 512)
        self.assertEqual(captured["distill_cfg"].teacher_vocab_size, 151_936)
        self.assertEqual(captured["distill_cfg"].teacher_hidden_size, 2048)
        self.assertEqual(captured["distill_cfg"].decoder_dim, 512)
        self.assertEqual(captured["distill_cfg"].max_batch_duration_sec, 240.0)
        self.assertEqual(captured["distill_cfg"].epochs, 3)
        self.assertEqual(captured["distill_cfg"].grad_accum_steps, 2)
        self.assertEqual(captured["distill_cfg"].text_mode, "pnc")
        self.assertTrue(captured["distill_cfg"].numbers_to_words)

    def test_fabric_precision_resolution_and_grad_accum_resume(self):
        self.assertEqual(resolve_fabric_precision("cpu", True, "fp16"), "32-true")
        self.assertEqual(resolve_fabric_precision(None, False, "fp16"), "32-true")
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_fabric_precision("cuda", True, "fp16"), "16-mixed")
            self.assertEqual(resolve_fabric_precision("cuda", True, "bf16"), "bf16-mixed")
            self.assertEqual(resolve_fabric_precision("cuda", True, "fp32"), "32-true")
            with mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)):
                self.assertEqual(resolve_fabric_precision("cuda", True, "auto"), "bf16-mixed")
            with mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)):
                self.assertEqual(resolve_fabric_precision("cuda", True, "auto"), "16-mixed")

        fabric = create_fabric(device_arg="cpu", use_amp=False, amp_dtype="fp32", strategy="auto")
        self.assertEqual(fabric.strategy.precision.precision, "32-true")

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
            s1_dir = os.path.join(tmpdir, "s1_accum")
            train_stage1(
                model_cfg=model_cfg,
                train_cfg=BaseTrainConfig(
                    output_dir=s1_dir,
                    total_steps=2,
                    grad_accum_steps=2,
                    max_batch_duration_sec=10.0,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                    log_every_steps=1,
                    save_every_steps=2,
                ),
            )
            ckpt1 = torch.load(os.path.join(s1_dir, "last.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(ckpt1["global_step"], 2)
            self.assertIn("sampler_state_dict", ckpt1)
            self.assertIn("epoch", ckpt1["sampler_state_dict"])

            train_stage1(
                model_cfg=model_cfg,
                train_cfg=BaseTrainConfig(
                    output_dir=s1_dir,
                    total_steps=4,
                    grad_accum_steps=2,
                    max_batch_duration_sec=10.0,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                    log_every_steps=1,
                    resume_from="auto",
                ),
            )
            ckpt2 = torch.load(os.path.join(s1_dir, "last.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(ckpt2["global_step"], 4)

    def test_checkpoint_skips_uncheckpointable_sampler_state_dict(self):
        from unittest import mock

        from turboctc.training.checkpoint import extract_sampler_state_dict, save_checkpoint
        from turboctc.training.runtime import create_fabric

        class _UncheckpointableSampler:
            constraint = None

            def state_dict(self):
                raise RuntimeError(
                    "DynamicBucketingSampler checkpointing requires indexed lazy inputs, e.g. "
                    "CutSet.from_file(..., indexed=True) or CutSet.from_shar(..., indexed=True)."
                )

            def load_state_dict(self, state_dict):
                pass

        sampler = _UncheckpointableSampler()
        with mock.patch("turboctc.training.checkpoint.log") as mock_log:
            self.assertIsNone(extract_sampler_state_dict(sampler))
            self.assertIsNone(extract_sampler_state_dict(sampler))
            # One-time warning per uncheckpointable sampler instance
            self.assertEqual(mock_log.call_count, 1)

        model_cfg = TurboCTCConfig(
            hidden_dim=32,
            num_layers=4,
            num_heads=2,
            head_dim=16,
            intermediate_layer_idx=1,
            vocab_size=32,
            attention_block_size=16,
        )
        train_cfg = BaseTrainConfig(output_dir=".", use_amp=False, device="cpu")
        model = torch.nn.Linear(4, 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_ckpt = os.path.join(tmpdir, "raw.pt")
            save_checkpoint(
                raw_ckpt,
                model=model,
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                global_step=5,
                sampler=sampler,
                fabric=None,
            )
            loaded_raw = torch.load(raw_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(loaded_raw["global_step"], 5)
            self.assertNotIn("sampler_state_dict", loaded_raw)

            fabric = create_fabric(device_arg="cpu", use_amp=False, amp_dtype="fp32", strategy="auto")
            fab_ckpt = os.path.join(tmpdir, "fab.pt")
            save_checkpoint(
                fab_ckpt,
                model=model,
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                global_step=7,
                sampler=sampler,
                fabric=fabric,
            )
            loaded_fab = torch.load(fab_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(loaded_fab["global_step"], 7)
            self.assertNotIn("sampler_state_dict", loaded_fab)

    def test_fabric_load_weights_only_safe_globals_across_stages(self):
        import pickle
        from unittest import mock

        import lightning.fabric.plugins.io.torch_io as torch_io
        from lightning.fabric.utilities.cloud_io import _load as orig_pl_load

        from turboctc.distillation.stage2_distill import train_stage2
        from turboctc.finetuning.stage3_robust import train_stage3
        from turboctc.training.runtime import create_fabric

        def _weights_only_pl_load(path_or_url, map_location=None, weights_only=True):
            return orig_pl_load(path_or_url, map_location=map_location, weights_only=True)

        model_cfg = TurboCTCConfig(
            hidden_dim=32,
            num_layers=4,
            num_heads=2,
            head_dim=16,
            intermediate_layer_idx=1,
            vocab_size=64,
            attention_block_size=16,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            s1_dir = os.path.join(tmpdir, "s1")
            train_stage1(
                model_cfg=model_cfg,
                train_cfg=BaseTrainConfig(
                    output_dir=s1_dir,
                    total_steps=2,
                    warmup_steps=1,
                    max_batch_duration_sec=10.0,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                    save_every_steps=1,
                ),
            )
            s1_last = os.path.join(s1_dir, "last.pt")

            with mock.patch.object(torch_io, "pl_load", side_effect=_weights_only_pl_load):
                # Bare fabric.load fails under weights_only=True due to pickled TurboCTCConfig
                bare_fabric = create_fabric(device_arg="cpu", use_amp=False, amp_dtype="fp32", strategy="auto")
                with self.assertRaises(pickle.UnpicklingError):
                    bare_fabric.load(s1_last)

                # Stage 1 resume and cooldown succeed via load_checkpoint safe_globals
                s1_ckpt = train_stage1(
                    model_cfg=model_cfg,
                    train_cfg=BaseTrainConfig(
                        output_dir=s1_dir,
                        total_steps=3,
                        warmup_steps=1,
                        max_batch_duration_sec=10.0,
                        use_amp=False,
                        device="cpu",
                        smoke_test=True,
                        save_every_steps=1,
                        resume_from="auto",
                    ),
                )
                train_stage1(
                    model_cfg=model_cfg,
                    train_cfg=BaseTrainConfig.indonesian_cooldown(
                        output_dir=os.path.join(tmpdir, "s1_cooldown"),
                        total_steps=1,
                        warmup_steps=1,
                        anneal_steps=1,
                        max_batch_duration_sec=10.0,
                        use_amp=False,
                        device="cpu",
                        smoke_test=True,
                        num_workers=0,
                        resume_from=s1_last,
                    ),
                )

                # Stage 2 initial load from Stage 1 + Stage 2 resume succeed
                s2_dir = os.path.join(tmpdir, "s2")
                train_stage2(
                    model_cfg=model_cfg,
                    distill_cfg=DistillTrainConfig(
                        stage1_ckpt=s1_ckpt,
                        output_dir=s2_dir,
                        epochs=1,
                        steps_per_epoch=2,
                        max_batch_duration_sec=10.0,
                        decoder_layers=1,
                        decoder_dim=32,
                        decoder_heads=2,
                        encoder_dim=32,
                        teacher_vocab_size=64,
                        top_k_tokens=2,
                        use_amp=False,
                        device="cpu",
                        smoke_test=True,
                        save_every_steps=1,
                    ),
                    base_cfg=BaseTrainConfig(use_amp=False, device="cpu"),
                )
                s2_ckpt = train_stage2(
                    model_cfg=model_cfg,
                    distill_cfg=DistillTrainConfig(
                        stage1_ckpt=s1_ckpt,
                        output_dir=s2_dir,
                        epochs=2,
                        steps_per_epoch=2,
                        max_batch_duration_sec=10.0,
                        decoder_layers=1,
                        decoder_dim=32,
                        decoder_heads=2,
                        encoder_dim=32,
                        teacher_vocab_size=64,
                        top_k_tokens=2,
                        use_amp=False,
                        device="cpu",
                        smoke_test=True,
                        save_every_steps=1,
                        resume_from="auto",
                    ),
                    base_cfg=BaseTrainConfig(use_amp=False, device="cpu"),
                )

                # Stage 3 initial load from Stage 2 + Stage 3 resume succeed
                s3_dir = os.path.join(tmpdir, "s3")
                train_stage3(
                    model_cfg=model_cfg,
                    robust_cfg=RobustTrainConfig(
                        stage2_ckpt=s2_ckpt,
                        output_dir=s3_dir,
                        epochs=1,
                        total_steps=2,
                        max_batch_duration_sec=10.0,
                        use_amp=False,
                        device="cpu",
                        smoke_test=True,
                        save_every_steps=1,
                    ),
                    base_cfg=BaseTrainConfig(use_amp=False, device="cpu"),
                )
                s3_ckpt = train_stage3(
                    model_cfg=model_cfg,
                    robust_cfg=RobustTrainConfig(
                        stage2_ckpt=s2_ckpt,
                        output_dir=s3_dir,
                        epochs=2,
                        total_steps=2,
                        max_batch_duration_sec=10.0,
                        use_amp=False,
                        device="cpu",
                        smoke_test=True,
                        save_every_steps=1,
                        resume_from="auto",
                    ),
                    base_cfg=BaseTrainConfig(use_amp=False, device="cpu"),
                )
                self.assertTrue(os.path.exists(s3_ckpt))
                self.assertTrue(os.path.exists(os.path.join(s3_dir, "stage3_robust_raw.pt")))
                self.assertTrue(os.path.exists(os.path.join(s3_dir, "last.pt")))

    def test_stage2_and_stage3_inherit_pnc_text_mode_from_checkpoint(self):
        from turboctc.training.runtime import resolve_text_mode_from_checkpoint

        s1_ckpt = {"train_config": BaseTrainConfig(text_mode="pnc", numbers_to_words=True)}
        d_cfg = DistillTrainConfig()
        self.assertEqual(d_cfg.text_mode, "auto")
        resolved_s2 = resolve_text_mode_from_checkpoint(d_cfg, s1_ckpt, "Stage 2", is_main=False)
        self.assertEqual(resolved_s2, "pnc")
        self.assertEqual(d_cfg.text_mode, "pnc")
        self.assertTrue(d_cfg.numbers_to_words)

        s2_ckpt = {"distill_config": d_cfg}
        r_cfg = RobustTrainConfig()
        self.assertEqual(r_cfg.text_mode, "auto")
        resolved_s3 = resolve_text_mode_from_checkpoint(r_cfg, s2_ckpt, "Stage 3", is_main=False)
        self.assertEqual(resolved_s3, "pnc")
        self.assertEqual(r_cfg.text_mode, "pnc")
        self.assertTrue(r_cfg.numbers_to_words)

        # Fallback to lowercase when no checkpoint config is provided
        d_no_ckpt = DistillTrainConfig()
        self.assertEqual(resolve_text_mode_from_checkpoint(d_no_ckpt, None, "Stage 2", is_main=False), "lowercase")

        # Explicit mismatch emits a warning without overriding explicit setting
        d_explicit = DistillTrainConfig(text_mode="lowercase")
        with mock.patch("turboctc.training.runtime.log") as mock_log:
            self.assertEqual(
                resolve_text_mode_from_checkpoint(d_explicit, s1_ckpt, "Stage 2", is_main=True),
                "lowercase",
            )
            self.assertTrue(any("WARNING" in call.args[0] for call in mock_log.call_args_list))

    def test_stage3_validation_logging_theta_r_and_resume(self):
        import numpy as np
        import soundfile as sf

        model_cfg = TurboCTCConfig(
            hidden_dim=32,
            num_layers=4,
            num_heads=2,
            head_dim=16,
            intermediate_layer_idx=1,
            vocab_size=64,
            attention_block_size=16,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            s2_model = GraniteTurboCTC(model_cfg)
            s2_ckpt = os.path.join(tmpdir, "stage2_distilled.pt")
            torch.save(
                {
                    "model_state_dict": s2_model.state_dict(),
                    "model_config": model_cfg,
                    "distill_config": DistillTrainConfig(text_mode="pnc", numbers_to_words=True),
                    "global_step": 10,
                    "best_val_wer": 0.42,
                },
                s2_ckpt,
            )
            theta_0 = {k: v.detach().cpu().clone() for k, v in s2_model.state_dict().items()}

            val_wav = os.path.join(tmpdir, "val.wav")
            sf.write(val_wav, np.zeros(16000, dtype=np.float32), 16000)
            val_manifest = os.path.join(tmpdir, "val.jsonl")
            with open(val_manifest, "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "id": "val_0",
                            "audio_path": val_wav,
                            "duration": 1.0,
                            "text": "halo dunia",
                            "token_ids": [1, 2, 3],
                        }
                    )
                    + "\n"
                )

            s3_dir = os.path.join(tmpdir, "s3")
            s3_interp_ckpt = train_stage3(
                model_cfg=model_cfg,
                robust_cfg=RobustTrainConfig(
                    stage2_ckpt=s2_ckpt,
                    val_manifest_path=val_manifest,
                    output_dir=s3_dir,
                    epochs=1,
                    total_steps=2,
                    max_batch_duration_sec=10.0,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                    log_every_steps=1,
                    eval_every_steps=2,
                    save_every_steps=1,
                    interpolation_gamma=0.4,
                    initial_lr=1e-3,
                    final_lr=1e-4,
                ),
                base_cfg=BaseTrainConfig(use_amp=False, device="cpu"),
            )

            raw_path = os.path.join(s3_dir, "stage3_robust_raw.pt")
            best_path = os.path.join(s3_dir, "best_wer.pt")
            last_path = os.path.join(s3_dir, "last.pt")
            metrics_path = os.path.join(s3_dir, "metrics.jsonl")
            for p in (s3_interp_ckpt, raw_path, best_path, last_path, metrics_path):
                self.assertTrue(os.path.exists(p), f"Missing expected artifact: {p}")

            raw_payload = torch.load(raw_path, map_location="cpu", weights_only=False)
            interp_payload = torch.load(s3_interp_ckpt, map_location="cpu", weights_only=False)
            last_payload = torch.load(last_path, map_location="cpu", weights_only=False)

            self.assertEqual(last_payload["global_step"], 2)
            self.assertEqual(last_payload["epoch"], 1)
            self.assertIn("theta_0_state_dict", last_payload)
            self.assertEqual(interp_payload["interpolation_gamma"], 0.4)

            expected_interp = interpolate_state_dicts(
                theta_0, raw_payload["model_state_dict"], gamma=0.4
            )
            for key, exp_val in expected_interp.items():
                self.assertTrue(
                    torch.allclose(interp_payload["model_state_dict"][key], exp_val, atol=1e-6),
                    f"Interpolated tensor mismatch on {key}",
                )

            with open(metrics_path, "r", encoding="utf-8") as fh:
                records = [json.loads(line) for line in fh if line.strip()]
            logged_keys = {k for rec in records for k in rec}
            for expected_key in (
                "train/robust_loss",
                "train/loss_clean",
                "train/loss_dist",
                "train/blank_ratio_clean",
                "train/blank_ratio_dist",
                "train/grad_norm",
                "val/wer",
                "val/loss",
                "val_interp/wer",
                "val_interp/loss",
            ):
                self.assertIn(expected_key, logged_keys)

            # Resume for epoch 2 and verify theta_0 stays anchored to original stage2_ckpt
            train_stage3(
                model_cfg=model_cfg,
                robust_cfg=RobustTrainConfig(
                    stage2_ckpt=s2_ckpt,
                    val_manifest_path=val_manifest,
                    output_dir=s3_dir,
                    epochs=2,
                    total_steps=2,
                    max_batch_duration_sec=10.0,
                    use_amp=False,
                    device="cpu",
                    smoke_test=True,
                    log_every_steps=1,
                    eval_every_steps=2,
                    save_every_steps=1,
                    interpolation_gamma=0.4,
                    initial_lr=1e-3,
                    final_lr=1e-4,
                    resume_from="auto",
                ),
                base_cfg=BaseTrainConfig(use_amp=False, device="cpu"),
            )
            resumed_last = torch.load(last_path, map_location="cpu", weights_only=False)
            resumed_raw = torch.load(raw_path, map_location="cpu", weights_only=False)
            resumed_interp = torch.load(s3_interp_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(resumed_last["global_step"], 4)
            self.assertEqual(resumed_last["epoch"], 2)
            expected_resumed_interp = interpolate_state_dicts(
                theta_0, resumed_raw["model_state_dict"], gamma=0.4
            )
            for key, exp_val in expected_resumed_interp.items():
                self.assertTrue(
                    torch.allclose(resumed_interp["model_state_dict"][key], exp_val, atol=1e-6),
                    f"Resumed interpolated tensor mismatch on {key}",
                )


if __name__ == "__main__":
    unittest.main()
