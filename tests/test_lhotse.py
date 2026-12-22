"""Unit tests for Lhotse data preparation, Shar, DynamicBucketingSampler, and SentencePiece integration."""

import io
import json
import os
import shutil
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
import wave

import numpy as np
import soundfile as sf
import torch

from turboctc.config import BaseTrainConfig, TurboCTCConfig
from turboctc.data import (
    build_lhotse_dataloader,
    is_lhotse_available,
    load_lhotse_cuts,
)
from turboctc.data.lhotse import inspect_shar_stats
from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse import (
    adjust_pnc_for_lhotse_cuts,
    convert_manifest_to_lhotse_cuts,
    convert_tar_shards_to_lhotse_shar,
    create_lhotse_proxy_subset,
    export_lhotse_shar,
    export_samples_to_lhotse_shar,
    iter_lhotse_texts,
    prepare_gigaspeech2_lhotse,
    restore_pnc_for_lhotse_cuts,
    train_tokenizer_from_lhotse,
)
from turboctc.prepare.pnc import BatchedPunctuationTruecaser, PncCacheStore
from turboctc.preprocessing import IndonesianBPETokenizer, normalize_text_for_mode
from turboctc.training.stage1_base import train_stage1


def _write_sine_wav(path: str, duration_sec: float, sr: int = 16000) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    arr = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, arr, sr)


@unittest.skipUnless(is_lhotse_available(), "lhotse is not installed")
class TestLhotseIntegration(unittest.TestCase):
    def test_prepare_gigaspeech2_proxy_subset_shar_and_tokenizer_swap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_dir = os.path.join(tmpdir, "gs2_corpus")
            id_dir = os.path.join(corpus_dir, "data", "id")
            os.makedirs(id_dir, exist_ok=True)

            # Lhotse's gigaspeech2 recipe expects train_raw, train_refined, dev, test TSVs
            # and audio paths `part_dir.joinpath(*segment_id.split("-")[:-1]) / f"{segment_id}.wav"`.
            split_specs = {
                "train_refined": [
                    ("0-91-0", 1.0, "halo apa kabar"),
                    ("0-91-1", 2.5, "selamat pagi indonesia raya"),
                    ("0-91-2", 3.0, "saya sedang belajar pengenalan suara"),
                    ("0-91-3", 4.0, "kita menggunakan pipeline lhotse untuk data"),
                    ("0-91-4", 16.5, "durasi terlalu panjang untuk filter lima belas detik"),
                ],
                "train_raw": [("0-91-0", 1.0, "halo apa kabar")],
                "dev": [("1-01-0", 2.5, "uji validasi model indonesia")],
                "test": [("2-01-0", 2.5, "uji evaluasi akhir model")],
            }
            for split_name, rows in split_specs.items():
                part_folder = split_name.replace("_raw", "").replace("_refined", "")
                with open(os.path.join(id_dir, f"{split_name}.tsv"), "w", encoding="utf-8") as f:
                    for seg_id, dur, txt in rows:
                        f.write(f"{seg_id}\t{txt}\n")
                        wav_path = os.path.join(id_dir, part_folder, *seg_id.split("-")[:-1], f"{seg_id}.wav")
                        if not os.path.exists(wav_path):
                            _write_sine_wav(wav_path, dur)

            prep_dir = os.path.join(tmpdir, "lhotse_prep")
            res = prepare_gigaspeech2_lhotse(
                corpus_dir=corpus_dir,
                output_dir=prep_dir,
                languages=("id",),
                num_jobs=1,
            )
            train_cuts_path = res["id"]["train_refined"]["cuts_path"]
            self.assertTrue(os.path.exists(train_cuts_path))

            # Proxy subset: filter 2-15s and cap at ~5.5s (0.0016h) without copying audio
            proxy_path = os.path.join(tmpdir, "proxy_subset.jsonl.gz")
            sub_stats = create_lhotse_proxy_subset(
                cuts_path=train_cuts_path,
                output_manifest=proxy_path,
                min_duration_sec=2.0,
                max_duration_sec=15.0,
                max_hours=5.5 / 3600.0,
                shuffle=True,
                seed=7,
            )
            self.assertGreaterEqual(sub_stats["kept_cuts"], 1)
            proxy_cuts = list(load_lhotse_cuts(cuts_path=proxy_path))
            for cut in proxy_cuts:
                self.assertGreaterEqual(cut.duration, 2.0)
                self.assertLessEqual(cut.duration, 15.0)
                # Verify audio paths still point to original corpus_dir (no disk duplication)
                self.assertIn(corpus_dir, cut.recording.sources[0].source)

            # Export filtered cuts (2-15s) to Lhotse Shar
            full_filtered_path = os.path.join(tmpdir, "filtered_all.jsonl.gz")
            create_lhotse_proxy_subset(
                cuts_path=train_cuts_path,
                output_manifest=full_filtered_path,
                min_duration_sec=2.0,
                max_duration_sec=15.0,
                max_hours=None,
                shuffle=False,
            )
            shar_dir = os.path.join(tmpdir, "shar_train")
            shar_out = export_lhotse_shar(
                cuts=load_lhotse_cuts(cuts_path=full_filtered_path),
                output_dir=shar_dir,
                audio_format="flac",
                shard_size=2,
            )
            self.assertGreaterEqual(len(shar_out["cuts"]), 1)
            self.assertTrue(any(f.endswith(".tar") for f in os.listdir(shar_dir)))

            # Train & swap two BPE tokenizers directly from Shar cut metadata (no audio decoding)
            tok1_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm_small"),
                vocab_size=32,
                shar_dir=shar_dir,
            )
            tok2_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm_larger"),
                vocab_size=48,
                shar_dir=shar_dir,
            )
            tok1 = IndonesianBPETokenizer(tok1_path)
            tok2 = IndonesianBPETokenizer(tok2_path)
            self.assertEqual(tok1.vocab_size, 32)
            self.assertEqual(tok2.vocab_size, 48)

            # Swap tokenizers seamlessly on the same Shar dataset using DynamicBucketingSampler
            loader1, _ = build_lhotse_dataloader(
                shar_dir=shar_dir,
                max_duration=180.0,
                tokenizer=tok1,
                min_duration_sec=1.0,
                max_duration_sec=15.0,
                num_workers=0,
                pin_memory=False,
            )
            loader2, _ = build_lhotse_dataloader(
                shar_dir=shar_dir,
                max_duration=180.0,
                tokenizer=tok2,
                min_duration_sec=1.0,
                max_duration_sec=15.0,
                num_workers=2,
                pin_memory=False,
            )
            b1 = next(iter(loader1))
            b2 = next(iter(loader2))
            self.assertIn("waveforms", b1)
            self.assertIn("targets", b1)
            self.assertLess(int(b1["targets"].max().item()), 32)
            self.assertLess(int(b2["targets"].max().item()), 48)

            # Verify Lhotse text iterator reads Lhotse Shar without decoding audio
            texts = list(iter_lhotse_texts(shar_dir=shar_dir, normalize=True))
            self.assertEqual(len(texts), 3)

    def test_dynamic_bucketing_groups_similar_durations_and_converts_webdataset_shar(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create mixed short (~1s) and long (~8s) samples in WebDataset tar shards
            sr = 16000
            shard_path = os.path.join(tmpdir, "shard-000000.tar")
            durs = [1.0, 10.5, 1.5, 10.0, 2.0, 9.5, 2.5, 9.0, 3.0, 8.5, 3.5, 8.0, 4.0, 7.5, 4.5, 7.0, 5.0, 6.5, 5.5, 6.0]
            with tarfile.open(shard_path, "w") as tf:
                for idx, dur in enumerate(durs):
                    n = int(dur * sr)
                    samples = (np.sin(2 * np.pi * 220.0 * np.arange(n) / sr) * 0.2 * 32767).astype(np.int16)
                    wav_buf = io.BytesIO()
                    with wave.open(wav_buf, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(samples.tobytes())
                    meta = json.dumps(
                        {"id": f"utt_{idx}", "duration": dur, "text": f"contoh kalimat ke {idx}"}
                    ).encode("utf-8")
                    for name, data in [(f"utt_{idx}.wav", wav_buf.getvalue()), (f"utt_{idx}.json", meta)]:
                        info = tarfile.TarInfo(name=name)
                        info.size = len(data)
                        tf.addfile(info, io.BytesIO(data))

            shar_dir = os.path.join(tmpdir, "converted_shar")
            conv_stats = convert_tar_shards_to_lhotse_shar(
                shard_urls=shard_path,
                output_dir=shar_dir,
                audio_format="flac",
                shard_size=10,
            )
            self.assertEqual(conv_stats["kept_cuts"], len(durs))

            tok_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm"),
                vocab_size=32,
                shar_dir=shar_dir,
            )
            tok = IndonesianBPETokenizer(tok_path)

            loader, _ = build_lhotse_dataloader(
                shar_dir=shar_dir,
                max_duration=15.0,
                tokenizer=tok,
                min_duration_sec=0.5,
                max_duration_sec=25.0,
                num_buckets=5,
                shuffle=False,
                shuffle_shards=False,
                num_workers=0,
                pin_memory=False,
            )
            batches = list(loader)
            self.assertGreaterEqual(len(batches), 2)
            for b in batches:
                lens_sec = b["waveform_lengths"].float() / float(sr)
                self.assertLessEqual(float(lens_sec.max() - lens_sec.min()), 2.0)

    def test_stage1_with_lhotse(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_dir = os.path.join(tmpdir, "audio")
            manifest_path = os.path.join(tmpdir, "raw.jsonl")
            with open(manifest_path, "w", encoding="utf-8") as f:
                for idx in range(6):
                    wav_path = os.path.join(audio_dir, f"utt_{idx:02d}.wav")
                    _write_sine_wav(wav_path, 2.0 + 0.1 * idx)
                    f.write(
                        json.dumps(
                            {
                                "id": f"utt_{idx:02d}",
                                "audio_path": wav_path,
                                "duration": 2.0 + 0.1 * idx,
                                "text": f"selamat pagi indonesia contoh ke {idx}",
                            }
                        )
                        + "\n"
                    )

            cuts_path = os.path.join(tmpdir, "cuts.jsonl.gz")
            conv = convert_manifest_to_lhotse_cuts(manifest_path, cuts_path)
            self.assertEqual(conv["kept_cuts"], 6)

            tok_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm_id"),
                vocab_size=32,
                cuts_path=cuts_path,
            )

            model_cfg = TurboCTCConfig(
                hidden_dim=32,
                num_layers=4,
                num_heads=2,
                head_dim=16,
                intermediate_layer_idx=1,
                vocab_size=32,
                attention_block_size=16,
            )

            # Stage 1 with Lhotse CutSet + validation Lhotse CutSet
            s1_out = os.path.join(tmpdir, "s1")
            s1_cfg = BaseTrainConfig(
                lhotse_cuts_path=cuts_path,
                val_lhotse_cuts_path=cuts_path,
                tokenizer_path=tok_path,
                output_dir=s1_out,
                total_steps=2,
                warmup_steps=1,
                max_batch_duration_sec=180.0,
                lhotse_num_buckets=2,
                log_every_steps=1,
                eval_every_steps=2,
                save_every_steps=2,
                use_amp=False,
                device="cpu",
            )
            s1_ckpt = train_stage1(model_cfg=model_cfg, train_cfg=s1_cfg)
            self.assertTrue(os.path.exists(s1_ckpt))

    def test_multi_corpus_pnc_shar_restore_and_balanced_training(self):
        from types import SimpleNamespace

        id2label = {0: "0|lower", 1: "0|Cap", 2: ".|lower"}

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
                        ids.append(10)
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
                self.p = torch.nn.Parameter(torch.zeros(1))

            def forward(self, input_ids, attention_mask=None):
                bsz, seqlen = input_ids.shape
                logits = torch.zeros((bsz, seqlen, len(id2label)), dtype=torch.float32)
                logits[..., 0] = 5.0
                for b in range(bsz):
                    valid_n = int(attention_mask[b].sum().item()) if attention_mask is not None else seqlen
                    if valid_n > 2:
                        logits[b, 1, 0] = -5.0
                        logits[b, 1, 1] = 10.0
                        logits[b, valid_n - 2, 0] = -5.0
                        logits[b, valid_n - 2, 2] = 10.0
                return SimpleNamespace(logits=logits)

        sr = 16000
        t = np.arange(int(sr * 2.0), dtype=np.float32) / sr
        wav = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            restorer = BatchedPunctuationTruecaser(
                device="cpu",
                dtype="fp32",
                batch_size=4,
                numbers_to_words=True,
                tokenizer=_FakeTok(),
                model=_FakePncModel(),
            )
            cache = PncCacheStore(os.path.join(tmpdir, "pnc.sqlite"))

            gs2_dir = os.path.join(tmpdir, "shar", "gs2")
            cv_dir = os.path.join(tmpdir, "shar", "cv")
            yodas_dir = os.path.join(tmpdir, "shar", "yodas")

            # 1. Export GS2 raw first without P&C, then apply zero-audio-rewrite `restore_pnc_for_lhotse_cuts`
            gs2_samples = [
                {
                    "id": f"gs2_{i}",
                    "dataset": "gigaspeech2_id",
                    "text": f"selamat pagi indonesia ke {i + 1}",
                    "duration": 2.0,
                    "audio_array": wav,
                    "sample_rate": sr,
                }
                for i in range(8)
            ]
            gs2_stats = export_samples_to_lhotse_shar(
                samples=gs2_samples,
                output_dir=gs2_dir,
                text_mode="lowercase",
                numbers_to_words=True,
                pnc_mode="none",
                shard_size=4,
                log_every=0,
            )
            self.assertEqual(gs2_stats["kept_cuts"], 8)

            rest_stats = restore_pnc_for_lhotse_cuts(
                shar_dir=gs2_dir,
                restorer=restorer,
                pnc_mode="always",
                pnc_cache_db=os.path.join(tmpdir, "pnc_restore.sqlite"),
                pnc_batch_size=4,
                numbers_to_words=True,
            )
            self.assertEqual(rest_stats["updated_cuts"], 8)
            gs2_cuts = list(load_lhotse_cuts(shar_dir=gs2_dir))
            self.assertTrue(gs2_cuts[0].supervisions[0].text.startswith("Selamat "))
            self.assertTrue(gs2_cuts[0].supervisions[0].text.endswith("."))
            self.assertTrue(gs2_cuts[0].custom["has_pnc"])

            # 2. Export CV (already has P&C + digits -> spoken words) & YODAS (`if_missing`)
            cv_samples = [
                {
                    "id": f"cv_{i}",
                    "dataset": "common_voice_id",
                    "text": f"Tahun 2024, Budi ke-{i + 1} tiba!",
                    "duration": 2.0,
                    "audio_array": wav,
                    "sample_rate": sr,
                }
                for i in range(2)
            ]
            cv_stats = export_samples_to_lhotse_shar(
                samples=cv_samples,
                output_dir=cv_dir,
                text_mode="pnc",
                numbers_to_words=True,
                pnc_mode="none",
                shard_size=4,
                log_every=0,
            )
            self.assertEqual(cv_stats["kept_cuts"], 2)
            cv_cuts = list(load_lhotse_cuts(shar_dir=cv_dir))
            self.assertIn("dua ribu dua puluh empat, Budi", cv_cuts[0].supervisions[0].text)
            self.assertTrue(cv_cuts[0].supervisions[0].text.endswith("!"))

            yodas_samples = [
                {
                    "id": "yodas_0",
                    "dataset": "yodas_id000",
                    "text": "halo dunia apa kabar",
                    "duration": 2.0,
                    "audio_array": wav,
                    "sample_rate": sr,
                },
                {
                    "id": "yodas_1",
                    "dataset": "yodas_id000",
                    "text": "Apa kabar, Jakarta?",
                    "duration": 2.0,
                    "audio_array": wav,
                    "sample_rate": sr,
                },
            ]
            yodas_stats = export_samples_to_lhotse_shar(
                samples=yodas_samples,
                output_dir=yodas_dir,
                text_mode="pnc",
                numbers_to_words=True,
                pnc_restorer=restorer,
                pnc_mode="if_missing",
                pnc_cache=cache,
                pnc_batch_size=2,
                shard_size=4,
                log_every=0,
            )
            cache.close()
            self.assertEqual(yodas_stats["kept_cuts"], 2)
            y_cuts = {c.id: c.supervisions[0].text for c in load_lhotse_cuts(shar_dir=yodas_dir)}
            self.assertEqual(y_cuts["yodas_0"], "Halo dunia apa kabar.")
            self.assertEqual(y_cuts["yodas_1"], "Apa kabar, Jakarta?")

            # 3. Train shared P&C BPE tokenizer across all 3 separate Shar directories
            multi_shar = f"{gs2_dir},{cv_dir},{yodas_dir}"
            tok_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm_pnc"),
                vocab_size=64,
                shar_dir=multi_shar,
                text_mode="pnc",
                numbers_to_words=True,
            )
            tok = IndonesianBPETokenizer(tok_path)
            encoded = tok.encode(normalize_text_for_mode("Selamat pagi, Jakarta 2024!", text_mode="pnc"))
            self.assertGreater(len(encoded), 0)
            decoded = tok.decode(encoded)
            self.assertIn("Selamat", decoded)
            self.assertIn(",", decoded)
            self.assertIn("dua ribu dua puluh empat", decoded)

            # 4. Temperature-balanced muxed CutSet & Stage 1 P&C training
            muxed = load_lhotse_cuts(
                shar_dir=multi_shar,
                shuffle_shards=True,
                balance_alpha=0.5,
                balance_corpora=True,
                seed=7,
            )
            mux_ids = [c.id for c in muxed]
            self.assertGreater(sum(1 for cid in mux_ids if cid.startswith("cv_")), 2)

            s1_ckpt = train_stage1(
                model_cfg=TurboCTCConfig(
                    hidden_dim=32,
                    num_layers=4,
                    num_heads=2,
                    head_dim=16,
                    intermediate_layer_idx=1,
                    vocab_size=64,
                    attention_block_size=16,
                ),
                train_cfg=BaseTrainConfig(
                    lhotse_shar_dir=multi_shar,
                    val_lhotse_shar_dir=cv_dir,
                    tokenizer_path=tok_path,
                    text_mode="pnc",
                    numbers_to_words=True,
                    balance_alpha=0.5,
                    output_dir=os.path.join(tmpdir, "s1_pnc"),
                    total_steps=2,
                    warmup_steps=1,
                    max_batch_duration_sec=12.0,
                    lhotse_num_buckets=2,
                    log_every_steps=1,
                    eval_every_steps=2,
                    save_every_steps=2,
                    use_amp=False,
                    device="cpu",
                ),
            )
            self.assertTrue(os.path.exists(s1_ckpt))

    def _make_mock_hf_module(self, remote_root: str):
        class _FakeHfApi:
            def dataset_info(self, repo_id: str, revision: str = "main"):
                return SimpleNamespace(private=False, gated=False)

            def list_repo_files(self, repo_id: str, repo_type: str = "dataset", revision: str = "main"):
                files = []
                for dirpath, _, filenames in os.walk(remote_root):
                    for fn in filenames:
                        full = os.path.join(dirpath, fn)
                        files.append(os.path.relpath(full, remote_root).replace(os.sep, "/"))
                return sorted(files)

        def _fake_download(repo_id: str, filename: str, repo_type: str = "dataset", revision: str = "main"):
            target = os.path.join(remote_root, filename)
            if not os.path.exists(target):
                raise FileNotFoundError(target)
            return target

        def _fake_url(repo_id: str, filename: str, repo_type: str = "dataset", revision: str = "main"):
            return os.path.join(remote_root, filename)

        return SimpleNamespace(
            HfApi=_FakeHfApi,
            hf_hub_download=_fake_download,
            hf_hub_url=_fake_url,
            get_token=lambda: None,
        )

    def test_shar_streaming_hf_upload_cleanup_and_remote_loading(self):
        sr = 16000
        t = np.linspace(0, 0.7, int(sr * 0.7), dtype=np.float32)
        wav = 0.2 * np.sin(2 * np.pi * 440.0 * t)

        with tempfile.TemporaryDirectory() as tmpdir:
            remote_root = os.path.join(tmpdir, "remote_hf_repo")
            os.makedirs(remote_root, exist_ok=True)

            def _mirror_upload(local_path: str, path_in_repo: str) -> None:
                dest = os.path.join(remote_root, path_in_repo)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(local_path, dest)

            # 1. Full cleanup (delete_after_upload=True, keep_cuts_local=False) with shard_size=2 < pnc_batch_size=3
            gs2_part1_dir = os.path.join(tmpdir, "local_gs2_p1")
            uploader1 = HFShardUploader(
                repo_id="user/indo-asr-shar",
                base_dir=gs2_part1_dir,
                delete_after_upload=True,
                max_pending=1,
                path_prefix="gs2",
                upload_fn=_mirror_upload,
            )
            gs2_samples_1 = [
                {"id": f"gs2_a_{i}", "text": f"Selamat pagi ke {i + 1}.", "audio_array": wav, "sample_rate": sr}
                for i in range(3)
            ]
            stats1 = export_samples_to_lhotse_shar(
                samples=gs2_samples_1,
                output_dir=gs2_part1_dir,
                shard_size=2,
                pnc_batch_size=3,
                text_mode="pnc",
                numbers_to_words=True,
                uploader=uploader1,
                keep_cuts_local=False,
                log_every=0,
            )
            self.assertEqual(stats1["kept_cuts"], 3)
            self.assertEqual(stats1["num_shards"], 2)
            # Local output_dir is completely clean after streaming HF upload + deletion
            local_files_1 = sorted(os.listdir(gs2_part1_dir))
            self.assertEqual(local_files_1, [])
            self.assertTrue(os.path.isfile(os.path.join(remote_root, "gs2", "cuts.000000.jsonl.gz")))
            self.assertTrue(os.path.isfile(os.path.join(remote_root, "gs2", "recording.000001.tar")))
            self.assertTrue(os.path.isfile(os.path.join(remote_root, "gs2", "shar_index.json")))

            # 2. Second chunk with shard_offset=5 into same `gs2` subpath + dangling incomplete tar
            gs2_part2_dir = os.path.join(tmpdir, "local_gs2_p2")
            uploader2 = HFShardUploader(
                repo_id="user/indo-asr-shar",
                base_dir=gs2_part2_dir,
                delete_after_upload=True,
                max_pending=1,
                path_prefix="gs2",
                upload_fn=_mirror_upload,
            )
            gs2_samples_2 = [
                {"id": f"gs2_b_{i}", "text": f"Apa kabar nomor {i + 10}?", "audio_array": wav, "sample_rate": sr}
                for i in range(2)
            ]
            stats2 = export_samples_to_lhotse_shar(
                samples=gs2_samples_2,
                output_dir=gs2_part2_dir,
                shard_size=2,
                pnc_batch_size=2,
                text_mode="pnc",
                numbers_to_words=True,
                uploader=uploader2,
                shard_offset=5,
                log_every=0,
            )
            self.assertEqual(stats2["kept_cuts"], 2)
            self.assertTrue(os.path.isfile(os.path.join(remote_root, "gs2", "cuts.000005.jsonl.gz")))
            self.assertTrue(os.path.isfile(os.path.join(remote_root, "gs2", "shar_index.000005.json")))
            # Simulate an interrupted upload leaving an orphan tar without cuts
            with open(os.path.join(remote_root, "gs2", "recording.000099.tar"), "wb") as orphan_fh:
                orphan_fh.write(b"orphan")

            # 3. Second corpus `cv` with keep_cuts_local=True
            cv_local_dir = os.path.join(tmpdir, "local_cv")
            uploader_cv = HFShardUploader(
                repo_id="user/indo-asr-shar",
                base_dir=cv_local_dir,
                delete_after_upload=True,
                max_pending=1,
                path_prefix="cv",
                upload_fn=_mirror_upload,
            )
            cv_samples = [
                {"id": "cv_0", "text": "Tahun 2025 sangat cerah!", "audio_array": wav, "sample_rate": sr}
            ]
            export_samples_to_lhotse_shar(
                samples=cv_samples,
                output_dir=cv_local_dir,
                shard_size=2,
                pnc_batch_size=2,
                text_mode="pnc",
                numbers_to_words=True,
                uploader=uploader_cv,
                keep_cuts_local=True,
                log_every=0,
            )
            self.assertFalse(os.path.exists(os.path.join(cv_local_dir, "recording.000000.tar")))
            self.assertTrue(os.path.exists(os.path.join(cv_local_dir, "cuts.000000.jsonl.gz")))

            # 4. Verify hf:// remote streaming + index merging + multi-corpus mux + text iteration
            fake_hf = self._make_mock_hf_module(remote_root)
            with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hf}):
                gs2_count, gs2_sec = inspect_shar_stats("hf://user/indo-asr-shar/gs2")
                self.assertEqual(gs2_count, 5)
                self.assertAlmostEqual(gs2_sec, 5 * 0.7, places=1)

                remote_spec = "hf://user/indo-asr-shar/gs2,hf://user/indo-asr-shar/cv"
                texts = list(iter_lhotse_texts(shar_dir=remote_spec, text_mode="pnc", numbers_to_words=True))
                self.assertEqual(len(texts), 6)
                self.assertTrue(any("dua ribu dua puluh lima" in txt for _, txt in texts))

                muxed = load_lhotse_cuts(
                    shar_dir=remote_spec,
                    shuffle_shards=True,
                    balance_alpha=0.5,
                    balance_corpora=True,
                    seed=17,
                )
                mux_cuts = list(muxed)
                self.assertGreater(sum(1 for c in mux_cuts if c.id == "cv_0"), 1)
                self.assertTrue(any(c.id == "gs2_b_1" for c in mux_cuts))
                # Verify real audio can be decoded straight from the remote recording tar
                loaded_audio = mux_cuts[0].load_audio()
                self.assertEqual(loaded_audio.shape[0], 1)
                self.assertGreater(loaded_audio.shape[1], 8000)

    def test_convert_tar_shards_to_lhotse_shar_with_max_hours_and_uploader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tar_path = os.path.join(tmpdir, "src_000000.tar")
            sr = 16000
            samples = np.zeros(int(sr * 1.0), dtype=np.float32)
            with tarfile.open(tar_path, "w") as tf:
                for i in range(4):
                    buf = io.BytesIO()
                    sf.write(buf, samples, sr, format="FLAC")
                    audio_bytes = buf.getvalue()
                    info_a = tarfile.TarInfo(name=f"utt_{i}.flac")
                    info_a.size = len(audio_bytes)
                    tf.addfile(info_a, io.BytesIO(audio_bytes))

                    meta_bytes = json.dumps({"id": f"utt_{i}", "text": f"halo {i}", "duration": 1.0}).encode("utf-8")
                    info_m = tarfile.TarInfo(name=f"utt_{i}.json")
                    info_m.size = len(meta_bytes)
                    tf.addfile(info_m, io.BytesIO(meta_bytes))

            remote_root = os.path.join(tmpdir, "hf_remote")
            out_dir = os.path.join(tmpdir, "shar_out")
            os.makedirs(remote_root, exist_ok=True)

            def _mirror_upload(local_path: str, path_in_repo: str) -> None:
                dest = os.path.join(remote_root, path_in_repo)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(local_path, dest)

            uploader = HFShardUploader(
                repo_id="user/tar2shar",
                base_dir=out_dir,
                delete_after_upload=True,
                path_prefix="gs2",
                upload_fn=_mirror_upload,
            )
            stats = convert_tar_shards_to_lhotse_shar(
                shard_urls=tar_path,
                output_dir=out_dir,
                shard_size=1,
                max_hours=2.0 / 3600.0,
                uploader=uploader,
            )
            self.assertEqual(stats["kept_cuts"], 2)
            self.assertEqual(stats["num_shards"], 2)
            self.assertTrue(os.path.isfile(os.path.join(remote_root, "gs2", "shar_index.json")))
            self.assertTrue(os.path.isfile(os.path.join(remote_root, "gs2", "cuts.000001.jsonl.gz")))

    def test_two_stage_notebook_audio_and_local_restore_pnc_via_hf(self):
        class _FakePncRestorer:
            def restore_with_cache(self, items, cache_store=None):
                out = []
                for uid, text in items:
                    words = text.strip().split()
                    val = (" ".join([words[0].capitalize()] + words[1:]) + ".") if words else ""
                    if cache_store is not None:
                        cache_store.put_batch([(uid, val)])
                    out.append(val)
                return out

        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000
            wav = np.zeros(int(sr * 0.8), dtype=np.float32)
            remote_root = os.path.join(tmpdir, "hf_remote")
            nb_dir = os.path.join(tmpdir, "notebook_gs2")
            os.makedirs(remote_root, exist_ok=True)

            def _mirror_upload(local_path: str, path_in_repo: str) -> None:
                dest = os.path.join(remote_root, path_in_repo)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(local_path, dest)

            # Stage 1 (Notebook): process audio + raw text without P&C model, upload to HF, delete local
            uploader_nb = HFShardUploader(
                repo_id="user/indo-asr-shar",
                base_dir=nb_dir,
                delete_after_upload=True,
                max_pending=1,
                path_prefix="gs2",
                upload_fn=_mirror_upload,
            )
            raw_samples = [
                {"id": f"gs2_{i}", "text": f"selamat pagi indonesia {i + 1}", "audio_array": wav, "sample_rate": sr}
                for i in range(4)
            ]
            exp_stats = export_samples_to_lhotse_shar(
                samples=raw_samples,
                output_dir=nb_dir,
                shard_size=2,
                text_mode="pnc",
                pnc_mode="none",
                numbers_to_words=True,
                uploader=uploader_nb,
                log_every=0,
            )
            self.assertEqual(exp_stats["kept_cuts"], 4)
            self.assertFalse(os.path.exists(os.path.join(nb_dir, "cuts.000000.jsonl.gz")))

            fake_hf = self._make_mock_hf_module(remote_root)
            with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hf}):
                raw_cuts = list(load_lhotse_cuts(shar_dir="hf://user/indo-asr-shar/gs2"))
                self.assertEqual(len(raw_cuts), 4)
                self.assertFalse(raw_cuts[0].custom["has_pnc"])

                # Stage 2 (Local): restore P&C directly from hf:// (downloads cuts only) & re-upload to HF
                def _make_local_uploader(hf_repo, output_dir, hf_path_prefix=None, delete_after_upload=False, max_pending_uploads=2):
                    return HFShardUploader(
                        repo_id=hf_repo,
                        base_dir=output_dir,
                        delete_after_upload=delete_after_upload,
                        max_pending=max_pending_uploads,
                        path_prefix=hf_path_prefix,
                        upload_fn=_mirror_upload,
                    )

                with mock.patch("turboctc.prepare.lhotse.pnc._maybe_create_uploader", side_effect=_make_local_uploader):
                    rest_stats = restore_pnc_for_lhotse_cuts(
                        shar_dir="hf://user/indo-asr-shar/gs2",
                        restorer=_FakePncRestorer(),
                        pnc_mode="always",
                        pnc_cache_db=os.path.join(tmpdir, "local_pnc.sqlite"),
                        pnc_batch_size=2,
                        numbers_to_words=True,
                    )
                self.assertEqual(rest_stats["updated_cuts"], 4)
                self.assertEqual(rest_stats["manifests_updated"], 2)
                self.assertGreaterEqual(rest_stats["uploaded_files"], 3)  # 2 cuts + shar_index.json

                updated_cuts = list(load_lhotse_cuts(shar_dir="hf://user/indo-asr-shar/gs2"))
                self.assertEqual(len(updated_cuts), 4)
                self.assertTrue(updated_cuts[0].custom["has_pnc"])
                self.assertTrue(updated_cuts[0].supervisions[0].text.startswith("Selamat "))
                self.assertTrue(updated_cuts[0].supervisions[0].text.endswith("."))
                # Audio tar remains intact and decodable
                audio = updated_cuts[0].load_audio()
                self.assertEqual(audio.shape[0], 1)

    def test_adjust_pnc_for_lhotse_cuts_period_bias_and_words_to_numbers(self):
        sr = 16000
        wav = np.zeros(int(sr * 1.0), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            shar_dir = os.path.join(tmpdir, "gs2_pnc")
            samples = [
                {
                    "id": "gs2_0",
                    "dataset": "gigaspeech2_id",
                    "text": "Tahun seribu sembilan ratus sembilan puluh.",
                    "duration": 1.0,
                    "audio_array": wav,
                    "sample_rate": sr,
                },
                {
                    "id": "gs2_1",
                    "dataset": "gigaspeech2_id",
                    "text": "Saya pergi ke pasar dan.",
                    "duration": 1.0,
                    "audio_array": wav,
                    "sample_rate": sr,
                },
                {
                    "id": "gs2_2",
                    "dataset": "gigaspeech2_id",
                    "text": "Harga dua ratus lima puluh ribu, dll.",
                    "duration": 1.0,
                    "audio_array": wav,
                    "sample_rate": sr,
                },
            ]
            export_samples_to_lhotse_shar(
                samples=samples,
                output_dir=shar_dir,
                text_mode="pnc",
                numbers_to_words=False,
                pnc_mode="none",
                shard_size=2,
                log_every=0,
            )

            stats = adjust_pnc_for_lhotse_cuts(
                shar_dir=shar_dir,
                words_to_numbers=True,
                strip_incomplete_trailing_period=True,
                strip_trailing_period_prob=1.0,
                period_bias_seed=7,
            )
            self.assertEqual(stats["manifests_updated"], 2)
            self.assertEqual(stats["updated_cuts"], 3)
            self.assertEqual(stats["trailing_period_before"], 3)
            self.assertEqual(stats["trailing_period_after"], 1)  # only dll. kept
            self.assertEqual(stats["stripped_incomplete_period"], 1)
            self.assertEqual(stats["stripped_prob_period"], 1)
            self.assertEqual(stats["words_to_numbers_changed"], 2)

            cuts = {c.id: c for c in load_lhotse_cuts(shar_dir=shar_dir)}
            self.assertEqual(cuts["gs2_0"].supervisions[0].text, "Tahun 1990")
            self.assertEqual(cuts["gs2_1"].supervisions[0].text, "Saya pergi ke pasar dan")
            self.assertEqual(cuts["gs2_2"].supervisions[0].text, "Harga 250000, dll.")
            self.assertEqual(cuts["gs2_0"].load_audio().shape[0], 1)

    def test_gs2_shar_worker_parallel_encoding_without_pnc(self):
        import queue
        import threading
        from turboctc.prepare.lhotse.export_hf import _gs2_shar_worker

        sr = 16000
        wav = np.zeros(int(sr * 1.0), dtype=np.float32)
        rows = [
            {"id": "seg_0", "text": "selamat pagi 2024", "audio": {"array": wav, "sampling_rate": sr, "path": "a.wav"}},
            {"id": "seg_short", "text": "pendek", "audio": {"array": np.zeros(1600, dtype=np.float32), "sampling_rate": sr, "path": "b.wav"}},
            {"id": "seg_empty", "text": "", "audio": {"array": wav, "sampling_rate": sr, "path": "c.wav"}},
        ]
        q = queue.Queue()
        stop_ev = threading.Event()
        _gs2_shar_worker(
            worker_id=0,
            ds_shard=rows,
            split="train",
            tsv_map=None,
            tsv_sqlite_path=None,
            tok_model_path=None,
            filter_ctc_invalid=False,
            frame_rate_hz=12.5,
            max_ctc_length_ratio=0.75,
            min_duration_sec=0.5,
            max_duration_sec=25.0,
            text_mode="pnc",
            numbers_to_words=True,
            result_queue=q,
            stop_event=stop_ev,
        )
        msgs = []
        while not q.empty():
            msgs.append(q.get_nowait())
        kept = [m[1] for m in msgs if m[0] == "kept"]
        self.assertEqual(len(kept), 1)
        utt_id, norm_text, raw_text, has_pnc, dur, audio_bytes, dataset_name = kept[0]
        self.assertEqual(utt_id, "seg_0")
        self.assertIn("dua ribu dua puluh empat", norm_text)
        self.assertFalse(has_pnc)
        self.assertGreater(len(audio_bytes), 100)
        self.assertEqual(dataset_name, "gigaspeech2_id_train")

    def test_gs2_shar_worker_retries_and_skips_truncated_stream(self):
        import queue
        import tarfile
        import threading
        from turboctc.prepare.lhotse.export_hf import (
            _gs2_shar_worker,
            _is_recoverable_stream_error,
        )

        self.assertTrue(_is_recoverable_stream_error(tarfile.ReadError("unexpected end of data")))
        self.assertTrue(_is_recoverable_stream_error(RuntimeError("stream failed: unexpected end of data")))
        self.assertFalse(_is_recoverable_stream_error(ValueError("bad value")))

        sr = 16000
        wav = np.zeros(int(sr * 1.0), dtype=np.float32)

        class _FlakyShard:
            def __init__(self, rows, fail_on_idx=None, permanent=False):
                self._rows = rows
                self._fail_on_idx = fail_on_idx
                self._permanent = permanent
                self.calls = 0

            def __iter__(self):
                self.calls += 1
                for idx, row in enumerate(self._rows):
                    if self._fail_on_idx is not None and idx == self._fail_on_idx:
                        if self._permanent or self.calls == 1:
                            raise tarfile.ReadError("unexpected end of data")
                    yield row

        class _MultiShard:
            n_shards = 2

            def __init__(self, shards):
                self._shards = shards

            def shard(self, num_shards, index, contiguous=False):
                return self._shards[index]

        row_a = {"id": "seg_a", "text": "selamat pagi", "audio": {"array": wav, "sampling_rate": sr, "path": "a.wav"}}
        row_b = {"id": "seg_b", "text": "selamat siang", "audio": {"array": wav, "sampling_rate": sr, "path": "b.wav"}}
        row_c = {"id": "seg_c", "text": "selamat malam", "audio": {"array": wav, "sampling_rate": sr, "path": "c.wav"}}

        shard0 = _FlakyShard([row_a, row_b], fail_on_idx=1, permanent=False)
        shard1 = _FlakyShard([row_c], fail_on_idx=0, permanent=True)
        ds_shard = _MultiShard([shard0, shard1])

        q = queue.Queue()
        stop_ev = threading.Event()
        _gs2_shar_worker(
            worker_id=4,
            ds_shard=ds_shard,
            split="train",
            tsv_map=None,
            tsv_sqlite_path=None,
            tok_model_path=None,
            filter_ctc_invalid=False,
            frame_rate_hz=12.5,
            max_ctc_length_ratio=0.75,
            min_duration_sec=0.5,
            max_duration_sec=25.0,
            text_mode="pnc",
            numbers_to_words=True,
            result_queue=q,
            stop_event=stop_ev,
            max_stream_retries=2,
            retry_backoff_base_sec=0.0,
        )
        msgs = []
        while not q.empty():
            msgs.append(q.get_nowait())
        errors = [m for m in msgs if m[0] == "error"]
        self.assertEqual(errors, [])
        kept_ids = [m[1][0] for m in msgs if m[0] == "kept"]
        self.assertEqual(kept_ids, ["seg_a", "seg_b"])
        self.assertEqual(shard0.calls, 2)
        self.assertEqual(shard1.calls, 3)

        # Non-recoverable errors still propagate as worker errors
        class _BadShard:
            def __iter__(self):
                raise ValueError("fatal bug")
                yield  # pragma: no cover

        q2 = queue.Queue()
        _gs2_shar_worker(
            worker_id=1,
            ds_shard=_BadShard(),
            split="train",
            tsv_map=None,
            tsv_sqlite_path=None,
            tok_model_path=None,
            filter_ctc_invalid=False,
            frame_rate_hz=12.5,
            max_ctc_length_ratio=0.75,
            min_duration_sec=0.5,
            max_duration_sec=25.0,
            text_mode="pnc",
            numbers_to_words=True,
            result_queue=q2,
            stop_event=threading.Event(),
            max_stream_retries=2,
            retry_backoff_base_sec=0.0,
        )
        msgs2 = []
        while not q2.empty():
            msgs2.append(q2.get_nowait())
        self.assertTrue(any(m[0] == "error" and "fatal bug" in m[1] for m in msgs2))

    def test_gs2_shar_worker_resume_skips_completed_shards_and_utt_ids(self):
        import queue
        import threading
        from turboctc.prepare.lhotse.export_hf import _gs2_shar_worker

        sr = 16000
        wav = np.zeros(int(sr * 1.0), dtype=np.float32)

        class _MultiShard:
            n_shards = 2

            def __init__(self, shards):
                self._shards = shards

            def shard(self, num_shards, index, contiguous=False):
                return self._shards[index]

        row_a = {"id": "seg_a", "text": "selamat pagi", "audio": {"array": wav, "sampling_rate": sr, "path": "a.wav"}}
        row_b = {"id": "seg_b", "text": "selamat siang", "audio": {"array": wav, "sampling_rate": sr, "path": "b.wav"}}
        row_c = {"id": "seg_c", "text": "selamat malam", "audio": {"array": wav, "sampling_rate": sr, "path": "c.wav"}}

        ds_shard = _MultiShard([[row_a], [row_b, row_c]])
        q = queue.Queue()
        _gs2_shar_worker(
            worker_id=2,
            ds_shard=ds_shard,
            split="train",
            tsv_map=None,
            tsv_sqlite_path=None,
            tok_model_path=None,
            filter_ctc_invalid=False,
            frame_rate_hz=12.5,
            max_ctc_length_ratio=0.75,
            min_duration_sec=0.5,
            max_duration_sec=25.0,
            text_mode="pnc",
            numbers_to_words=True,
            result_queue=q,
            stop_event=threading.Event(),
            skip_utt_ids=frozenset({"seg_b"}),
            completed_sub_shards=frozenset({"2:0"}),
        )
        msgs = []
        while not q.empty():
            msgs.append(q.get_nowait())
        kept_ids = [m[1][0] for m in msgs if m[0] == "kept"]
        shard_done = [m[1] for m in msgs if m[0] == "shard_done"]
        self.assertEqual(kept_ids, ["seg_c"])
        self.assertEqual(shard_done, ["2:1"])

    def test_lhotse2_non_indexed_sampler_checkpoint_and_resume(self):
        from lhotse.dataset import DynamicBucketingSampler

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_dir = os.path.join(tmpdir, "audio")
            manifest_path = os.path.join(tmpdir, "raw.jsonl")
            with open(manifest_path, "w", encoding="utf-8") as f:
                for idx in range(4):
                    wav_path = os.path.join(audio_dir, f"utt_{idx:02d}.wav")
                    _write_sine_wav(wav_path, 2.0 + 0.1 * idx)
                    f.write(
                        json.dumps(
                            {
                                "id": f"utt_{idx:02d}",
                                "audio_path": wav_path,
                                "duration": 2.0 + 0.1 * idx,
                                "text": f"selamat pagi contoh ke {idx}",
                            }
                        )
                        + "\n"
                    )

            cuts_path = os.path.join(tmpdir, "cuts.jsonl.gz")
            convert_manifest_to_lhotse_cuts(manifest_path, cuts_path)
            tok_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm"),
                vocab_size=32,
                cuts_path=cuts_path,
            )
            model_cfg = TurboCTCConfig(
                hidden_dim=32,
                num_layers=4,
                num_heads=2,
                head_dim=16,
                intermediate_layer_idx=1,
                vocab_size=32,
                attention_block_size=16,
            )

            def _raise_lhotse2_error(self):
                raise RuntimeError(
                    "DynamicBucketingSampler checkpointing requires indexed lazy inputs, e.g. "
                    "CutSet.from_file(..., indexed=True) or CutSet.from_shar(..., indexed=True)."
                )

            with mock.patch.object(DynamicBucketingSampler, "state_dict", _raise_lhotse2_error):
                s1_out = os.path.join(tmpdir, "s1")
                s1_ckpt = train_stage1(
                    model_cfg=model_cfg,
                    train_cfg=BaseTrainConfig(
                        lhotse_cuts_path=cuts_path,
                        tokenizer_path=tok_path,
                        output_dir=s1_out,
                        total_steps=2,
                        warmup_steps=1,
                        max_batch_duration_sec=180.0,
                        lhotse_num_buckets=2,
                        log_every_steps=1,
                        save_every_steps=1,
                        use_amp=False,
                        device="cpu",
                    ),
                )
                ckpt1 = torch.load(os.path.join(s1_out, "last.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(ckpt1["global_step"], 2)
                self.assertNotIn("sampler_state_dict", ckpt1)

                # Resuming works cleanly without sampler_state_dict
                train_stage1(
                    model_cfg=model_cfg,
                    train_cfg=BaseTrainConfig(
                        lhotse_cuts_path=cuts_path,
                        tokenizer_path=tok_path,
                        output_dir=s1_out,
                        total_steps=3,
                        warmup_steps=1,
                        max_batch_duration_sec=180.0,
                        lhotse_num_buckets=2,
                        log_every_steps=1,
                        save_every_steps=1,
                        use_amp=False,
                        device="cpu",
                        resume_from="auto",
                    ),
                )
                ckpt2 = torch.load(os.path.join(s1_out, "last.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(ckpt2["global_step"], 3)

    def test_load_lhotse_cuts_uses_indexed_true_when_index_sidecars_exist(self):
        import lhotse

        with tempfile.TemporaryDirectory() as tmpdir:
            shar_dir = os.path.join(tmpdir, "shar")
            os.makedirs(shar_dir, exist_ok=True)
            with open(os.path.join(shar_dir, "cuts.000000.jsonl.idx"), "wb") as fh:
                fh.write(b"idx")

            calls = []

            def _fake_from_shar(*, indexed=False, **kwargs):
                calls.append(("shar", indexed, kwargs))
                return SimpleNamespace(trim_to_supervisions=lambda **kw: None)

            with mock.patch.object(lhotse.CutSet, "from_shar", _fake_from_shar):
                load_lhotse_cuts(shar_dir=shar_dir)
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0][1])

            cuts_file = os.path.join(tmpdir, "cuts.jsonl")
            with open(cuts_file, "w", encoding="utf-8") as fh:
                fh.write("")
            with open(f"{cuts_file}.idx", "wb") as fh:
                fh.write(b"idx")

            file_calls = []

            def _fake_from_file(path, *, indexed=False):
                file_calls.append((path, indexed))
                return "indexed_cuts"

            with mock.patch.object(lhotse.CutSet, "from_file", _fake_from_file):
                res = load_lhotse_cuts(cuts_path=cuts_file)
            self.assertEqual(res, "indexed_cuts")
            self.assertEqual(file_calls, [(cuts_file, True)])

    def test_build_hf_file_source_routes_http_urls_through_resilient_pipe(self):
        from lhotse.serialization import extension_contains
        from turboctc.data.lhotse import _build_hf_file_source

        def _https_url(repo_id, filename, repo_type="dataset", revision="main"):
            return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{filename}"

        public_tar = _build_hf_file_source(
            "user/repo", "gs2/recording.000000.tar", "main", False, _https_url
        )
        private_gz = _build_hf_file_source(
            "user/repo", "gs2/cuts.000000.jsonl.gz", "main", True, _https_url
        )
        self.assertTrue(public_tar.startswith("pipe:"))
        self.assertIn("--hf-repo user/repo", public_tar)
        self.assertIn("--hf-file gs2/recording.000000.tar", public_tar)
        self.assertIn("--stream-hf-url", public_tar)
        self.assertTrue(extension_contains(".tar", public_tar))
        self.assertTrue(private_gz.startswith("pipe:"))
        self.assertTrue(extension_contains(".gz", private_gz))

        local_tar = _build_hf_file_source(
            "user/repo", "gs2/recording.000000.tar", "main", False,
            lambda repo_id, filename, **kw: f"/tmp/{filename}",
        )
        self.assertEqual(local_tar, "/tmp/gs2/recording.000000.tar")

    def test_resumable_http_stream_recovers_from_incomplete_read_with_range(self):
        import http.client
        import urllib.request
        from turboctc.data.lhotse import _CrossHostSafeRedirectHandler, _ResumableHTTPStream

        payload = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        seen_offsets = []

        class _FakeResp:
            def __init__(self, data: bytes, status: int, headers: dict, fail_after: int = -1, exc=None):
                self._data = data
                self._pos = 0
                self.status = status
                self.headers = headers
                self._fail_after = fail_after
                self._exc = exc

            def read(self, n: int = -1) -> bytes:
                if self._fail_after >= 0 and self._pos >= self._fail_after:
                    raise self._exc
                end = len(self._data) if n < 0 else min(len(self._data), self._pos + n)
                if self._fail_after >= 0:
                    end = min(end, self._fail_after)
                chunk = self._data[self._pos : end]
                self._pos = end
                return chunk

            def close(self) -> None:
                pass

        def _flaky_opener(url: str, headers: dict, offset: int, timeout: float):
            seen_offsets.append(offset)
            call_idx = len(seen_offsets)
            if call_idx == 1:
                return _FakeResp(
                    payload,
                    200,
                    {"Content-Length": str(len(payload))},
                    fail_after=10,
                    exc=http.client.IncompleteRead(b"", len(payload) - 10),
                )
            if call_idx == 2:
                return _FakeResp(
                    payload[offset:],
                    206,
                    {"Content-Range": f"bytes {offset}-{len(payload) - 1}/{len(payload)}"},
                    fail_after=12,
                    exc=ConnectionResetError("reset mid-shard"),
                )
            return _FakeResp(
                payload[offset:],
                206,
                {"Content-Range": f"bytes {offset}-{len(payload) - 1}/{len(payload)}"},
            )

        stream = _ResumableHTTPStream(
            "https://huggingface.co/datasets/u/r/resolve/main/recording.000000.tar",
            headers={"Authorization": "Bearer secret"},
            max_retries=5,
            backoff_base_sec=0.0,
            opener_fn=_flaky_opener,
            sleep_fn=lambda _: None,
        )
        received = b""
        while True:
            chunk = stream.read(7)
            if not chunk:
                break
            received += chunk
        stream.close()
        self.assertEqual(received, payload)
        self.assertEqual(seen_offsets, [0, 10, 22])

        # Cross-host redirect drops Authorization while preserving Range
        handler = _CrossHostSafeRedirectHandler()
        orig_req = urllib.request.Request(
            "https://huggingface.co/datasets/u/r/resolve/main/x.tar",
            headers={"Authorization": "Bearer tok", "Range": "bytes=100-"},
        )
        redir_req = handler.redirect_request(
            orig_req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/signed/x.tar"
        )
        self.assertIsNotNone(redir_req)
        self.assertNotIn("Authorization", redir_req.headers)
        self.assertEqual(redir_req.headers.get("Range"), "bytes=100-")

    def test_hf_rolling_cache_resumes_partial_evicts_lru_and_reuses_completed_shard(self):
        import hashlib
        from turboctc.data.lhotse import (
            _download_or_open_cached_hf_url,
            _sanitize_cache_basename,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            url1 = "https://huggingface.co/datasets/u/r/resolve/main/recording.000000.tar"
            url2 = "https://huggingface.co/datasets/u/r/resolve/main/recording.000001.tar"
            url_cuts = "https://huggingface.co/datasets/u/r/resolve/main/cuts.000000.jsonl.gz"

            data1 = b"A" * 600
            data2 = b"B" * 600
            data_cuts = b"C" * 100
            payloads = {url1: data1, url2: data2, url_cuts: data_cuts}
            opener_calls = []

            class _MemResp:
                def __init__(self, buf: bytes, status: int, headers: dict):
                    self._buf = buf
                    self._pos = 0
                    self.status = status
                    self.headers = headers

                def read(self, n: int = -1) -> bytes:
                    end = len(self._buf) if n < 0 else min(len(self._buf), self._pos + n)
                    out = self._buf[self._pos : end]
                    self._pos = end
                    return out

                def close(self) -> None:
                    pass

            def _opener(url: str, headers: dict, offset: int, timeout: float):
                opener_calls.append((url, offset))
                full = payloads[url]
                if offset > 0:
                    return _MemResp(
                        full[offset:],
                        206,
                        {"Content-Range": f"bytes {offset}-{len(full) - 1}/{len(full)}"},
                    )
                return _MemResp(full, 200, {"Content-Length": str(len(full))})

            # Seed an incomplete .part file for url1 and verify resume from offset=250
            digest1 = hashlib.sha256(url1.encode("utf-8")).hexdigest()[:20]
            part1 = os.path.join(tmpdir, f"{digest1}_{_sanitize_cache_basename(url1)}.part")
            with open(part1, "wb") as fh:
                fh.write(data1[:250])

            fh1 = _download_or_open_cached_hf_url(
                url1, {}, cache_dir=tmpdir, max_cache_bytes=800, min_free_bytes=0,
                timeout=10.0, max_retries=2, opener_fn=_opener,
            )
            self.assertIsNotNone(fh1)
            self.assertEqual(fh1.read(), data1)
            fh1.close()
            self.assertEqual(opener_calls, [(url1, 250)])

            # Second access is a cache hit (no new HTTP request)
            fh1_again = _download_or_open_cached_hf_url(
                url1, {}, cache_dir=tmpdir, max_cache_bytes=800, min_free_bytes=0,
                timeout=10.0, max_retries=2, opener_fn=_opener,
            )
            self.assertEqual(fh1_again.read(), data1)
            fh1_again.close()
            self.assertEqual(len(opener_calls), 1)

            # Cache cuts manifest (100B) then shard 2 (600B); total 600+100+600 > 800B -> evicts old .tar (url1) while keeping cuts
            fh_c = _download_or_open_cached_hf_url(
                url_cuts, {}, cache_dir=tmpdir, max_cache_bytes=800, min_free_bytes=0,
                timeout=10.0, max_retries=2, opener_fn=_opener,
            )
            fh_c.close()
            fh2 = _download_or_open_cached_hf_url(
                url2, {}, cache_dir=tmpdir, max_cache_bytes=800, min_free_bytes=0,
                timeout=10.0, max_retries=2, opener_fn=_opener,
            )
            self.assertEqual(fh2.read(), data2)
            fh2.close()

            cached_names = [fn for fn in os.listdir(tmpdir) if not fn.endswith(".lock")]
            self.assertFalse(any("recording.000000.tar" in fn for fn in cached_names))
            self.assertTrue(any("recording.000001.tar" in fn for fn in cached_names))
            self.assertTrue(any("cuts.000000.jsonl.gz" in fn for fn in cached_names))

    def test_build_lhotse_dataloader_estimates_bins_without_reading_recording_tars(self):
        import lhotse
        from lhotse.shar.readers.tar import TarIterator

        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000
            raw_dir = os.path.join(tmpdir, "raw")
            cuts_list = []
            for i in range(6):
                wav_path = os.path.join(raw_dir, f"utt_{i}.wav")
                _write_sine_wav(wav_path, 1.0 + 0.1 * i, sr=sr)
                rec = lhotse.Recording.from_file(wav_path, recording_id=f"utt_{i}")
                sup = lhotse.SupervisionSegment(
                    id=f"utt_{i}",
                    recording_id=f"utt_{i}",
                    start=0.0,
                    duration=rec.duration,
                    channel=0,
                    language="id",
                    text=f"halo dunia {i}",
                )
                cuts_list.append(
                    lhotse.MonoCut(
                        id=f"utt_{i}",
                        start=0.0,
                        duration=rec.duration,
                        channel=0,
                        recording=rec,
                        supervisions=[sup],
                    )
                )

            shar_dir = os.path.join(tmpdir, "shar")
            export_lhotse_shar(
                cuts=lhotse.CutSet.from_cuts(cuts_list),
                output_dir=shar_dir,
                audio_format="flac",
                shard_size=2,
            )
            tok_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm"),
                vocab_size=32,
                shar_dir=shar_dir,
            )
            tok = IndonesianBPETokenizer(tok_path)

            with mock.patch.object(
                TarIterator,
                "__iter__",
                side_effect=AssertionError("recording tar should not be opened during sampler init"),
            ):
                loader, sampler = build_lhotse_dataloader(
                    shar_dir=shar_dir,
                    max_duration=10.0,
                    tokenizer=tok,
                    min_duration_sec=0.5,
                    max_duration_sec=25.0,
                    num_buckets=3,
                    shuffle=False,
                    shuffle_shards=False,
                    num_workers=0,
                    pin_memory=False,
                )
            self.assertEqual(len(sampler.duration_bins), 2)
            batch = next(iter(loader))
            self.assertIn("waveforms", batch)

    def test_pipe_stream_hf_url_end_to_end_over_flaky_http_server(self):
        import http.server
        import threading
        import lhotse

        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000
            raw_dir = os.path.join(tmpdir, "raw")
            cuts_list = []
            for i in range(3):
                wav_path = os.path.join(raw_dir, f"utt_{i}.wav")
                _write_sine_wav(wav_path, 1.0 + 0.2 * i, sr=sr)
                rec = lhotse.Recording.from_file(wav_path, recording_id=f"utt_{i}")
                sup = lhotse.SupervisionSegment(
                    id=f"utt_{i}",
                    recording_id=f"utt_{i}",
                    start=0.0,
                    duration=rec.duration,
                    channel=0,
                    language="id",
                    text=f"uji stream tar {i}",
                )
                cuts_list.append(
                    lhotse.MonoCut(
                        id=f"utt_{i}",
                        start=0.0,
                        duration=rec.duration,
                        channel=0,
                        recording=rec,
                        supervisions=[sup],
                    )
                )

            shar_dir = os.path.join(tmpdir, "shar")
            export_lhotse_shar(
                cuts=lhotse.CutSet.from_cuts(cuts_list),
                output_dir=shar_dir,
                audio_format="flac",
                shard_size=10,
            )
            cuts_bytes = open(os.path.join(shar_dir, "cuts.000000.jsonl.gz"), "rb").read()
            tar_bytes = open(os.path.join(shar_dir, "recording.000000.tar"), "rb").read()
            files = {
                "/cuts.000000.jsonl.gz": cuts_bytes,
                "/recording.000000.tar": tar_bytes,
            }
            tar_requests = []

            class _FlakyRangeHandler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, format, *args):
                    pass

                def do_GET(self):
                    data = files.get(self.path)
                    if data is None:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    range_hdr = self.headers.get("Range")
                    start = 0
                    if range_hdr and range_hdr.startswith("bytes="):
                        start = int(range_hdr[6:].split("-", 1)[0])
                    if self.path == "/recording.000000.tar":
                        tar_requests.append(start)
                    body = data[start:]
                    if range_hdr:
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    else:
                        self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    # Drop the very first tar connection mid-transfer to force Range resume!
                    if self.path == "/recording.000000.tar" and len(tar_requests) == 1:
                        half = len(body) // 2
                        self.wfile.write(body[:half])
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    self.wfile.write(body)
                    self.wfile.flush()

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyRangeHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cache_dir = os.path.join(tmpdir, "hf_cache")
            try:
                fake_hf = SimpleNamespace(
                    HfApi=lambda: SimpleNamespace(
                        dataset_info=lambda **kw: SimpleNamespace(private=False, gated=False),
                        list_repo_files=lambda **kw: ["cuts.000000.jsonl.gz", "recording.000000.tar"],
                    ),
                    hf_hub_download=lambda **kw: (_ for _ in ()).throw(FileNotFoundError("no index")),
                    hf_hub_url=lambda repo_id, filename, **kw: f"http://127.0.0.1:{port}/{filename}",
                    get_token=lambda: None,
                )
                with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hf}), mock.patch.dict(
                    os.environ,
                    {
                        "TURBOCTC_HF_SHAR_CACHE_DIR": cache_dir,
                        "TURBOCTC_HF_SHAR_MIN_FREE_GB": "0",
                    },
                ):
                    cuts = list(load_lhotse_cuts(shar_dir="hf://user/repo"))
                self.assertEqual(len(cuts), 3)
                self.assertGreaterEqual(len(tar_requests), 2)
                self.assertEqual(tar_requests[0], 0)
                self.assertGreater(tar_requests[1], 0)
                # Audio decodes cleanly from the resumed tar shard
                wav_out = cuts[0].load_audio()
                self.assertEqual(wav_out.shape[0], 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_hf_hub_fast_download_to_cache_and_cleanup(self):
        from turboctc.data.lhotse import _try_hf_hub_download_to_cache

        with tempfile.TemporaryDirectory() as tmpdir:
            cached_path = os.path.join(tmpdir, "abc123_recording.000000.tar")
            payload = b"TAR_BYTES_VIA_XET"

            def _fake_hf_hub_download(**kwargs):
                local_dir = kwargs["local_dir"]
                out = os.path.join(local_dir, kwargs["filename"])
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "wb") as fh:
                    fh.write(payload)
                return out

            fake_hf = SimpleNamespace(
                hf_hub_url=lambda **kw: "https://huggingface.co/datasets/u/r/resolve/main/gs2/recording.000000.tar",
                get_hf_file_metadata=lambda url: SimpleNamespace(size=len(payload)),
                hf_hub_download=_fake_hf_hub_download,
            )
            with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hf}), mock.patch(
                "turboctc.data.lhotse.hf_cache._should_use_hf_hub_fast_download",
                return_value=True,
            ):
                ok = _try_hf_hub_download_to_cache(
                    hf_repo="u/r",
                    hf_file="gs2/recording.000000.tar",
                    hf_revision="main",
                    cache_dir=tmpdir,
                    cached_path=cached_path,
                    max_cache_bytes=1024 * 1024,
                    min_free_bytes=0,
                    keep_paths={cached_path},
                )
            self.assertTrue(ok)
            self.assertTrue(os.path.isfile(cached_path))
            with open(cached_path, "rb") as fh:
                self.assertEqual(fh.read(), payload)
            # Staging dir was cleaned up
            self.assertEqual(os.listdir(tmpdir), ["abc123_recording.000000.tar"])

    def test_lhotse_module_cli_emits_no_runpy_runtime_warning(self):
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-m", "turboctc.data.lhotse", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"stderr={proc.stderr!r} stdout={proc.stdout!r}",
        )
        self.assertIn("--stream-hf-url", proc.stdout)

    def test_hf_shar_cache_settings_default_max_gb_is_9(self):
        from turboctc.data.lhotse import _get_hf_shar_cache_settings

        env_without_override = {
            k: v for k, v in os.environ.items() if k != "TURBOCTC_HF_SHAR_CACHE_MAX_GB"
        }
        with mock.patch.dict(os.environ, env_without_override, clear=True):
            use_cache, _, max_cache_bytes, _, _, _ = _get_hf_shar_cache_settings()
        self.assertTrue(use_cache)
        self.assertEqual(max_cache_bytes, 9 * (1024 ** 3))

    def test_hf_shar_parallel_background_prefetch_ahead_across_shards(self):
        import http.server
        import threading
        import time
        import lhotse

        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000
            raw_dir = os.path.join(tmpdir, "raw")
            cuts_list = []
            for i in range(6):
                wav_path = os.path.join(raw_dir, f"utt_{i}.wav")
                _write_sine_wav(wav_path, 0.8 + 0.1 * i, sr=sr)
                rec = lhotse.Recording.from_file(wav_path, recording_id=f"utt_{i}")
                sup = lhotse.SupervisionSegment(
                    id=f"utt_{i}",
                    recording_id=f"utt_{i}",
                    start=0.0,
                    duration=rec.duration,
                    channel=0,
                    language="id",
                    text=f"uji prefetch shard {i}",
                )
                cuts_list.append(
                    lhotse.MonoCut(
                        id=f"utt_{i}",
                        start=0.0,
                        duration=rec.duration,
                        channel=0,
                        recording=rec,
                        supervisions=[sup],
                    )
                )

            shar_dir = os.path.join(tmpdir, "shar")
            export_lhotse_shar(
                cuts=lhotse.CutSet.from_cuts(cuts_list),
                output_dir=shar_dir,
                audio_format="flac",
                shard_size=2,
            )
            files = {}
            repo_files = []
            for fname in sorted(os.listdir(shar_dir)):
                if fname.startswith(("cuts.", "recording.")):
                    repo_files.append(fname)
                    with open(os.path.join(shar_dir, fname), "rb") as fh:
                        files[f"/{fname}"] = fh.read()

            tar_requests = {}
            req_lock = threading.Lock()
            shard1_tar_cached_ev = threading.Event()

            class _CountingHandler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, format, *args):
                    pass

                def do_GET(self):
                    data = files.get(self.path)
                    if data is None:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if self.path.startswith("/recording."):
                        with req_lock:
                            tar_requests[self.path] = tar_requests.get(self.path, 0) + 1
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    self.wfile.flush()
                    if self.path == "/recording.000001.tar":
                        shard1_tar_cached_ev.set()

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CountingHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cache_dir = os.path.join(tmpdir, "hf_cache")
            try:
                fake_hf = SimpleNamespace(
                    HfApi=lambda: SimpleNamespace(
                        dataset_info=lambda **kw: SimpleNamespace(private=False, gated=False),
                        list_repo_files=lambda **kw: list(repo_files),
                    ),
                    hf_hub_download=lambda **kw: (_ for _ in ()).throw(FileNotFoundError("no index")),
                    hf_hub_url=lambda repo_id, filename, **kw: f"http://127.0.0.1:{port}/{filename}",
                    get_token=lambda: None,
                )
                with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hf}), mock.patch.dict(
                    os.environ,
                    {
                        "TURBOCTC_HF_SHAR_CACHE_DIR": cache_dir,
                        "TURBOCTC_HF_SHAR_MIN_FREE_GB": "0",
                        "TURBOCTC_HF_SHAR_PREFETCH": "2",
                    },
                ):
                    cut_set = load_lhotse_cuts(
                        shar_dir="hf://user/repo",
                        shuffle_shards=False,
                        stateful_shuffle=False,
                    )
                    it = iter(cut_set)
                    first_cut = next(it)
                    self.assertEqual(first_cut.id, "utt_0")
                    # While still on shard 0, background prefetcher downloads shard 1 & 2!
                    self.assertTrue(
                        shard1_tar_cached_ev.wait(timeout=5.0),
                        "Expected shard 1 tar to be prefetched in background while reading shard 0",
                    )
                    # Give background thread a brief moment to finish os.replace into cache_dir
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        cached_files = [f for f in os.listdir(cache_dir) if f.endswith("recording.000001.tar")]
                        if cached_files:
                            break
                        time.sleep(0.02)
                    self.assertTrue(
                        any(f.endswith("recording.000001.tar") for f in os.listdir(cache_dir))
                    )

                    rest = list(it)
                    all_cuts = [first_cut] + rest
                    self.assertEqual([c.id for c in all_cuts], [f"utt_{i}" for i in range(6)])
                    for c in all_cuts:
                        self.assertEqual(c.load_audio().shape[0], 1)

                # Each shard tar should only be fetched once over HTTP (subsequent read hits cache).
                self.assertEqual(tar_requests.get("/recording.000000.tar"), 1)
                self.assertEqual(tar_requests.get("/recording.000001.tar"), 1)
                self.assertEqual(tar_requests.get("/recording.000002.tar"), 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_prefetching_hf_shar_cutset_shuffles_and_closes_cleanly_on_early_stop(self):
        from turboctc.data.lhotse import _PrefetchingHFSharCutSet

        cs = _PrefetchingHFSharCutSet(
            cut_sources=["pipe:echo a", "pipe:echo b", "pipe:echo c"],
            rec_sources=["pipe:echo r0", "pipe:echo r1", "pipe:echo r2"],
            shuffle_shards=True,
            stateful_shuffle=True,
            seed=42,
            prefetch_ahead=0,
        )
        order_e0 = cs._shard_order(0)
        order_e1 = cs._shard_order(1)
        self.assertEqual(sorted(order_e0), [0, 1, 2])
        self.assertEqual(sorted(order_e1), [0, 1, 2])
        self.assertEqual(cs._shard_order(0), order_e0)

    def test_suppress_hf_hub_output_respects_quiet_flag(self):
        from turboctc.data.lhotse import _is_hf_shar_quiet, _suppress_hf_hub_output

        calls = []
        fake_hf = SimpleNamespace(
            constants=SimpleNamespace(HF_HUB_DISABLE_PROGRESS_BARS=None),
            utils=SimpleNamespace(disable_progress_bars=lambda: calls.append("disable_pb")),
            logging=SimpleNamespace(set_verbosity_error=lambda: calls.append("set_err")),
        )
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("TURBOCTC_HF_SHAR_QUIET", "HF_HUB_DISABLE_PROGRESS_BARS", "HF_HUB_VERBOSITY")
        }
        with mock.patch.dict(os.environ, base_env, clear=True):
            self.assertTrue(_is_hf_shar_quiet())
            _suppress_hf_hub_output(fake_hf)
            self.assertEqual(os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS"), "1")
            self.assertEqual(os.environ.get("HF_HUB_VERBOSITY"), "error")
            self.assertEqual(calls, ["disable_pb", "set_err"])

        calls.clear()
        with mock.patch.dict(os.environ, {**base_env, "TURBOCTC_HF_SHAR_QUIET": "0"}, clear=True):
            self.assertFalse(_is_hf_shar_quiet())
            _suppress_hf_hub_output(fake_hf)
            self.assertIsNone(os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS"))
            self.assertEqual(calls, [])

    def test_augment_shar_multi_turn_distinct_groups_and_stage1_dataloader(self):
        from turboctc.prepare.lhotse import augment_shar_multi_turn

        with tempfile.TemporaryDirectory() as tmpdir:
            def _make_shar(name: str, prefix: str, dataset_tag: str, texts: list[str]) -> str:
                cuts = []
                wav_dir = os.path.join(tmpdir, f"raw_{name}")
                lhotse, _ = __import__("turboctc.data.lhotse", fromlist=["_require_lhotse"])._require_lhotse()
                for idx, txt in enumerate(texts):
                    utt_id = f"{prefix}-{idx}"
                    wav_path = os.path.join(wav_dir, f"{utt_id}.wav")
                    _write_sine_wav(wav_path, 2.0, sr=16000)
                    rec = lhotse.Recording.from_file(wav_path, recording_id=utt_id)
                    sup = lhotse.SupervisionSegment(
                        id=utt_id,
                        recording_id=utt_id,
                        start=0.0,
                        duration=2.0,
                        channel=0,
                        language="id",
                        text=txt,
                    )
                    cuts.append(
                        lhotse.MonoCut(
                            id=utt_id,
                            start=0.0,
                            duration=2.0,
                            channel=0,
                            recording=rec,
                            supervisions=[sup],
                            custom={"dataset": dataset_tag},
                        )
                    )
                shar_dir = os.path.join(tmpdir, name)
                export_lhotse_shar(
                    cuts=lhotse.CutSet.from_cuts(cuts),
                    output_dir=shar_dir,
                    audio_format="flac",
                    shard_size=10,
                )
                return shar_dir

            shar_a = _make_shar(
                "shar_a",
                "spkA",
                "corpus_a",
                ["Selamat pagi, semua!", "Kita mulai diskusi hari ini.", "Apakah suara saya jelas?", "Bagus sekali."],
            )
            shar_b = _make_shar(
                "shar_b",
                "spkB",
                "corpus_b",
                ["Halo, terdengar jelas.", "Saya setuju dengan idemu.", "Mari kita lanjutkan.", "Terima kasih banyak."],
            )

            out_shar = os.path.join(tmpdir, "shar_multi_turn")
            stats = augment_shar_multi_turn(
                shar_dir=f"{shar_a},{shar_b}",
                output_dir=out_shar,
                min_turns=2,
                max_turns=3,
                min_turn_duration_sec=0.5,
                max_turn_duration_sec=10.0,
                min_duration_sec=1.0,
                max_duration_sec=25.0,
                gap_sec_range=(0.15, 0.3),
                text_mode="pnc",
                shard_size=4,
                seed=42,
            )
            self.assertGreaterEqual(stats["kept_cuts"], 2)
            self.assertTrue(any(f.startswith("cuts.") for f in os.listdir(out_shar)))
            self.assertTrue(any(f.startswith("recording.") and f.endswith(".tar") for f in os.listdir(out_shar)))

            out_cuts = list(load_lhotse_cuts(shar_dir=out_shar))
            self.assertEqual(len(out_cuts), stats["kept_cuts"])
            for cut in out_cuts:
                self.assertGreaterEqual(len(cut.supervisions), 2)
                self.assertLessEqual(len(cut.supervisions), 3)
                self.assertLessEqual(cut.duration, 25.0)
                arr = cut.load_audio()
                self.assertGreater(arr.shape[-1], 16000)
                turns_meta = cut.custom.get("turns", [])
                self.assertEqual(len(turns_meta), len(cut.supervisions))
                for idx in range(1, len(turns_meta)):
                    self.assertNotEqual(turns_meta[idx]["source_group"], turns_meta[idx - 1]["source_group"])

            tok_path = train_tokenizer_from_lhotse(
                output_prefix=os.path.join(tmpdir, "spm_mt"),
                vocab_size=36,
                shar_dir=out_shar,
                text_mode="pnc",
            )
            tok = IndonesianBPETokenizer(tok_path)
            loader, _ = build_lhotse_dataloader(
                shar_dir=out_shar,
                max_duration=180.0,
                min_duration_sec=1.0,
                max_duration_sec=25.0,
                tokenizer=tok,
                text_mode="pnc",
                num_workers=0,
                pin_memory=False,
            )
            batch = next(iter(loader))
            self.assertIn("waveforms", batch)
            self.assertIn("waveform_lengths", batch)
            self.assertIn("targets", batch)

    def test_augment_shar_multi_turn_max_hours_multipass_and_edge_cases(self):
        from turboctc.prepare.lhotse import augment_shar_multi_turn

        with tempfile.TemporaryDirectory() as tmpdir:
            lhotse, _ = __import__("turboctc.data.lhotse", fromlist=["_require_lhotse"])._require_lhotse()
            cuts = []
            for idx in range(2):
                utt_id = f"same-{idx}"
                wav_path = os.path.join(tmpdir, "raw", f"{utt_id}.wav")
                _write_sine_wav(wav_path, 2.0, sr=16000)
                rec = lhotse.Recording.from_file(wav_path, recording_id=utt_id)
                sup = lhotse.SupervisionSegment(
                    id=utt_id,
                    recording_id=utt_id,
                    start=0.0,
                    duration=2.0,
                    channel=0,
                    language="id",
                    text=f"kalimat ke {idx}",
                )
                cuts.append(
                    lhotse.MonoCut(
                        id=utt_id,
                        start=0.0,
                        duration=2.0,
                        channel=0,
                        recording=rec,
                        supervisions=[sup],
                        custom={"dataset": "single_src"},
                    )
                )
            shar_single = os.path.join(tmpdir, "shar_single")
            export_lhotse_shar(
                cuts=lhotse.CutSet.from_cuts(cuts),
                output_dir=shar_single,
                audio_format="flac",
                shard_size=10,
            )

            out_cap = os.path.join(tmpdir, "shar_capped")
            target_hours = 14.0 / 3600.0
            stats = augment_shar_multi_turn(
                shar_dir=shar_single,
                output_dir=out_cap,
                min_turns=2,
                max_turns=2,
                min_turn_duration_sec=0.5,
                max_turn_duration_sec=10.0,
                min_duration_sec=1.0,
                max_duration_sec=25.0,
                gap_sec_range=(0.1, 0.2),
                max_hours=target_hours,
                text_mode="lowercase",
                seed=7,
            )
            self.assertGreaterEqual(stats["passes_completed"], 2)
            self.assertGreaterEqual(stats["kept_cuts"], 3)
            self.assertLessEqual(stats["kept_hours"], target_hours + 1e-4)

            loaded_ids = [c.id for c in load_lhotse_cuts(shar_dir=out_cap)]
            self.assertEqual(len(loaded_ids), len(set(loaded_ids)))

            # Empty/all-filtered source Shar must terminate cleanly without looping
            out_empty = os.path.join(tmpdir, "shar_empty")
            empty_stats = augment_shar_multi_turn(
                shar_dir=shar_single,
                output_dir=out_empty,
                min_turn_duration_sec=5.0,
                max_turn_duration_sec=10.0,
                max_hours=10.0 / 3600.0,
            )
            self.assertEqual(empty_stats["kept_cuts"], 0)
            self.assertEqual(empty_stats["kept_hours"], 0.0)

            # Impossible multi-turn duration target must terminate cleanly
            out_impossible = os.path.join(tmpdir, "shar_impossible")
            imp_stats = augment_shar_multi_turn(
                shar_dir=shar_single,
                output_dir=out_impossible,
                min_turns=2,
                max_turns=2,
                min_turn_duration_sec=0.5,
                max_turn_duration_sec=3.0,
                min_duration_sec=1.0,
                max_duration_sec=3.0,
                max_hours=10.0 / 3600.0,
            )
            self.assertEqual(imp_stats["kept_cuts"], 0)
            self.assertLessEqual(imp_stats["passes_completed"], 2)

    def test_cli_augment_multi_turn(self):
        import contextlib
        import sys
        from turboctc.prepare.lhotse import cli as lhotse_cli

        with tempfile.TemporaryDirectory() as tmpdir:
            lhotse, _ = __import__("turboctc.data.lhotse", fromlist=["_require_lhotse"])._require_lhotse()
            cuts = []
            for idx, prefix in enumerate(("spkX", "spkY")):
                utt_id = f"{prefix}-{idx}"
                wav_path = os.path.join(tmpdir, "raw", f"{utt_id}.wav")
                _write_sine_wav(wav_path, 2.0, sr=16000)
                rec = lhotse.Recording.from_file(wav_path, recording_id=utt_id)
                sup = lhotse.SupervisionSegment(
                    id=utt_id,
                    recording_id=utt_id,
                    start=0.0,
                    duration=2.0,
                    channel=0,
                    language="id",
                    text=f"Halo dunia {idx}.",
                )
                cuts.append(
                    lhotse.MonoCut(
                        id=utt_id,
                        start=0.0,
                        duration=2.0,
                        channel=0,
                        recording=rec,
                        supervisions=[sup],
                    )
                )
            shar_in = os.path.join(tmpdir, "shar_in")
            export_lhotse_shar(lhotse.CutSet.from_cuts(cuts), output_dir=shar_in, audio_format="flac", shard_size=10)

            out_dir = os.path.join(tmpdir, "cli_mt_out")
            buf = io.StringIO()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "turboctc.prepare.lhotse",
                    "augment-multi-turn",
                    "--shar_dir",
                    shar_in,
                    "--output_dir",
                    out_dir,
                    "--min_turns",
                    "2",
                    "--max_turns",
                    "2",
                    "--max_duration",
                    "25.0",
                    "--max_hours",
                    str(10.0 / 3600.0),
                    "--text_mode",
                    "pnc",
                ],
            ), contextlib.redirect_stdout(buf):
                lhotse_cli.main()
            payload = json.loads(buf.getvalue().strip())
            self.assertGreaterEqual(payload["kept_cuts"], 2)
            self.assertTrue(any(f.startswith("cuts.") for f in os.listdir(out_dir)))

    def test_augment_shar_multi_turn_bounded_pool_and_sample_rate_wav(self):
        from turboctc.prepare.lhotse import augment_shar_multi_turn

        with tempfile.TemporaryDirectory() as tmpdir:
            lhotse, _ = __import__("turboctc.data.lhotse", fromlist=["_require_lhotse"])._require_lhotse()

            # Build Shar with 20 unpairable 9.0s cuts + 6 pairable 2.0s cuts (min_turns=3, max_duration=25.0 -> 3*9=27 > 25)
            cuts_mixed = []
            for idx in range(26):
                dur = 9.0 if idx < 20 else 2.0
                utt_id = f"pool{idx % 4}-{idx}"
                wav_path = os.path.join(tmpdir, "raw_pool", f"{utt_id}.wav")
                _write_sine_wav(wav_path, dur, sr=8000)
                rec = lhotse.Recording.from_file(wav_path, recording_id=utt_id)
                sup = lhotse.SupervisionSegment(
                    id=utt_id,
                    recording_id=utt_id,
                    start=0.0,
                    duration=dur,
                    channel=0,
                    language="id",
                    text=f"giliran ke {idx}",
                )
                cuts_mixed.append(
                    lhotse.MonoCut(id=utt_id, start=0.0, duration=dur, channel=0, recording=rec, supervisions=[sup])
                )

            shar_pool = os.path.join(tmpdir, "shar_pool")
            export_lhotse_shar(lhotse.CutSet.from_cuts(cuts_mixed), output_dir=shar_pool, audio_format="flac", shard_size=50)

            out_8k_flac = os.path.join(tmpdir, "out_8k_flac")
            stats_flac = augment_shar_multi_turn(
                shar_dir=shar_pool,
                output_dir=out_8k_flac,
                audio_format="flac",
                sample_rate=8000,
                min_turns=3,
                max_turns=3,
                min_turn_duration_sec=0.5,
                max_turn_duration_sec=10.0,
                min_duration_sec=1.0,
                max_duration_sec=25.0,
                pool_size=16,
                shuffle_shards=False,
                text_mode="lowercase",
                seed=42,
            )
            self.assertGreaterEqual(stats_flac["kept_cuts"], 2)
            self.assertGreater(stats_flac["evicted_pool_cuts"], 0)
            loaded_8k = list(load_lhotse_cuts(shar_dir=out_8k_flac))
            for c in loaded_8k:
                self.assertEqual(c.sampling_rate, 8000)

            out_wav = os.path.join(tmpdir, "out_wav")
            stats_wav = augment_shar_multi_turn(
                shar_dir=shar_pool,
                output_dir=out_wav,
                audio_format="wav",
                sample_rate=16000,
                min_turns=2,
                max_turns=2,
                min_turn_duration_sec=0.5,
                max_turn_duration_sec=10.0,
                min_duration_sec=1.0,
                max_duration_sec=25.0,
                pool_size=16,
                text_mode="lowercase",
                seed=42,
            )
            self.assertGreaterEqual(stats_wav["kept_cuts"], 2)
            loaded_wav = list(load_lhotse_cuts(shar_dir=out_wav))
            self.assertEqual(loaded_wav[0].sampling_rate, 16000)
            self.assertGreater(loaded_wav[0].load_audio().shape[-1], 16000)

    def test_augment_shar_noise_musan_noise_and_music_unique_ids_and_hf_prefix(self):
        from turboctc.prepare.lhotse import augment_shar_noise

        with tempfile.TemporaryDirectory() as tmpdir:
            lhotse, _ = __import__("turboctc.data.lhotse", fromlist=["_require_lhotse"])._require_lhotse()
            sr = 16000
            t = np.arange(sr * 2, dtype=np.float32) / sr
            clean_wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

            cuts = []
            for idx in range(2):
                utt_id = f"base-{idx}"
                wav_path = os.path.join(tmpdir, "raw_speech", f"{utt_id}.wav")
                os.makedirs(os.path.dirname(wav_path), exist_ok=True)
                sf.write(wav_path, clean_wav, sr)
                rec = lhotse.Recording.from_file(wav_path, recording_id=utt_id)
                sup = lhotse.SupervisionSegment(
                    id=utt_id,
                    recording_id=utt_id,
                    start=0.0,
                    duration=2.0,
                    channel=0,
                    language="id",
                    text=f"Halo Indonesia {idx}.",
                )
                cuts.append(
                    lhotse.MonoCut(
                        id=utt_id,
                        start=0.0,
                        duration=2.0,
                        channel=0,
                        recording=rec,
                        supervisions=[sup],
                        custom={"dataset": "gs2_id"},
                    )
                )

            shar_in = os.path.join(tmpdir, "shar_basic")
            export_lhotse_shar(lhotse.CutSet.from_cuts(cuts), output_dir=shar_in, audio_format="flac", shard_size=10)

            musan_root = os.path.join(tmpdir, "musan")
            os.makedirs(os.path.join(musan_root, "noise"), exist_ok=True)
            os.makedirs(os.path.join(musan_root, "music"), exist_ok=True)
            rng_np = np.random.default_rng(9)
            sf.write(
                os.path.join(musan_root, "noise", "n0.wav"),
                (0.2 * rng_np.standard_normal(sr * 3)).astype(np.float32),
                sr,
            )
            sf.write(
                os.path.join(musan_root, "music", "m0.wav"),
                (0.2 * np.sin(2.0 * np.pi * 523.25 * np.arange(sr * 3, dtype=np.float32) / sr)).astype(np.float32),
                sr,
            )

            remote_root = os.path.join(tmpdir, "remote_hf")
            os.makedirs(remote_root, exist_ok=True)

            def _mirror_upload(local_path: str, path_in_repo: str) -> None:
                dest = os.path.join(remote_root, path_in_repo)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(local_path, dest)

            out_dir = os.path.join(tmpdir, "shar_noise_out")
            uploader = HFShardUploader(
                repo_id="user/indo-asr-shar",
                base_dir=out_dir,
                delete_after_upload=False,
                max_pending=2,
                path_prefix="noise_300h",
                upload_fn=_mirror_upload,
            )
            target_hours = 10.0 / 3600.0
            stats = augment_shar_noise(
                shar_dir=shar_in,
                output_dir=out_dir,
                musan_dir=musan_root,
                musan_subsets=("noise", "music"),
                max_hours=target_hours,
                shard_size=2,
                snr_range=(0.0, 20.0),
                text_mode="pnc",
                seed=11,
                uploader=uploader,
            )
            self.assertGreaterEqual(stats["passes_completed"], 2)
            self.assertGreaterEqual(stats["kept_cuts"], 3)
            self.assertLessEqual(stats["kept_hours"], target_hours + 1e-4)

            hf_noise_dir = os.path.join(remote_root, "noise_300h")
            self.assertTrue(os.path.exists(os.path.join(hf_noise_dir, "shar_index.json")))
            self.assertTrue(any(f.startswith("cuts.") for f in os.listdir(hf_noise_dir)))

            out_cuts = list(load_lhotse_cuts(shar_dir=out_dir))
            cut_ids = [c.id for c in out_cuts]
            self.assertEqual(len(cut_ids), len(set(cut_ids)))
            seen_sources = set()
            for cut in out_cuts:
                self.assertTrue(cut.id.startswith("ns_"))
                self.assertFalse(cut.id.startswith("mt_"))
                seen_sources.add(cut.custom["noise_source"])
                self.assertGreaterEqual(cut.custom["snr_db"], 0.0)
                self.assertLessEqual(cut.custom["snr_db"], 20.0)
                arr = cut.load_audio().reshape(-1)
                self.assertLessEqual(float(np.abs(arr).max()), 0.99 + 1e-5)
                self.assertFalse(np.allclose(arr, clean_wav, atol=1e-3))

            self.assertIn("musan_noise", seen_sources)
            self.assertIn("musan_music", seen_sources)

    def test_augment_shar_noise_validation_and_empty_source(self):
        from turboctc.prepare.lhotse import augment_shar_noise

        with tempfile.TemporaryDirectory() as tmpdir:
            lhotse, _ = __import__("turboctc.data.lhotse", fromlist=["_require_lhotse"])._require_lhotse()
            wav_path = os.path.join(tmpdir, "raw.wav")
            _write_sine_wav(wav_path, 2.0, sr=16000)
            rec = lhotse.Recording.from_file(wav_path, recording_id="u0")
            sup = lhotse.SupervisionSegment(id="u0", recording_id="u0", start=0.0, duration=2.0, text="halo dunia")
            shar_in = os.path.join(tmpdir, "shar_in")
            export_lhotse_shar(
                lhotse.CutSet.from_cuts([lhotse.MonoCut(id="u0", start=0.0, duration=2.0, channel=0, recording=rec, supervisions=[sup])]),
                output_dir=shar_in,
                audio_format="flac",
                shard_size=10,
            )

            with self.assertRaises(ValueError):
                augment_shar_noise(shar_dir=shar_in, output_dir=os.path.join(tmpdir, "o1"))

            empty_noise = os.path.join(tmpdir, "empty_noise")
            os.makedirs(empty_noise, exist_ok=True)
            with self.assertRaises(ValueError):
                augment_shar_noise(shar_dir=shar_in, output_dir=os.path.join(tmpdir, "o2"), musan_dir=empty_noise)

            noise_dir = os.path.join(tmpdir, "noise_ok")
            _write_sine_wav(os.path.join(noise_dir, "n.wav"), 2.0, sr=16000)

            empty_stats = augment_shar_noise(
                shar_dir=shar_in,
                output_dir=os.path.join(tmpdir, "o_empty"),
                noise_bank=noise_dir,
                min_duration_sec=10.0,
                max_duration_sec=20.0,
                max_hours=5.0 / 3600.0,
            )
            self.assertEqual(empty_stats["kept_cuts"], 0)

            out_off = os.path.join(tmpdir, "o_off")
            off_stats = augment_shar_noise(
                shar_dir=shar_in,
                output_dir=out_off,
                noise_bank=noise_dir,
                max_samples=1,
                shard_offset=5,
            )
            self.assertEqual(off_stats["kept_cuts"], 1)
            off_cuts = list(load_lhotse_cuts(shar_dir=out_off))
            self.assertTrue(off_cuts[0].id.startswith("ns_o0005_"))

    def test_cli_augment_noise(self):
        import contextlib
        import sys
        from turboctc.prepare.lhotse import cli as lhotse_cli

        with tempfile.TemporaryDirectory() as tmpdir:
            lhotse, _ = __import__("turboctc.data.lhotse", fromlist=["_require_lhotse"])._require_lhotse()
            wav_path = os.path.join(tmpdir, "raw", "u0.wav")
            _write_sine_wav(wav_path, 2.0, sr=16000)
            rec = lhotse.Recording.from_file(wav_path, recording_id="u0")
            sup = lhotse.SupervisionSegment(
                id="u0",
                recording_id="u0",
                start=0.0,
                duration=2.0,
                channel=0,
                language="id",
                text="Halo dunia.",
            )
            shar_in = os.path.join(tmpdir, "shar_in")
            export_lhotse_shar(
                lhotse.CutSet.from_cuts([lhotse.MonoCut(id="u0", start=0.0, duration=2.0, channel=0, recording=rec, supervisions=[sup])]),
                output_dir=shar_in,
                audio_format="flac",
                shard_size=10,
            )

            musan_dir = os.path.join(tmpdir, "musan")
            os.makedirs(os.path.join(musan_dir, "noise"), exist_ok=True)
            os.makedirs(os.path.join(musan_dir, "music"), exist_ok=True)
            _write_sine_wav(os.path.join(musan_dir, "noise", "n0.wav"), 2.0, sr=16000)
            _write_sine_wav(os.path.join(musan_dir, "music", "m0.wav"), 2.0, sr=16000)

            out_dir = os.path.join(tmpdir, "cli_noise_out")
            buf = io.StringIO()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "turboctc.prepare.lhotse",
                    "augment-noise",
                    "--shar_dir",
                    shar_in,
                    "--output_dir",
                    out_dir,
                    "--musan_dir",
                    musan_dir,
                    "--musan_subsets",
                    "noise",
                    "music",
                    "--max_hours",
                    str(6.0 / 3600.0),
                    "--text_mode",
                    "pnc",
                ],
            ), contextlib.redirect_stdout(buf):
                lhotse_cli.main()
            payload = json.loads(buf.getvalue().strip())
            self.assertGreaterEqual(payload["kept_cuts"], 2)
            self.assertTrue(any(f.startswith("cuts.") for f in os.listdir(out_dir)))

    def test_hf_shar_uri_shard_range_slicing(self):
        import sys
        from turboctc.data.lhotse.common import parse_hf_shar_uri, parse_hf_shar_uri_with_slice
        from turboctc.data.lhotse.hf_source import resolve_hf_shar_fields

        repo, sub, rev, slc = parse_hf_shar_uri_with_slice("hf://framadhita/indo-asr-shar/gs2[10:30]")
        self.assertEqual((repo, sub, rev), ("framadhita/indo-asr-shar", "gs2", "main"))
        self.assertEqual(slc, slice(10, 30))
        self.assertEqual(
            parse_hf_shar_uri("hf://framadhita/indo-asr-shar/gs2[:5]"),
            ("framadhita/indo-asr-shar", "gs2", "main"),
        )

        fake_files = [
            f"gs2/cuts.{i:06d}.jsonl.gz" for i in range(6)
        ] + [
            f"gs2/recording.{i:06d}.tar" for i in range(6)
        ]
        fake_api = mock.MagicMock()
        fake_api.list_repo_files.return_value = fake_files
        fake_hf = mock.MagicMock()
        fake_hf.HfApi.return_value = fake_api
        fake_hf.hf_hub_url.side_effect = lambda repo_id, filename, repo_type, revision: f"https://hf/{filename}"

        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            sources, _ = resolve_hf_shar_fields("hf://framadhita/indo-asr-shar/gs2[1:4]")
        self.assertEqual(len(sources["cuts"]), 3)
        self.assertEqual(len(sources["recording"]), 3)
        self.assertIn("cuts.000001.jsonl.gz", sources["cuts"][0])
        self.assertIn("cuts.000003.jsonl.gz", sources["cuts"][-1])

    def test_cli_export_hf_shar_generic_hf_flags_and_export(self):
        import contextlib
        import io
        import json
        import sys
        import types
        from turboctc.prepare.lhotse import cli as lhotse_cli
        from turboctc.prepare.lhotse.export_hf import _build_hf_sample_iterator

        class _FakeDS(list):
            column_names = ["id", "audio", "raw_transcription"]

            def cast_column(self, col, feat):
                return self

        fake_ds = _FakeDS(
            [
                {
                    "id": "fl_0",
                    "audio": {"array": np.ones(16000, dtype=np.float32) * 0.1, "sampling_rate": 16000},
                    "raw_transcription": "Podcast tech Jakarta 2026.",
                }
            ]
        )
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Audio = lambda sampling_rate=16000, decode=True: ("Audio", sampling_rate, decode)
        fake_datasets.load_dataset = lambda *args, **kwargs: fake_ds

        with self.assertRaises(ValueError):
            _build_hf_sample_iterator(source="hf", hf_dataset=None)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = os.path.join(tmpdir, "fleurs_shar")
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}), mock.patch.object(
                sys,
                "argv",
                [
                    "turboctc.prepare.lhotse",
                    "export-hf-shar",
                    "--source",
                    "hf",
                    "--hf_dataset",
                    "google/fleurs",
                    "--hf_config",
                    "id_id",
                    "--split",
                    "train",
                    "--hf_text_column",
                    "raw_transcription",
                    "--hf_dataset_name",
                    "fleurs_id",
                    "--hf_trust_remote_code",
                    "--hf_no_streaming",
                    "--output_dir",
                    out_dir,
                    "--text_mode",
                    "pnc",
                ],
            ), contextlib.redirect_stdout(buf):
                lhotse_cli.main()
            payload = json.loads(buf.getvalue().strip())
            self.assertEqual(payload["kept_cuts"], 1)
            cuts = list(load_lhotse_cuts(shar_dir=out_dir))
            self.assertEqual(cuts[0].supervisions[0].text, "Podcast tech Jakarta dua ribu dua puluh enam.")
            self.assertEqual(cuts[0].custom["dataset"], "fleurs_id")

    def test_cli_export_hf_shar_lemas_paired_tar_jsonl(self):
        import contextlib
        import io
        import json
        import sys
        import tarfile
        import types
        import wave
        from turboctc.prepare.lhotse import cli as lhotse_cli
        from turboctc.prepare.sources import _match_lemas_shard_pairs, iter_lemas_hf

        def _make_wav_bytes(sr: int = 16000, seconds: float = 1.0) -> bytes:
            buf = io.BytesIO()
            samples = np.zeros(int(sr * seconds), dtype=np.int16)
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmpdir:
            repo_files = [
                "train/en/en000.jsonl",
                "train/en/en000.tar.gz",
                "train/id/id000.jsonl",
                "train/id/id000.tar.gz",
                "train/id/id001.jsonl",
                "train/id/id001.tar.gz",
                "train/id/id002.jsonl",  # unmatched, should be ignored
            ]
            self.assertEqual(
                _match_lemas_shard_pairs(repo_files, split="train", config_name="id"),
                [
                    ("train/id/id000.jsonl", "train/id/id000.tar.gz"),
                    ("train/id/id001.jsonl", "train/id/id001.tar.gz"),
                ],
            )

            wav_bytes = _make_wav_bytes(16000, 1.0)
            for idx, (stem, entries) in enumerate(
                [
                    (
                        "id000",
                        [
                            {
                                "key": "id_train_553-18-2",
                                "audio": "id000/553-18-2.wav",
                                "dur": 1.0,
                                "txt": "MELAKUKAN KOMUNIKASI KEMBALI",
                            },
                            {
                                "key": "id_train_empty",
                                "audio": "id000/empty.wav",
                                "dur": 1.0,
                                "txt": "   ",
                            },
                            {
                                "key": "id_train_missing_tar",
                                "audio": "id000/missing.wav",
                                "dur": 1.0,
                                "txt": "TIDAK ADA DI TAR",
                            },
                        ],
                    ),
                    (
                        "id001",
                        [
                            {
                                "key": "id_train_900-1-1",
                                "audio": "id001/900-1-1.wav",
                                "dur": 1.0,
                                "txt": "KETERANGAN PARA SAKSI",
                            }
                        ],
                    ),
                ]
            ):
                shard_dir = os.path.join(tmpdir, "train", "id")
                os.makedirs(shard_dir, exist_ok=True)
                jpath = os.path.join(shard_dir, f"{stem}.jsonl")
                with open(jpath, "w", encoding="utf-8") as jf:
                    for row in entries:
                        jf.write(json.dumps(row) + "\n")
                tpath = os.path.join(shard_dir, f"{stem}.tar.gz")
                with tarfile.open(tpath, "w:gz") as tf:
                    if idx == 0:
                        info = tarfile.TarInfo(name="./id000/553-18-2.wav")
                        info.size = len(wav_bytes)
                        tf.addfile(info, io.BytesIO(wav_bytes))
                    else:
                        info = tarfile.TarInfo(name="id001/900-1-1.wav")
                        info.size = len(wav_bytes)
                        tf.addfile(info, io.BytesIO(wav_bytes))

            class _FakeHfApi:
                def list_repo_files(self, repo_id, repo_type="dataset"):
                    return repo_files

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = _FakeHfApi
            fake_hf.hf_hub_url = lambda repo_id, filename, repo_type="dataset": os.path.join(tmpdir, filename)

            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                sliced = list(iter_lemas_hf(hf_slice=(1, 2)))
                self.assertEqual([s["id"] for s in sliced], ["lemas_id_id_train_900-1-1"])

                skipped = iter_lemas_hf()
                skipped.skip_initial(1)
                self.assertEqual([s["id"] for s in skipped], ["lemas_id_id_train_900-1-1"])

                out_dir = os.path.join(tmpdir, "lemas_shar")
                buf = io.StringIO()
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "turboctc.prepare.lhotse",
                        "export-hf-shar",
                        "--source",
                        "lemas",
                        "--lemas_config",
                        "id",
                        "--split",
                        "train",
                        "--output_dir",
                        out_dir,
                        "--text_mode",
                        "lowercase",
                    ],
                ), contextlib.redirect_stdout(buf):
                    lhotse_cli.main()
                payload = json.loads(buf.getvalue().strip())
                self.assertEqual(payload["kept_cuts"], 2)
                cuts = sorted(load_lhotse_cuts(shar_dir=out_dir), key=lambda c: c.id)
                self.assertEqual([c.id for c in cuts], ["lemas_id_id_train_553-18-2", "lemas_id_id_train_900-1-1"])
                self.assertEqual(cuts[0].supervisions[0].text, "melakukan komunikasi kembali")
                self.assertEqual(cuts[0].custom["dataset"], "lemas_id")
                self.assertAlmostEqual(cuts[0].duration, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
