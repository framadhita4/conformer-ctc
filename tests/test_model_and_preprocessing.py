"""Unit tests for models, attention, acoustic preprocessing, SpecAugment, and text utilities."""

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from turboctc.augmentation import SpecAugment
from turboctc.config import TurboCTCConfig
from turboctc.models import ChunkedBlockSelfAttention, ConformerConvModule, GraniteTurboCTC
from turboctc.preprocessing import (
    AcousticFrontend,
    indonesian_number_to_words,
    indonesian_words_to_numbers,
    is_ctc_length_valid,
    normalize_indonesian_numbers,
    normalize_indonesian_pnc_text,
    normalize_indonesian_text,
    normalize_text_for_mode,
)
from turboctc.training import compute_cer_wer_breakdown


class TestModelsAndPreprocessing(unittest.TestCase):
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

        self.assertTrue(torch.all(model.encoder.out.bias == 0.0))
        self.assertTrue(torch.all(model.encoder.out_mid.weight == 0.0))
        self.assertTrue(torch.all(model.encoder.out_mid.bias == 0.0))
        sd_keys = set(model.state_dict().keys())
        self.assertIn("encoder.out.weight", sd_keys)
        self.assertIn("encoder.out.bias", sd_keys)
        self.assertIn("encoder.out_mid.weight", sd_keys)
        self.assertIn("encoder.out_mid.bias", sd_keys)

        frontend = AcousticFrontend(
            sample_rate=cfg.sample_rate,
            n_mels=cfg.n_mels,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            frame_stack=cfg.frame_stack,
        )
        wavs = torch.randn(2, 16000 * 2)
        wav_lens = torch.tensor([16000, 32000])
        feats, feat_lens = frontend(wavs, wav_lens)
        self.assertEqual(feats.shape[-1], 320)

        out = model(feats, feature_lengths=feat_lens)
        self.assertEqual(out["logits"].shape[-1], cfg.vocab_size)
        self.assertEqual(out["inter_logits"].shape, out["logits"].shape)
        self.assertTrue((out["output_lengths"] < feat_lens).all())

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

    def test_chunked_shaw_attention_mixed_blocks_and_backward(self):
        attn = ChunkedBlockSelfAttention(
            hidden_dim=64, num_heads=2, head_dim=32, block_size=8, dropout=0.0
        )
        self.assertIsInstance(attn.rel_pos_emb, nn.Embedding)
        x = torch.randn(2, 20, 64, requires_grad=True)
        lengths = torch.tensor([16, 11])
        out = attn(x, lengths=lengths)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.all(out[0, 16:] == 0.0))
        self.assertTrue(torch.all(out[1, 11:] == 0.0))
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())

    def test_chunked_attention_matches_manual_shaw_reference_and_block_isolation(self):
        torch.manual_seed(7)
        attn = ChunkedBlockSelfAttention(
            hidden_dim=32, num_heads=2, head_dim=16, block_size=8, dropout=0.0
        ).eval()
        x = torch.randn(1, 12, 32)
        lengths = torch.tensor([12])

        with torch.no_grad():
            out = attn(x, lengths=lengths)

            # Manual reference for block 0 (frames 0..7)
            xb = x[:, :8, :]
            q = attn.q_proj(xb).view(1, 8, 2, 16).transpose(1, 2)
            k = attn.k_proj(xb).view(1, 8, 2, 16).transpose(1, 2)
            v = attn.v_proj(xb).view(1, 8, 2, 16).transpose(1, 2)
            pos = torch.arange(8)
            dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(-attn.max_pos_emb, attn.max_pos_emb) + attn.max_pos_emb
            rel = attn.rel_pos_emb(dist)  # (8, 8, 16)
            scale = 16 ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale + torch.einsum("bhid,ijd->bhij", q, rel) * scale
            probs = F.softmax(scores, dim=-1)
            ref_b0 = attn.o_proj(torch.matmul(probs, v).transpose(1, 2).reshape(1, 8, 32))
            self.assertTrue(torch.allclose(out[:, :8, :], ref_b0, atol=1e-5))

            # Block-diagonal isolation: perturbing chunk 1 does not affect chunk 0,
            # while perturbing a later frame inside chunk 0 affects earlier frames in chunk 0 (bidirectional).
            x_pert_chunk1 = x.clone()
            x_pert_chunk1[:, 8:, :] += 10.0
            out_pert_chunk1 = attn(x_pert_chunk1, lengths=lengths)
            self.assertTrue(torch.allclose(out[:, :8, :], out_pert_chunk1[:, :8, :], atol=1e-6))

            x_pert_within = x.clone()
            x_pert_within[:, 7, :] += 10.0
            out_pert_within = attn(x_pert_within, lengths=lengths)
            self.assertFalse(torch.allclose(out[:, 0, :], out_pert_within[:, 0, :], atol=1e-4))

    def test_conformer_conv_module_uses_batchnorm_and_symmetric_subsampling(self):
        conv = ConformerConvModule(hidden_dim=32, kernel_size=7, expansion_factor=2, stride=2, dropout=0.0)
        self.assertIsInstance(conv.norm, nn.BatchNorm1d)
        self.assertIsInstance(conv.pointwise_lin1, nn.Linear)
        self.assertIsInstance(conv.pointwise_lin2, nn.Linear)
        self.assertEqual(conv.pointwise_lin1.out_features, 128)
        self.assertEqual(conv.depthwise_conv.in_channels, 64)
        self.assertEqual(conv.norm.num_features, 64)
        self.assertEqual(conv.pointwise_lin2.in_features, 64)
        self.assertEqual(conv.pointwise_lin2.out_features, 32)
        x = torch.randn(2, 15, 32)
        lengths = torch.tensor([15, 10])
        out, new_lengths = conv(x, lengths=lengths)
        self.assertEqual(out.shape, (2, 8, 32))
        self.assertEqual(new_lengths.tolist(), [8, 5])

    def test_causal_acoustic_frontend_strict_causality(self):
        torch.manual_seed(5)
        frontend = AcousticFrontend(
            n_fft=512, win_length=400, hop_length=160, delta_win_length=3, logmel_floor_db=8.0, causal=True
        ).eval()
        wav = torch.randn(1, 16000)
        wav_lens = torch.tensor([16000])
        feats, feat_lens = frontend(wav, wav_lens)
        self.assertEqual(feats.shape, (1, 50, 320))
        self.assertEqual(int(feat_lens.item()), 50)

        # Perturbing waveform after sample 6400 (frame 40 @ 100Hz = 20 @ 50Hz) cannot affect frames < 20
        wav_pert = wav.clone()
        wav_pert[:, 6400:] += 10.0
        feats_pert, _ = frontend(wav_pert, wav_lens)
        self.assertTrue(torch.allclose(feats[:, :20, :], feats_pert[:, :20, :], atol=1e-5))

    def test_acoustic_frontend_autocast_fp16_bf16_finite(self):
        wav = torch.zeros(2, 16000)
        wav[0, :8000] = 0.2 * torch.randn(8000)
        wav_lens = torch.tensor([8000, 16000])
        for causal in (False, True):
            frontend = AcousticFrontend(
                n_fft=512, win_length=400, hop_length=160, delta_win_length=3, logmel_floor_db=8.0, causal=causal
            ).eval()
            for amp_dtype in (torch.float16, torch.bfloat16):
                with torch.amp.autocast("cpu", dtype=amp_dtype):
                    feats, feat_lens = frontend(wav, wav_lens)
                self.assertEqual(feats.dtype, torch.float32)
                self.assertTrue(torch.isfinite(feats).all().item())
                self.assertEqual(feat_lens.shape, (2,))

    def test_spec_augment_identical_static_delta_mask(self):
        sa = SpecAugment(freq_mask_skip_prob=0.0)
        sa.train()
        static = torch.ones(2, 100, 80)
        delta = torch.ones(2, 100, 80) * 2.0
        s_out, d_out = sa(static, delta, torch.tensor([100, 80]))
        self.assertTrue(torch.allclose(s_out * 2.0, d_out))

    def test_indonesian_70m_config_and_text_utils(self):
        cfg = TurboCTCConfig.indonesian_41m()
        self.assertEqual(cfg.vocab_size, 2560)
        self.assertEqual(cfg.num_layers, 10)
        self.assertEqual(cfg.hidden_dim, 512)
        self.assertEqual(cfg.num_heads, 8)
        self.assertEqual(cfg.head_dim, 64)
        self.assertEqual(cfg.ff_mult, 2)
        self.assertEqual(cfg.intermediate_layer_idx, 4)
        model = GraniteTurboCTC(cfg)
        self.assertEqual(model.encoder.layers[0].self_attn.rel_pos_emb.weight.shape, (1025, 64))
        n_params = sum(p.numel() for p in model.parameters())
        self.assertGreater(n_params, 45_000_000)
        self.assertLess(n_params, 55_000_000)

        cfg_base = TurboCTCConfig.indonesian_100m(causal=True)
        self.assertEqual(cfg_base.num_layers, 16)
        self.assertEqual(cfg_base.hidden_dim, 512)
        self.assertEqual(cfg_base.ff_mult, 4)
        self.assertEqual(cfg_base.intermediate_layer_idx, 7)
        self.assertTrue(cfg_base.causal)
        self.assertEqual(cfg_base.causal_left_context_chunks, 15)
        self.assertEqual(cfg_base.causal_max_rel_pos, 512)
        model_base = GraniteTurboCTC(cfg_base)
        n_params_base = sum(p.numel() for p in model_base.parameters())
        self.assertGreater(n_params_base, 105_000_000)
        self.assertLess(n_params_base, 120_000_000)

        norm = normalize_indonesian_text("Halo [MUSIC] Dunia! <UNK> Apa-kabar?")
        self.assertEqual(norm, "halo dunia apa kabar")

        self.assertFalse(is_ctc_length_valid(1.0, [1, 1, 2, 2, 3, 4, 5, 6, 7, 8]))
        self.assertFalse(is_ctc_length_valid(1.0, list(range(1, 11)), max_length_ratio=0.75))
        self.assertTrue(is_ctc_length_valid(1.0, list(range(1, 10)), max_length_ratio=0.75))
        self.assertTrue(is_ctc_length_valid(1.0, [1, 2, 3, 4, 5]))

        metrics = compute_cer_wer_breakdown(["saya mau makan"], ["saya mau minum"])
        self.assertAlmostEqual(metrics["wer"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(metrics["wer_sub"], 1.0 / 3.0, places=5)
        self.assertEqual(metrics["wer_del"], 0.0)
        self.assertEqual(metrics["wer_ins"], 0.0)

    def test_causal_conv_module_causality_and_streaming_cache(self):
        torch.manual_seed(11)
        for stride in (1, 2):
            conv = ConformerConvModule(
                hidden_dim=32, kernel_size=7, expansion_factor=2, stride=stride, dropout=0.0, causal=True
            ).eval()
            x = torch.randn(2, 19, 32)
            lengths = torch.tensor([19, 13])

            with torch.no_grad():
                full_out, full_lens = conv(x, lengths=lengths)

                # Strict causality: perturbing future frame t=12 must not change outputs before t=12
                x_pert = x.clone()
                x_pert[:, 12:, :] += 25.0
                pert_out, _ = conv(x_pert, lengths=lengths)
                check_until = 12 if stride == 1 else 6
                self.assertTrue(torch.allclose(full_out[:, :check_until], pert_out[:, :check_until], atol=1e-6))

                # Streaming chunk-by-chunk must match full-sequence output exactly
                cache = conv.init_cache(2, device=x.device, dtype=x.dtype)
                chunks_out = []
                step = 6
                for start in range(0, x.shape[1], step):
                    end = min(start + step, x.shape[1])
                    c_lens = (lengths - start).clamp(min=0, max=end - start)
                    c_out, _, cache = conv.forward_chunk(x[:, start:end, :], cache=cache, lengths=c_lens)
                    chunks_out.append(c_out)
                stream_out = torch.cat(chunks_out, dim=1)
                self.assertEqual(stream_out.shape, full_out.shape)
                self.assertTrue(torch.allclose(full_out[0, : full_lens[0]], stream_out[0, : full_lens[0]], atol=1e-5))
                self.assertTrue(torch.allclose(full_out[1, : full_lens[1]], stream_out[1, : full_lens[1]], atol=1e-5))

    def test_causal_chunked_attention_hybrid_causality_and_kv_cache(self):
        torch.manual_seed(13)
        for left_ctx in (None, 1):
            attn = ChunkedBlockSelfAttention(
                hidden_dim=32,
                num_heads=2,
                head_dim=16,
                block_size=4,
                dropout=0.0,
                causal=True,
                left_context_chunks=left_ctx,
                max_pos_emb=16,
            ).eval()
            x = torch.randn(2, 14, 32)
            lengths = torch.tensor([14, 10])

            with torch.no_grad():
                full_out = attn(x, lengths=lengths)

                # 1. Bidirectional inside chunk 0 (perturbing frame 3 affects frame 0)
                x_within = x.clone()
                x_within[:, 3, :] += 10.0
                out_within = attn(x_within, lengths=lengths)
                self.assertFalse(torch.allclose(full_out[:, 0, :], out_within[:, 0, :], atol=1e-4))

                # 2. Causal across chunks (perturbing chunk 1 [4:] does not affect chunk 0 [:4])
                x_future = x.clone()
                x_future[:, 4:, :] += 10.0
                out_future = attn(x_future, lengths=lengths)
                self.assertTrue(torch.allclose(full_out[:, :4, :], out_future[:, :4, :], atol=1e-6))

                # 3. Past chunk influence respects left_context_chunks
                x_past = x.clone()
                x_past[:, :4, :] += 10.0
                out_past = attn(x_past, lengths=lengths)
                if left_ctx == 1:
                    # Chunk 2 [8:12] only sees chunk 1 and chunk 2, not chunk 0
                    self.assertTrue(torch.allclose(full_out[:, 8:10, :], out_past[:, 8:10, :], atol=1e-6))
                else:
                    self.assertFalse(torch.allclose(full_out[:, 8:10, :], out_past[:, 8:10, :], atol=1e-4))

                # 4. Streaming forward_chunk with KV cache matches full_out
                kv_cache = None
                stream_chunks = []
                for start in range(0, x.shape[1], 4):
                    end = min(start + 4, x.shape[1])
                    c_lens = (lengths - start).clamp(min=0, max=end - start)
                    c_out, kv_cache = attn.forward_chunk(x[:, start:end, :], kv_cache=kv_cache, lengths=c_lens)
                    stream_chunks.append(c_out)
                stream_out = torch.cat(stream_chunks, dim=1)
                self.assertTrue(torch.allclose(full_out, stream_out, atol=1e-5))

        # Backward gradient check
        attn_grad = ChunkedBlockSelfAttention(
            hidden_dim=32, num_heads=2, head_dim=16, block_size=4, dropout=0.0, causal=True
        )
        xg = torch.randn(2, 11, 32, requires_grad=True)
        lg = torch.tensor([11, 7])
        og = attn_grad(xg, lengths=lg)
        self.assertTrue(torch.all(og[1, 7:] == 0.0))
        og.sum().backward()
        self.assertIsNotNone(xg.grad)
        self.assertFalse(torch.isnan(xg.grad).any())

    def test_end_to_end_causal_turboctc_streaming_equivalence_and_ckpt_compat(self):
        torch.manual_seed(23)
        cfg_noncausal = TurboCTCConfig(
            hidden_dim=64,
            num_layers=4,
            num_heads=2,
            head_dim=32,
            intermediate_layer_idx=1,
            vocab_size=64,
            attention_block_size=16,
            block_dropout=0.0,
            ffn_hidden_dropout=0.0,
            output_dropout=0.0,
            causal=False,
        )
        cfg_causal = TurboCTCConfig(
            hidden_dim=64,
            num_layers=4,
            num_heads=2,
            head_dim=32,
            intermediate_layer_idx=1,
            vocab_size=64,
            attention_block_size=16,
            block_dropout=0.0,
            ffn_hidden_dropout=0.0,
            output_dropout=0.0,
            causal=True,
            causal_chunk_size=4,  # 4 * 4 = 16 input frames per chunk
            causal_left_context_chunks=None,
        )
        noncausal_model = GraniteTurboCTC(cfg_noncausal)
        causal_model = GraniteTurboCTC(cfg_causal)
        # Non-causal checkpoint loads cleanly into causal model
        causal_model.load_state_dict(noncausal_model.state_dict(), strict=True)
        causal_model.eval()

        # Verify layer-wise scaled chunk sizes: 16 -> 8 -> 4 -> 4
        self.assertEqual(
            [layer.self_attn.block_size for layer in causal_model.encoder.layers],
            [16, 8, 4, 4],
        )
        self.assertEqual(causal_model.input_chunk_size, 16)

        # Length 45 = 16 + 16 + 13 (non-divisible final chunk) and length 37
        feats = torch.randn(2, 45, 320)
        feat_lens = torch.tensor([45, 37])

        with torch.no_grad():
            full_out = causal_model(feats, feature_lengths=feat_lens)

            # Chunk-level causality: perturbing chunk 2 [32:] does not affect chunks 0..1 [:8 output frames]
            feats_pert = feats.clone()
            feats_pert[:, 32:, :] += 20.0
            pert_out = causal_model(feats_pert, feature_lengths=feat_lens)
            self.assertTrue(torch.allclose(full_out["logits"][:, :8], pert_out["logits"][:, :8], atol=1e-5))

            # Padding invariance for causal forward
            feats_padded = torch.cat([feats[1:2, :37], torch.randn(1, 20, 320)], dim=1)
            out_short = causal_model(feats[1:2, :37], torch.tensor([37]))
            out_padded = causal_model(feats_padded, torch.tensor([37]))
            vt = int(out_short["output_lengths"].item())
            self.assertTrue(torch.allclose(out_short["logits"][:, :vt], out_padded["logits"][:, :vt], atol=1e-5))

            # Chunk-by-chunk forward_chunk matches full_out identically
            state = causal_model.init_streaming_state(2, device=feats.device, dtype=feats.dtype)
            chunk_logits = []
            chunk_inter = []
            step = causal_model.input_chunk_size
            for start in range(0, feats.shape[1], step):
                end = min(start + step, feats.shape[1])
                c_lens = (feat_lens - start).clamp(min=0, max=end - start)
                c_res = causal_model.forward_chunk(feats[:, start:end, :], state=state, chunk_lengths=c_lens)
                state = c_res["state"]
                chunk_logits.append(c_res["logits"])
                chunk_inter.append(c_res["inter_logits"])

            stream_logits = torch.cat(chunk_logits, dim=1)
            stream_inter = torch.cat(chunk_inter, dim=1)
            for b in range(2):
                l_b = int(full_out["output_lengths"][b].item())
                self.assertTrue(torch.allclose(full_out["logits"][b, :l_b], stream_logits[b, :l_b], atol=1e-5))
                self.assertTrue(torch.allclose(full_out["inter_logits"][b, :l_b], stream_inter[b, :l_b], atol=1e-5))

            self.assertEqual(
                causal_model.greedy_decode(feats, feature_lengths=feat_lens),
                causal_model.greedy_decode_streaming(feats, feature_lengths=feat_lens),
            )

        # Training CTC loss + backward pass
        causal_model.train()
        out_train = causal_model(feats, feature_lengths=feat_lens)
        targets = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
        target_lengths = torch.tensor([3, 3], dtype=torch.long)
        loss, _ = causal_model.compute_ctc_loss(out_train, targets, target_lengths)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_indonesian_numbers_and_pnc_normalization(self):
        self.assertEqual(indonesian_number_to_words("0"), "nol")
        self.assertEqual(indonesian_number_to_words("11"), "sebelas")
        self.assertEqual(indonesian_number_to_words("1945"), "seribu sembilan ratus empat puluh lima")
        self.assertEqual(indonesian_number_to_words("1.250.000"), "satu juta dua ratus lima puluh ribu")
        self.assertEqual(indonesian_number_to_words("3,14"), "tiga koma satu empat")
        self.assertEqual(indonesian_number_to_words("0812"), "nol delapan satu dua")

        self.assertEqual(
            normalize_indonesian_numbers("Tahun 2024, harga Rp50.000 atau naik 15% ke-2."),
            "Tahun dua ribu dua puluh empat, harga lima puluh ribu rupiah atau naik lima belas persen kedua.",
        )
        self.assertEqual(
            normalize_indonesian_pnc_text("  Halo [MUSIC] Budi ,  di kafé ke-2 ?  "),
            "Halo Budi, di kafe kedua?",
        )
        self.assertEqual(
            normalize_indonesian_pnc_text("2024 dimulai. 100 warga hadir."),
            "Dua ribu dua puluh empat dimulai. Seratus warga hadir.",
        )
        self.assertEqual(
            normalize_text_for_mode("Halo, Dunia! 2024", text_mode="lowercase"),
            "halo dunia 2024",
        )
        self.assertEqual(
            normalize_text_for_mode("Halo, Dunia! 2024.", text_mode="pnc"),
            "Halo, Dunia! Dua ribu dua puluh empat.",
        )

    def test_indonesian_words_to_numbers_itn(self):
        self.assertEqual(
            indonesian_words_to_numbers("seribu sembilan ratus sembilan puluh"),
            "1990",
        )
        self.assertEqual(
            indonesian_words_to_numbers("Tahun seribu sembilan ratus sembilan puluh, Budi lahir."),
            "Tahun 1990, Budi lahir.",
        )
        self.assertEqual(
            indonesian_words_to_numbers("dua ribu dua puluh empat"),
            "2024",
        )
        self.assertEqual(
            indonesian_words_to_numbers("satu juta dua ratus lima puluh ribu"),
            "1250000",
        )
        self.assertEqual(
            indonesian_words_to_numbers("dua koma lima juta"),
            "2,5 juta",
        )
        self.assertEqual(
            indonesian_words_to_numbers("tiga koma satu empat"),
            "3,14",
        )
        self.assertEqual(
            indonesian_words_to_numbers("nol delapan satu dua"),
            "0812",
        )
        self.assertEqual(
            indonesian_words_to_numbers("tahun seribu sembilan ratus tujuh puluh enam tiga puluh persen"),
            "tahun 1976 30 persen",
        )
        self.assertEqual(
            indonesian_words_to_numbers("dua puluh satu dua puluh"),
            "21 20",
        )
        self.assertEqual(
            indonesian_words_to_numbers("salah satu orang dan satu sama lain satu-satunya"),
            "salah satu orang dan satu sama lain satu-satunya",
        )
        self.assertEqual(
            indonesian_words_to_numbers("satu dua hari lalu"),
            "satu dua hari lalu",
        )
        self.assertEqual(
            indonesian_words_to_numbers("nomor dua pukul lima lima persen"),
            "nomor 2 pukul 5 5 persen",
        )
        self.assertEqual(
            indonesian_words_to_numbers("salah satu orang", convert_single_digit=True),
            "salah 1 orang",
        )
        self.assertEqual(
            indonesian_words_to_numbers("dua miliar lima ratus ribu"),
            "2000500000",
        )
        self.assertEqual(
            indonesian_words_to_numbers("seratus sepuluh sebelas"),
            "110 11",
        )
        self.assertEqual(
            indonesian_words_to_numbers("Seribu sembilan ratus delapan puluh lima."),
            "1985.",
        )
        self.assertEqual(
            normalize_text_for_mode(
                "Tahun seribu sembilan ratus sembilan puluh, harga sepuluh ribu.",
                text_mode="pnc",
                words_to_numbers=True,
            ),
            "Tahun 1990, harga 10000.",
        )
        self.assertEqual(
            normalize_text_for_mode(
                "Tahun seribu sembilan ratus sembilan puluh.",
                text_mode="lowercase",
                words_to_numbers=True,
            ),
            "tahun 1990",
        )


if __name__ == "__main__":
    unittest.main()
