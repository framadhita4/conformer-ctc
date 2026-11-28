# Granite 5.0 TurboCTC — PyTorch Training Implementation

Implementasi PyTorch lengkap berdasarkan paper:
**"Design of the IBM Granite 5.0 TurboCTC ASR Model"** ([arXiv:2609.20104](https://arxiv.org/abs/2609.20104)).

> **Catatan tentang kode resmi di GitHub / Hugging Face:**
> - Model checkpoint resmi & inference (`AutoModelForCTC` / `AutoProcessor`) tersedia di Hugging Face: [`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc).
> - IBM Research tidak merilis repo training standalone yang menyertakan 3-stage training pipeline (MuonP + Polar Express, LLM Top-10 Distillation, dan Robust Fine-Tuning + Interpolation) di GitHub; arsitektur Conformer-nya mengadaptasi [`lucidrains/conformer`](https://github.com/lucidrains/conformer) dan orthogonalisasi MuonP menggunakan [`NoahAmsel/PolarExpress`](https://github.com/NoahAmsel/PolarExpress).
> - Repositori ini mengimplementasikan seluruh arsitektur dan **3 fase training** dari paper tersebut menggunakan **pure PyTorch**.

## Struktur Kode

- [`turboctc/config.py`](turboctc/config.py) — Hyperparameter arsitektur (Tabel 1) serta konfigurasi Stage 1, Stage 2, dan Stage 3.
- [`turboctc/features.py`](turboctc/features.py) — Frontend 80 log-Mel + 80 delta (100 Hz) + frame stacking 2x (320-dim @ 50 Hz) + `SpecAugment` (masking identik untuk static & delta).
- [`turboctc/model.py`](turboctc/model.py) — `GraniteTurboCTC` (16 Conformer blocks, `hidden_dim=1024`, 8 heads × 128, conv kernel 7, vocab 16.384):
  - 2 blok pertama: **SubsamplingConformerBlock** (depthwise conv `stride=2` + average pooling 2-frame residual attention → 12.5 Hz).
  - **ChunkedBlockSelfAttention** (`block_size=128`, Rotary Position Embeddings / RoPE, unpadded per-block execution, dan FlashAttention via `flash_attn` / `SDPBackend.FLASH_ATTENTION`).
  - `nn.Linear` menggantikan `1×1 Conv1d` di Conformer conv block (Section 4 speedup).
  - **Self-conditioning** pada layer ke-8 (`output_proj` di-tie dengan layer ke-16, softmax → `inter_proj` residual, bobot loss `0.2 * inter + 0.8 * final`).
- [`turboctc/optim.py`](turboctc/optim.py) — Optimizer **AdamW** (dengan pemisahan weight decay untuk weight vs bias/norm) + `OneCycleLR` dengan momentum cycling.
- [`turboctc/augment.py`](turboctc/augment.py) — Augmentasi waveform Stage 1 (noise) & Stage 3 (speed perturbation, noise, RIR reverberation, bandwidth filtering, codec/quantization).
- [`turboctc/data.py`](turboctc/data.py) — `BalancedDurationBatchSampler` (`alpha=0.8` Stage 1, `alpha=0.9` Stage 3, max 448 detik/GPU) & `ManifestDataset`.
- [`turboctc/distill.py`](turboctc/distill.py) — `AuxiliaryAEDDecoder` (4-layer, 1024-hidden Transformer decoder, frozen 100K output head) + Top-10 KL distillation loss (`0.3 * CTC + 0.7 * KL`).
- [`turboctc/train_stage1_base.py`](turboctc/train_stage1_base.py) — Training Stage 1 (Base CTC + AdamW).
- [`turboctc/train_stage2_distill.py`](turboctc/train_stage2_distill.py) — Training Stage 2 (LLM Knowledge Distillation, AED decoder dibuang saat export).
- [`turboctc/train_stage3_robust.py`](turboctc/train_stage3_robust.py) — Training Stage 3 (Paired Clean+Distorted CTC loss `w=0.5`, lalu interpolasi bobot `theta_interp = 0.6 * theta_0 + 0.4 * theta_r`).

## Cara Menjalankan

Seluruh konfigurasi (arsitektur, path manifest/checkpoint, `output_dir`, `smoke_test`, `use_amp`, dan hyperparameter training) diatur langsung di [`turboctc/config.py`](turboctc/config.py) tanpa argumen CLI.

### Training dengan Konfigurasi di `turboctc/config.py`
Format setiap baris `manifest.jsonl`:
```json
{"audio_path": "/path/to/audio.wav", "duration": 4.2, "dataset": "Librispeech", "token_ids": [12, 501, 88]}
```
(Untuk Stage 2, tambahkan `"teacher_token_ids"` dan `"teacher_topk_pt"` berisi tensor top-10 `ids` & `probs` dari `granite-4.1-8b-base`.)

```bash
# Stage 1: Base model training (16-layer 470M, AdamW + OneCycleLR)
python -m turboctc.train_stage1_base

# Stage 1 Indonesian ~75M (12L x 512D, vocab=2048) — 4-Stage Gatekeeping Workflow (Kaggle):
# Gate 1 (CPU): Prepare & filter GigaSpeech 2 Indonesian + train SentencePiece BPE (blank_id=0)
python -m turboctc.prepare_gigaspeech2 --source hf --split train --output_dir data/gs2_id --train_tokenizer --vocab_size 2048 --write_tar_shards

# Gate 2: Single-batch overfit sanity check (dropout=0, SpecAugment off, loss < 0.05)
python -m turboctc.train_stage1_base --preset indonesian_overfit --shard_urls "data/gs2_id/train_shards/shard-*.tar" --tokenizer data/gs2_id/spm_id_bpe2048.model --output_dir checkpoints/gate2_overfit

# Gate 3: 50-hour validation mini-run (T4 fp16, bucketed batching, 5 health signals)
python -m turboctc.train_stage1_base --preset indonesian_mini --shard_urls "data/gs2_id/mini50h_shards/shard-*.tar" --val_manifest data/gs2_id/dev.jsonl --tokenizer data/gs2_id/spm_id_bpe2048.model --output_dir checkpoints/gate3_mini

# Gate 4: Full GigaSpeech 2 Indonesian run (auto-resume + periodic checkpoints; supports torchrun --nproc_per_node=2 for T4x2)
python -m turboctc.train_stage1_base --preset indonesian_full --shard_urls "data/gs2_id/train_shards/shard-*.tar" --val_manifest data/gs2_id/dev.jsonl --tokenizer data/gs2_id/spm_id_bpe2048.model --output_dir /kaggle/working/checkpoints/id_full

# Stage 2: LLM Knowledge Distillation (5 epochs, encoder max_lr=1e-6, decoder max_lr=1e-3)
python -m turboctc.train_stage2_distill

# Stage 3: Robust Fine-tuning (1 epoch, clean+distorted w=0.5, interpolation gamma=0.4)
python -m turboctc.train_stage3_robust
```
