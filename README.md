# Granite 5.0 TurboCTC — PyTorch Training Implementation

Implementasi PyTorch lengkap berdasarkan paper:
**"Design of the IBM Granite 5.0 TurboCTC ASR Model"** ([arXiv:2609.20104](https://arxiv.org/abs/2609.20104)).

> **Catatan tentang kode resmi di GitHub / Hugging Face:**
>
> - Model checkpoint resmi & inference (`AutoModelForCTC` / `AutoProcessor`) tersedia di Hugging Face: [`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc).
> - IBM Research tidak merilis repo training standalone yang menyertakan 3-stage training pipeline di GitHub; arsitektur Conformer-nya mengadaptasi [`lucidrains/conformer`](https://github.com/lucidrains/conformer) dan orthogonalisasi MuonP menggunakan [`NoahAmsel/PolarExpress`](https://github.com/NoahAmsel/PolarExpress).
> - Repositori ini mengimplementasikan seluruh arsitektur dan **3 fase training** dari paper tersebut menggunakan **PyTorch + Lightning Fabric**.

## Struktur Folder

```text
turboctc/
├── config.py                     # Hyperparameter arsitektur & konfigurasi Stage 1, 2, dan 3
├── hydra_config.py               # Hydra ConfigStore structured schemas & OmegaConf helpers
├── train.py                      # Entrypoint Hydra terpadu (Stage 1, 2, 3, & Lhotse prep)
├── models/                       # Arsitektur Conformer-CTC
│   ├── attention.py              # ChunkedBlockSelfAttention (Shaw's relative pos + EFFICIENT_ATTENTION/SDPA)
│   ├── conformer.py              # ConformerBlock, SubsamplingConformerBlock, GraniteConformerEncoder
│   └── ctc.py                    # GraniteTurboCTC (self-conditioning layer 8, CTC loss, greedy decode)
├── preprocessing/                # Audio I/O, ekstraksi fitur akustik, & pemrosesan teks
│   ├── audio.py                  # Decode, resample, FLAC encoding, dan audio bank loader
│   ├── features.py               # AcousticFrontend (80 log-Mel + 80 delta @100Hz -> 320-dim @50Hz)
│   └── text.py                   # Normalisasi teks Indonesia, validasi panjang CTC, SentencePiece BPE
├── augmentation/                 # Augmentasi spektral & waveform
│   ├── spec_augment.py           # SpecAugment (masking identik untuk static & delta)
│   └── waveform.py               # Noise, speed perturbation, RIR reverb, bandwidth, codec, RobustDistortionPipeline
├── data/                         # Manajemen data, batching, & streaming shard
│   ├── records.py                # UtteranceRecord metadata
│   ├── teacher_store.py          # TeacherTopKStore (SQLite BLOB untuk top-K teacher logits)
│   ├── datasets.py               # ManifestDataset & SyntheticSmokeDataset
│   ├── lhotse.py                 # Lazy CutSet/Shar loader, DynamicBucketingSampler, & LhotseCTCDataset
│   ├── samplers.py               # BalancedDurationBatchSampler & BucketedDurationBatchSampler
│   ├── streaming.py              # WebDatasetTarStreamDataset & URL/shard resolver
│   └── collate.py                # collate_ctc_batch & collate_robust_pair_batch
├── prepare/                      # Pipeline persiapan dataset (terpisah dari training)
│   ├── io.py                     # TarAndManifestWriter, HFShardUploader, TSV SQLite lookup, sample prep
│   ├── pnc.py                    # Batched Horizon-Labs P&C truecaser + SQLite resume cache
│   ├── sources.py                # Iterator GigaSpeech 2, Common Voice, & YODAS + interleaved exporter
│   ├── gigaspeech2.py            # Gate 1: Prepare GigaSpeech 2 ID + train SentencePiece BPE
│   ├── lhotse/                   # Paket Lhotse Shar export (GS2/CV/YODAS), restore-pnc, subset, & BPE training
│   ├── distill_teacher.py        # Precompute offline LLM teacher top-K logits & frozen lm_head
│   ├── stage2_dataset.py         # Kurasi & mixing dataset Stage 2 (GS2 + Mozilla Common Voice)
│   └── stage3_dataset.py         # Bank noise/RIR (MUSAN + SLR28), subset Stage 3, & dev set terdistorsi
├── training/                     # Engine training bersama & Stage 1 Base Training
│   ├── optim.py                  # MuonP (PolarExpress + hybrid AdamW) & LR schedulers
│   ├── metrics.py                # CER/WER breakdown (Sub/Del/Ins), greedy collapse, blank ratio
│   ├── runtime.py                # Setup Lightning Fabric, resolusi presisi, frontend builder, console logging
│   ├── logging.py                # JSONL, TensorBoard, dan Comet ML logging
│   ├── checkpoint.py             # Atomic checkpoint saving
│   ├── evaluation.py             # Validation batch builder & evaluation loop
│   └── stage1_base.py            # Stage 1 Base CTC training (Gate 2 overfit, Gate 3 mini, Gate 4 full)
├── distillation/                 # Stage 2 LLM Knowledge Distillation
│   ├── aed_decoder.py            # AuxiliaryAEDDecoder (4-layer Transformer + frozen 100K head)
│   ├── losses.py                 # compute_topk_distillation_loss (Top-10 KL divergence)
│   ├── wrapper.py                # GraniteDistillationWrapper (0.3 * CTC + 0.7 * KL)
│   └── stage2_distill.py         # Training Stage 2 (AED decoder dibuang saat export)
└── finetuning/                   # Stage 3 Multi-Condition Robust Fine-Tuning
    ├── interpolation.py          # Parameter interpolation theta_interp = (1 - gamma) * theta_0 + gamma * theta_r
    └── stage3_robust.py          # Training Stage 3 (Paired Clean+Distorted CTC loss w=0.5)
```

Script utilitas root:

- [`convert.py`](convert.py) — Konversi checkpoint PyTorch (`.pt`) ke format `.safetensors` dengan opsi casting presisi (`fp32`, `fp16`, `bf16`).
- [`docs/arguments.md`](docs/arguments.md) — Referensi lengkap seluruh argumen CLI dan key konfigurasi Hydra (`model`, `train`, `distill`, `robust`, `lhotse`, `prepare`, `convert.py`).

## Cara Menjalankan

Format setiap baris `manifest.jsonl`:

```json
{
  "audio_path": "/path/to/audio.wav",
  "duration": 4.2,
  "dataset": "Librispeech",
  "token_ids": [12, 501, 88]
}
```

```bash
# Stage 1: Base model training (16-layer ~470M, MuonP + OneCycleLR)
python -m turboctc.training.stage1_base

# Gate 1 (CPU): Prepare & filter GigaSpeech 2 Indonesian + train SentencePiece BPE (blank_id=0)
python -m turboctc.prepare.gigaspeech2 --source hf --split train --output_dir data/gs2_id --train_tokenizer --vocab_size 2560 --write_tar_shards

# Gate 2: Single-batch overfit sanity check (dropout=0, SpecAugment off, loss < 0.05)
python -m turboctc.training.stage1_base --preset indonesian_overfit --shard_urls "data/gs2_id/train_shards/shard-*.tar" --tokenizer data/gs2_id/spm_id_bpe2560.model --output_dir checkpoints/gate2_overfit

# Gate 3: 50-hour validation mini-run (T4 fp16, bucketed batching, 5 health signals)
python -m turboctc.training.stage1_base --preset indonesian_mini --shard_urls "data/gs2_id/mini50h_shards/shard-*.tar" --val_manifest data/gs2_id/dev.jsonl --tokenizer data/gs2_id/spm_id_bpe2560.model --output_dir checkpoints/gate3_mini

# Gate 4: Full GigaSpeech 2 Indonesian run (auto-resume + periodic checkpoints; supports torchrun --nproc_per_node=2)
python -m turboctc.training.stage1_base --preset indonesian_full --shard_urls "data/gs2_id/train_shards/shard-*.tar" --val_manifest data/gs2_id/dev.jsonl --tokenizer data/gs2_id/spm_id_bpe2560.model --output_dir /kaggle/working/checkpoints/id_full

# Stage 2 Dataset Prep & Teacher Top-K Extraction:
python -m turboctc.prepare.stage2_dataset --output_dir data/stage2_id --tokenizer data/gs2_id/spm_id_bpe2560.model --gs2_shard_urls "data/gs2_id/train_shards/shard-*.tar"
python -m turboctc.prepare.distill_teacher --shard_urls "data/stage2_id/stage2_shards/shard-*.tar" --output_db data/stage2_id/teacher_topk.sqlite

# Stage 2: LLM Knowledge Distillation (5 epochs, encoder max_lr=1e-6, decoder max_lr=1e-3)
python -m turboctc.distillation.stage2_distill

# Stage 3 Dataset Prep: Bangun bank noise/RIR (MUSAN + SLR28) & opsional subset/dev terdistorsi
python -m turboctc.prepare.stage3_dataset --output_dir data/stage3_id --download_musan --download_rir --gs2_shard_urls "data/gs2_id/train_shards/shard-*.tar" --gs2_max_hours 500 --sample_prob 0.15 --tokenizer data/gs2_id/spm_id_bpe2560.model

# Stage 3: Robust Fine-tuning (1 epoch, clean+distorted w=0.5, interpolation gamma=0.4)
python -m turboctc.finetuning.stage3_robust
```

### Pipeline Lhotse + SentencePiece (Lazy-Loading, Dynamic Bucketing & Shar)

```bash
# 1. Siapkan GigaSpeech 2 dengan recipe bawaan Lhotse (`lhotse prepare gigaspeech2`) + CutSet lazy
lhotse prepare gigaspeech2 /path/to/gigaspeech2 data/lhotse_gs2 -l id -j 8
# atau langsung via wrapper TurboCTC untuk menghasilkan CutSet manifest `.jsonl.gz`:
python -m turboctc.prepare.lhotse prepare-gs2 --corpus_dir /path/to/gigaspeech2 --output_dir data/lhotse_gs2 --languages id --num_jobs 8

# 2. Buat subset proxy (filter durasi 2-15 detik, ambil 150 jam acak) tanpa menggandakan file audio
python -m turboctc.prepare.lhotse subset --cuts data/lhotse_gs2/gigaspeech2-id_cuts_train_refined.jsonl.gz --min_duration 2.0 --max_duration 15.0 --max_hours 150.0 --output_manifest data/lhotse_gs2/proxy_150h_cuts.jsonl.gz

# 3. Latih & tukar SentencePiece BPE 512 / 1024 / 2048 / 2560 langsung dari manifest teks Lhotse
python -m turboctc.prepare.lhotse train-tokenizer --cuts data/lhotse_gs2/proxy_150h_cuts.jsonl.gz --output_prefix data/lhotse_gs2/spm_id --vocab_size 512 1024 2048 2560

# 4. (Opsional) Ekspor ke format Lhotse Shar (atau konversi dari WebDataset tar shards)
python -m turboctc.prepare.lhotse to-shar --cuts data/lhotse_gs2/proxy_150h_cuts.jsonl.gz --output_dir data/lhotse_gs2/shar_150h --audio_format flac --shard_size 1000 --num_jobs 4
# Konversi dari tar shards yang sudah ada:
python -m turboctc.prepare.lhotse to-shar --shard_urls "gs2_50h/train_shards/shard-*.tar" --output_dir data/lhotse_gs2/shar_50h

# 5. Training Stage 1 dengan DynamicBucketingSampler (max_duration=180) & tukar BPE cukup lewat --tokenizer
python -m turboctc.training.stage1_base --preset indonesian_mini --lhotse_shar_dir data/lhotse_gs2/shar_150h --val_lhotse_cuts data/lhotse_gs2/gigaspeech2-id_cuts_dev.jsonl.gz --tokenizer data/lhotse_gs2/spm_id_bpe1024.model --vocab_size 1024 --max_batch_duration 180 --output_dir checkpoints/lhotse_bpe1024
```

### Pipeline Multi-Corpus P&C (GigaSpeech 2 + Common Voice + YODAS → Lhotse Shar + Streaming Upload HF)

Untuk skala penuh (~5.600 jam GigaSpeech 2 + Common Voice + YODAS), gunakan `--hf_repo` + `--hf_path_prefix` agar setiap shard yang selesai ditutup langsung diunggah ke Hugging Face Dataset Hub dan file `.tar` lokal segera dihapus (`< 2 GB` disk lokal terpakai), lalu training & tokenizer langsung streaming via URI `hf://`:

```bash
# Pastikan sudah login Hugging Face (`hf auth login` / `HF_TOKEN`)
# 1. [Notebook / Colab / Kaggle] Proses & streaming upload audio ke HF tanpa model P&C (`--pnc_mode none`):
#    - GigaSpeech 2 ID (audio + teks mentah):
python -m turboctc.prepare.lhotse export-hf-shar --source gs2 --split train --output_dir data/shar_pnc/gs2 --hf_repo <USER>/indo-asr-shar --hf_path_prefix gs2 --text_mode pnc --pnc_mode none --num_workers 4 --resume
#    - Mozilla Common Voice ID (pertahankan P&C asli, ekspansi angka ke kata):
python -m turboctc.prepare.lhotse export-hf-shar --source cv --split validated --output_dir data/shar_pnc/cv --hf_repo <USER>/indo-asr-shar --hf_path_prefix cv --text_mode pnc --pnc_mode none
#    - YODAS ID (manual captions id000, audio + teks mentah dulu):
python -m turboctc.prepare.lhotse export-hf-shar --source yodas --yodas_config id000 --output_dir data/shar_pnc/yodas --hf_repo <USER>/indo-asr-shar --hf_path_prefix yodas --text_mode pnc --pnc_mode none --num_workers 4 --resume

# 2. [Lokal] Jalankan restorasi P&C + normalisasi transkrip langsung dari `hf://` (hanya mengunduh `cuts.*.jsonl.gz`, tanpa mengunduh `.tar` audio, lalu otomatis re-upload ke HF):
python -m turboctc.prepare.lhotse restore-pnc --shar_dir hf://<USER>/indo-asr-shar/gs2 --pnc_mode always --pnc_cache_db data/shar_pnc/gs2_pnc.sqlite --pnc_batch_size 128
python -m turboctc.prepare.lhotse restore-pnc --shar_dir hf://<USER>/indo-asr-shar/yodas --pnc_mode if_missing --pnc_cache_db data/shar_pnc/yodas_pnc.sqlite --pnc_batch_size 128
# (Opsional: tambahkan `--output_dir data/local_cuts/gs2` bila ingin menyimpan `cuts.*.jsonl.gz` lokal tanpa re-upload otomatis, atau `--hf_repo` untuk upload ke repo lain)

# 2. Latih SentencePiece BPE P&C (2560) langsung streaming metadata `cuts.*.jsonl.gz` dari HF (tanpa unduh `.tar`):
python -m turboctc.prepare.lhotse train-tokenizer --shar_dir "hf://<USER>/indo-asr-shar/gs2,hf://<USER>/indo-asr-shar/cv,hf://<USER>/indo-asr-shar/yodas" --output_prefix data/shar_pnc/spm_id_pnc --vocab_size 2560 --text_mode pnc

# 3. Training Stage 1 streaming langsung dari `hf://` dengan temperature balancing antar-corpus (balance_alpha=0.8):
python -m turboctc.train --config-name stage1 model=indonesian_41m train=indonesian_full data@train=lhotse_shar_pnc train.lhotse_shar_dir="hf://<USER>/indo-asr-shar/gs2,hf://<USER>/indo-asr-shar/cv,hf://<USER>/indo-asr-shar/yodas" train.tokenizer_path=data/shar_pnc/spm_id_pnc.model
```

### Konfigurasi dengan Hydra (`configs/`)

```bash
# Stage 1 dengan Hydra (preset model + train + data Lhotse Shar + override langsung)
python -m turboctc.train --config-name stage1 model=indonesian_bpe1024 train=indonesian_mini data@train=lhotse_shar train.lhotse_shar_dir=data/lhotse_gs2/shar_150h train.tokenizer_path=data/lhotse_gs2/spm_id_bpe1024.model train.max_batch_duration_sec=180

# Sweep multi-run BPE 512 / 1024 / 2048 / 2560 lewat Hydra
python -m turboctc.train -m --config-name stage1 model=indonesian_bpe512,indonesian_bpe1024,indonesian_bpe2048,indonesian_bpe2560 train=indonesian_mini data@train=lhotse_cuts

# Stage 2 & Stage 3 via Hydra
python -m turboctc.train --config-name stage2 distill=indonesian_colab_t4 data@distill=lhotse_shar
python -m turboctc.train --config-name stage3 data@robust=lhotse_cuts

# Lhotse data prep / subset / Shar / tokenizer via Hydra
python -m turboctc.train --config-name lhotse_prep lhotse.action=subset lhotse.cuts_path=data/lhotse_gs2/gigaspeech2-id_cuts_train_refined.jsonl.gz lhotse.max_hours=150

# Atau langsung di module masing-masing dengan override Hydra:
python -m turboctc.training.stage1_base model=indonesian_41m train=indonesian_mini train.smoke_test=true
```
