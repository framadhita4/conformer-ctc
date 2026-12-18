# Granite 5.0 TurboCTC — PyTorch Stage 1 Training

Implementasi PyTorch berdasarkan paper:
**"Design of the IBM Granite 5.0 TurboCTC ASR Model"** ([arXiv:2609.20104](https://arxiv.org/abs/2609.20104)), berfokus pada **Stage 1 Base Conformer-CTC Training** dan pipeline persiapan data.

## Struktur Folder

```text
turboctc/
├── config.py                     # Hyperparameter arsitektur & konfigurasi Stage 1 (TurboCTCConfig, BaseTrainConfig)
├── hydra_config.py               # Hydra ConfigStore structured schemas & OmegaConf helpers
├── train.py                      # Entrypoint Hydra terpadu (Stage 1 & Lhotse prep)
├── models/                       # Arsitektur Conformer-CTC
│   ├── attention.py              # ChunkedBlockSelfAttention (Shaw's relative pos + SDPA/causal KV cache)
│   ├── conformer.py              # ConformerBlock, SubsamplingConformerBlock, GraniteConformerEncoder
│   └── ctc.py                    # GraniteTurboCTC (self-conditioning layer tengah, CTC loss, greedy decode)
├── preprocessing/                # Audio I/O, ekstraksi fitur akustik, & pemrosesan teks
│   ├── audio.py                  # Decode, resample, FLAC encoding, dan audio bank loader
│   ├── features.py               # AcousticFrontend (80 log-Mel + 80 delta @100Hz -> 320-dim @50Hz)
│   └── text.py                   # Normalisasi teks Indonesia, konversi angka, validasi panjang CTC, SentencePiece BPE
├── augmentation/                 # Augmentasi spektral, multi-turn, & noise waveform
│   ├── multi_turn.py             # Komposisi rekaman multi-turn dengan jeda hening & normalisasi RMS
│   ├── spec_augment.py           # SpecAugment (masking identik untuk static & delta)
│   └── waveform.py               # Additive background noise (Stage 1)
├── data/                         # Manajemen data, batching, & streaming shard
│   ├── records.py                # UtteranceRecord metadata & helper encoding teks/token
│   ├── datasets.py               # ManifestDataset & SyntheticSmokeDataset
│   ├── lhotse/                   # Lazy CutSet/Shar loader, DynamicBucketingSampler, HF streaming & cache
│   ├── samplers.py               # BalancedDurationBatchSampler & BucketedDurationBatchSampler
│   ├── streaming.py              # WebDatasetTarStreamDataset & URL/shard resolver
│   └── collate.py                # collate_ctc_batch
├── prepare/                      # Pipeline persiapan dataset Stage 1 (terpisah dari training)
│   ├── audio_banks.py            # Unduh arsip & pemindaian direktori noise MUSAN
│   ├── hf_gs2.py                 # Utilitas streaming, slicing, sharding, & worker pool HF GigaSpeech 2
│   ├── hf_upload.py              # HFShardUploader untuk upload shard streaming ke Hugging Face Hub
│   ├── tsv.py                    # Parser TSV & indeks SQLite read-only (TsvLookup)
│   ├── io_progress.py            # Helper progress bar `tqdm`
│   ├── io.py                     # Ekstraksi audio HF, prepare_single_sample, & TarAndManifestWriter
│   ├── pnc.py                    # Batched Horizon-Labs P&C truecaser + SQLite resume cache
│   ├── sources.py                # Iterator GigaSpeech 2, Common Voice, & YODAS
│   ├── gigaspeech2.py            # Gate 1: Prepare GigaSpeech 2 ID (JSONL/WebDataset) + train SentencePiece BPE
│   └── lhotse/                   # Paket Lhotse Shar export (GS2/CV/YODAS), restore-pnc, multi-turn, noise, subset, & BPE
└── training/                     # Engine training Stage 1
    ├── optim.py                  # MuonP (PolarExpress + hybrid AdamW) & LR schedulers
    ├── metrics.py                # CER/WER breakdown (Sub/Del/Ins), greedy collapse, blank ratio
    ├── runtime.py                # Setup Lightning Fabric, resolusi presisi, frontend builder, console logging
    ├── logging.py                # JSONL, TensorBoard, dan Comet ML logging
    ├── checkpoint.py             # Atomic checkpoint saving
    ├── evaluation.py             # Validation batch builder & evaluation loop
    └── stage1_base.py            # Stage 1 Base CTC training (Gate 2 overfit, Gate 3 mini, Gate 4 full)
```

Script utilitas root:

- [`convert.py`](convert.py) — Konversi checkpoint PyTorch (`.pt`) ke format `.safetensors` dengan opsi casting presisi (`fp32`, `fp16`, `bf16`).
- [`docs/arguments.md`](docs/arguments.md) — Referensi lengkap seluruh argumen CLI dan key konfigurasi Hydra (`model`, `train`, `lhotse`, `prepare`, `convert.py`).

## Cara Menjalankan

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
```

### Pipeline Lhotse + SentencePiece (Lazy-Loading, Dynamic Bucketing & Shar)

```bash
# 1. Siapkan GigaSpeech 2 dengan recipe bawaan Lhotse
python -m turboctc.prepare.lhotse prepare-gs2 --corpus_dir /path/to/gigaspeech2 --output_dir data/lhotse_gs2 --languages id --num_jobs 8

# 2. Buat subset proxy (filter durasi 2-15 detik, ambil 150 jam acak)
python -m turboctc.prepare.lhotse subset --cuts data/lhotse_gs2/gigaspeech2-id_cuts_train_refined.jsonl.gz --min_duration 2.0 --max_duration 15.0 --max_hours 150.0 --output_manifest data/lhotse_gs2/proxy_150h_cuts.jsonl.gz

# 3. Latih SentencePiece BPE 512 / 1024 / 2048 / 2560 langsung dari manifest teks Lhotse
python -m turboctc.prepare.lhotse train-tokenizer --cuts data/lhotse_gs2/proxy_150h_cuts.jsonl.gz --output_prefix data/lhotse_gs2/spm_id --vocab_size 512 1024 2048 2560

# 4. Ekspor ke format Lhotse Shar (atau konversi dari WebDataset tar shards)
python -m turboctc.prepare.lhotse to-shar --cuts data/lhotse_gs2/proxy_150h_cuts.jsonl.gz --output_dir data/lhotse_gs2/shar_150h --audio_format flac --shard_size 1000 --num_jobs 4
python -m turboctc.prepare.lhotse to-shar --shard_urls "gs2_50h/train_shards/shard-*.tar" --output_dir data/lhotse_gs2/shar_50h

# 5. Training Stage 1 dengan DynamicBucketingSampler
python -m turboctc.training.stage1_base --preset indonesian_mini --lhotse_shar_dir data/lhotse_gs2/shar_150h --val_lhotse_cuts data/lhotse_gs2/gigaspeech2-id_cuts_dev.jsonl.gz --tokenizer data/lhotse_gs2/spm_id_bpe1024.model --vocab_size 1024 --max_batch_duration 180 --output_dir checkpoints/lhotse_bpe1024
```

### Pipeline Multi-Corpus P&C (GigaSpeech 2 + Common Voice + YODAS → Lhotse Shar + Streaming Upload HF)

```bash
# 1. Proses & streaming upload audio ke HF tanpa model P&C (`--pnc_mode none`)
python -m turboctc.prepare.lhotse export-hf-shar --source gs2 --split train --output_dir data/shar_pnc/gs2 --hf_repo <USER>/indo-asr-shar --hf_path_prefix gs2 --text_mode pnc --pnc_mode none --num_workers 4 --resume
python -m turboctc.prepare.lhotse export-hf-shar --source cv --split validated --output_dir data/shar_pnc/cv --hf_repo <USER>/indo-asr-shar --hf_path_prefix cv --text_mode pnc --pnc_mode none
python -m turboctc.prepare.lhotse export-hf-shar --source yodas --yodas_config id000 --output_dir data/shar_pnc/yodas --hf_repo <USER>/indo-asr-shar --hf_path_prefix yodas --text_mode pnc --pnc_mode none --num_workers 4 --resume

# 2. Restorasi P&C + normalisasi transkrip langsung dari `hf://`
python -m turboctc.prepare.lhotse restore-pnc --shar_dir hf://<USER>/indo-asr-shar/gs2 --pnc_mode always --pnc_cache_db data/shar_pnc/gs2_pnc.sqlite --pnc_batch_size 128
python -m turboctc.prepare.lhotse restore-pnc --shar_dir hf://<USER>/indo-asr-shar/yodas --pnc_mode if_missing --pnc_cache_db data/shar_pnc/yodas_pnc.sqlite --pnc_batch_size 128

# 3. Latih SentencePiece BPE P&C (2560) langsung dari `cuts.*.jsonl.gz`
python -m turboctc.prepare.lhotse train-tokenizer --shar_dir "hf://<USER>/indo-asr-shar/gs2,hf://<USER>/indo-asr-shar/cv,hf://<USER>/indo-asr-shar/yodas" --output_prefix data/shar_pnc/spm_id_pnc --vocab_size 2560 --text_mode pnc

# 4. Training Stage 1 streaming dari `hf://` dengan temperature balancing (balance_alpha=0.8)
python -m turboctc.train --config-name stage1 model=indonesian_41m train=indonesian_full data@train=lhotse_shar_pnc train.lhotse_shar_dir="hf://<USER>/indo-asr-shar/gs2,hf://<USER>/indo-asr-shar/cv,hf://<USER>/indo-asr-shar/yodas" train.tokenizer_path=data/shar_pnc/spm_id_pnc.model
```

### Konfigurasi dengan Hydra (`configs/`)

```bash
# Stage 1 dengan Hydra
python -m turboctc.train --config-name stage1 model=indonesian_bpe1024 train=indonesian_mini data@train=lhotse_shar train.lhotse_shar_dir=data/lhotse_gs2/shar_150h train.tokenizer_path=data/lhotse_gs2/spm_id_bpe1024.model train.max_batch_duration_sec=180

# Sweep multi-run BPE 512 / 1024 / 2048 / 2560 lewat Hydra
python -m turboctc.train -m --config-name stage1 model=indonesian_bpe512,indonesian_bpe1024,indonesian_bpe2048,indonesian_bpe2560 train=indonesian_mini data@train=lhotse_cuts

# Lhotse data prep / subset / Shar / tokenizer via Hydra
python -m turboctc.train --config-name lhotse_prep lhotse.action=subset lhotse.cuts_path=data/lhotse_gs2/gigaspeech2-id_cuts_train_refined.jsonl.gz lhotse.max_hours=150
```
