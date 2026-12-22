# Dokumentasi Lengkap Arguments & Konfigurasi TurboCTC

Repositori ini mendukung dua mode konfigurasi:

1. **Hydra (`configs/` + `python -m turboctc.train`)**: konfigurasi terstruktur berbasis YAML & `ConfigStore` untuk Stage 1 training dan Lhotse data prep.
2. **CLI `argparse` per modul**: flag `--arg` langsung pada modul training, persiapan dataset, dan konversi checkpoint.

> Modul `stage1_base` dan `prepare.lhotse` mendeteksi sintaks Hydra (`key=value`, `--config-name`, `--multirun`, `-m`, `--cfg`, `--info`) secara otomatis sambil tetap mendukung flag `--arg` lama.

---

## Daftar Isi

- [1. Hydra Entrypoints & Config Groups](#1-hydra-entrypoints--config-groups)
- [2. Hydra Schema: `model` (`TurboCTCConfig`)](#2-hydra-schema-model-turboctcconfig)
- [3. Hydra Schema: `train` (`BaseTrainConfig` — Stage 1)](#3-hydra-schema-train-basetrainconfig--stage-1)
- [4. Hydra Schema: `lhotse` (`LhotsePrepConfig`)](#4-hydra-schema-lhotse-lhotseprepconfig)
- [5. CLI Arguments per Modul](#5-cli-arguments-per-modul)
  - [5.1 `turboctc.training.stage1_base`](#51-turboctctrainingstage1_base)
  - [5.2 `turboctc.prepare.lhotse`](#52-turboctcpreparelhotse)
  - [5.3 `turboctc.prepare.gigaspeech2`](#53-turboctcpreparegigaspeech2)
  - [5.4 `convert.py`](#54-convertpy)

---

## 1. Hydra Entrypoints & Config Groups

Entrypoint terpadu: `python -m turboctc.train` (atau langsung pada modul `stage1_base`, `prepare.lhotse`).

### `--config-name` (Root Configs di `configs/`)

| Config Name                 | Default Groups                                         | Fungsi                                                                                                                 |
| :-------------------------- | :----------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- |
| `stage1` (default `config`) | `model=default`, `train=default`, `data@train=default` | Stage 1 Base CTC training (non-causal)                                                                                 |
| `stage1_causal`             | `model=causal`, `train=default`, `data@train=default`  | Stage 1 Base CTC training (chunk-wise causal streaming)                                                                |
| `lhotse_prep`               | `lhotse=default_schema`                                | Persiapan data Lhotse (`prepare-gs2`, `subset`, `to-shar`, `export-hf-shar`, `restore-pnc`, `adjust-pnc`, `augment-*`, `train-tokenizer`) |

### Preset Groups

**`model=` (`configs/model/`)**

- `default`: 16 layer, `hidden_dim=1024`, `head_dim=128`, `ff_mult=4`, `intermediate_layer_idx=7`, `vocab_size=16384`, `output_dropout=0.25` (~470M parameter).
- `causal`: sama seperti `default` dengan chunk-wise causal streaming aktif (`causal=true`, `causal_chunk_size=8` / 640 ms).
- `indonesian_41m` / `indonesian_small`: 10 layer, `hidden_dim=512`, `head_dim=64`, `ff_mult=2`, `intermediate_layer_idx=4`, `vocab_size=2560`, `output_dropout=0.1` (~42M parameter).
- `indonesian_41m_causal` / `indonesian_small_causal`: sama seperti `indonesian_41m` dengan `causal=true`, `causal_chunk_size=8`.
- `indonesian_100m` / `indonesian_base`: 16 layer, `hidden_dim=512`, `head_dim=64`, `ff_mult=4`, `intermediate_layer_idx=7`, `vocab_size=2560`, `output_dropout=0.1` (~100M parameter).
- `indonesian_100m_causal` / `indonesian_base_causal`: sama seperti `indonesian_100m` dengan `causal=true`, `causal_chunk_size=8`.
- `indonesian_bpe512`: sama seperti `indonesian_41m` dengan `vocab_size=512`.
- `indonesian_bpe512_causal`: sama seperti `indonesian_bpe512` dengan `causal=true`, `causal_chunk_size=8`.
- `indonesian_bpe1024`: sama seperti `indonesian_41m` dengan `vocab_size=1024`.
- `indonesian_bpe1024_causal`: sama seperti `indonesian_bpe1024` dengan `causal=true`, `causal_chunk_size=8`.
- `indonesian_bpe2048`: sama seperti `indonesian_41m` dengan `vocab_size=2048`.
- `indonesian_bpe2048_causal`: sama seperti `indonesian_bpe2048` dengan `causal=true`, `causal_chunk_size=8`.
- `indonesian_bpe2560`: sama seperti `indonesian_41m` dengan `vocab_size=2560`.
- `indonesian_bpe2560_causal`: sama seperti `indonesian_bpe2560` dengan `causal=true`, `causal_chunk_size=8`.

**`train=` (`configs/train/`)**

- `default`: konfigurasi Stage 1 standar (`max_batch_duration_sec=448.0`, `onecycle`, `warmup_steps=177000`).
- `indonesian_overfit`: Gate 2 single-batch overfit (`mode=overfit`, `total_steps=500`, `overfit_steps=500`, `max_batch_duration_sec=160.0`, `final_lr=1e-6`, `warmup_steps=50`, `anneal_steps=450`, `anneal_strategy=cos`, `grad_clip_norm=5.0`, `spec_augment_enabled=false`, `noise_prob=0.0`, `num_workers=2`, `log_every_steps=25`, `eval_every_steps=100`, `save_every_steps=500`).
- `indonesian_mini`: Gate 3 50h mini-run (`mode=mini`, `max_batch_duration_sec=150.0`, `grad_accum_steps=3`, `initial_lr=2e-5`, `max_lr=2e-4`, `final_lr=1e-6`, `warmup_steps=1500`, `anneal_steps=8500`, `warmup_strategy=linear`, `anneal_strategy=cos`, `grad_clip_norm=2.0`, `spec_augment_warmup_steps=500`, `freq_mask_max=20`, `time_mask_max=60`, `time_mask_width_ratio=0.04`, `time_mask_num_range=[1,3]`, `noise_prob=0.1`, `num_workers=2`, `log_every_steps=100`, `eval_every_steps=250`, `save_every_steps=500`, `abort_on_blank_collapse_step=2000`).
- `indonesian_full`: Gate 4 full run (`resume_from=auto`, `max_batch_duration_sec=150.0`, `grad_accum_steps=6`, `initial_lr=3e-5`, `max_lr=2.5e-4`, `final_lr=1e-6`, `warmup_steps=3000`, `anneal_steps=97000`, `warmup_strategy=linear`, `anneal_strategy=cos`, `grad_clip_norm=1.5`, `spec_augment_warmup_steps=2500`, `freq_mask_max=20`, `time_mask_max=80`, `time_mask_width_ratio=0.04`, `time_mask_num_range=[1,4]`, `noise_prob=0.15`, `num_workers=2`, `log_every_steps=100`, `abort_on_blank_collapse_step=2000`).
- `indonesian_cooldown`: Gate 4 cooldown (`mode=cooldown`, `max_batch_duration_sec=150.0`, `grad_accum_steps=3`, `initial_lr=1e-5`, `max_lr=1e-5`, `final_lr=1e-7`, `warmup_steps=200`, `anneal_steps=9800`, `grad_clip_norm=5.0`, `freq_mask_num_choices=[1]`, `freq_mask_skip_prob=0.25`, `time_mask_max=40`, `time_mask_width_ratio=0.025`, `time_mask_num_range=[1,2]`, `noise_prob=0.0`, `num_workers=2`, `log_every_steps=100`).

**`data@train=` (`configs/data/`)**

- `default`: `{}` (tidak menimpa sumber data).
- `lhotse_cuts`: `lhotse_cuts_path=data/lhotse_gs2/proxy_150h_cuts.jsonl.gz`, `max_batch_duration_sec=180.0`, `min_duration_sec=2.0`, `max_duration_sec=15.0`, `lhotse_num_buckets=10`, `lhotse_buffer_size=20000`.
- `lhotse_shar`: `lhotse_shar_dir=data/lhotse_gs2/shar_150h`, `max_batch_duration_sec=180.0`, `min_duration_sec=0.5`, `max_duration_sec=25.0`, `lhotse_num_buckets=10`, `lhotse_buffer_size=20000`, `lhotse_shuffle_shards=true`.
- `lhotse_shar_pnc`: `lhotse_shar_dir=data/shar_pnc/gs2,data/shar_pnc/cv,data/shar_pnc/yodas`, `text_mode=pnc`, `numbers_to_words=true`, `balance_alpha=0.8`, `max_batch_duration_sec=180.0`.
- `webdataset`: `shard_urls=data/gs2_id/train_shards/shard-*.tar`, `max_batch_duration_sec=150.0`, `min_duration_sec=0.5`, `max_duration_sec=25.0`.
- `manifest`: `manifest_path=data/gs2_id/train.jsonl`, `max_batch_duration_sec=150.0`, `min_duration_sec=0.5`, `max_duration_sec=25.0`.

### Flag Bawaan Hydra yang Sering Dipakai

- `--config-name <name>`: pilih konfigurasi root (`stage1`, `stage1_causal`, `lhotse_prep`).
- `-m` / `--multirun`: jalankan sweep parameter (mis. `model=indonesian_bpe512,indonesian_bpe1024,indonesian_bpe2048,indonesian_bpe2560`).
- `--cfg job`: cetak hasil komposisi konfigurasi tanpa menjalankan training.
- `hydra.output_subdir=null`: nonaktifkan penulisan folder `.hydra/`.

---

## 2. Hydra Schema: `model` (`TurboCTCConfig`)

Sumber: [config.py](file:///home/framadhita/Documents/Projects/personal/conformer-CTC-encoder/turboctc/config.py#L8-L69)

| Key                             | Tipe              | Default  | Deskripsi                                                                |
| :------------------------------ | :---------------- | :------- | :----------------------------------------------------------------------- |
| `model.sample_rate`             | `int`             | `16000`  | Sample rate audio target (Hz).                                           |
| `model.n_mels`                  | `int`             | `80`     | Jumlah kanal filterbank log-Mel.                                         |
| `model.n_fft`                   | `int`             | `512`    | Ukuran FFT untuk STFT (`GraniteSpeech5FeatureExtractor`).                |
| `model.win_length`              | `int`             | `400`    | Panjang window STFT (25 ms @ 16 kHz).                                    |
| `model.hop_length`              | `int`             | `160`    | Hop size STFT (10 ms -> 100 Hz).                                         |
| `model.delta_win_length`        | `int`             | `3`      | Panjang window finite-difference delta features.                         |
| `model.logmel_floor_db`         | `Optional[float]` | `8.0`    | Ambang floor dynamic range log-Mel (log10 units / 80 dB).                |
| `model.frame_stack`             | `int`             | `2`      | Stacking frame (100 Hz -> 50 Hz).                                        |
| `model.input_dim`               | `int`             | `320`    | Dimensi fitur input encoder `(80 log-Mel + 80 delta) * 2`.               |
| `model.num_layers`              | `int`             | `16`     | Jumlah blok Conformer.                                                   |
| `model.hidden_dim`              | `int`             | `1024`   | Dimensi tersembunyi Conformer.                                           |
| `model.num_heads`               | `int`             | `8`      | Jumlah attention heads.                                                  |
| `model.head_dim`                | `int`             | `128`    | Dimensi per attention head.                                              |
| `model.ff_mult`                 | `int`             | `4`      | Faktor ekspansi feed-forward module.                                     |
| `model.conv_kernel_size`        | `int`             | `7`      | Ukuran kernel depthwise convolution Conformer.                           |
| `model.conv_expansion_factor`   | `int`             | `2`      | Faktor ekspansi pointwise conv (setelah GLU).                            |
| `model.attention_block_size`    | `int`             | `128`    | Ukuran chunk/blok untuk chunked block self-attention (mode non-causal).                   |
| `model.max_position_embeddings` | `int`             | `512`    | Jarak maks tabel Shaw relative position embedding (`2*512+1 = 1025`).                     |
| `model.subsampling_layers`      | `Tuple[int, ...]` | `(0, 1)` | Indeks layer Conformer dengan stride=2 (50 Hz -> 12.5 Hz).                                |
| `model.causal`                  | `bool`            | `False`  | Aktifkan mode chunk-wise hybrid causal streaming (causal depthwise conv + causal KV chunk).|
| `model.causal_chunk_size`       | `int`             | `8`      | Ukuran chunk pasca-subsampling pada mode causal (frame @ 12.5 Hz; `8` = 640 ms).          |
| `model.causal_left_context_chunks` | `Optional[int]` | `15`    | Batas jumlah chunk lampau di KV cache (`15` -> total 128 frame = 10.24s; `None` = unlimited). |
| `model.causal_max_rel_pos`      | `Optional[int]`   | `512`    | Batas jarak Shaw relative position embedding di mode causal (`None` = `max_position_embeddings`). |
| `model.intermediate_layer_idx`  | `int`             | `7`      | Indeks layer tengah (0-indexed) untuk self-conditioned intermediate CTC. |
| `model.vocab_size`              | `int`             | `16384`  | Ukuran kosakata BPE (termasuk `<blank>`).                                |
| `model.blank_id`                | `int`             | `0`      | Token ID untuk CTC `<blank>`.                                            |
| `model.intermediate_ctc_weight` | `float`           | `0.2`    | Bobot loss CTC intermediate layer.                                       |
| `model.final_ctc_weight`        | `float`           | `0.8`    | Bobot loss CTC layer akhir.                                              |
| `model.block_dropout`           | `float`           | `0.1`    | Dropout antar-modul di ConformerBlock.                                   |
| `model.ffn_hidden_dropout`      | `float`           | `0.1`    | Dropout di dalam FFN Conformer.                                          |
| `model.output_dropout`          | `float`           | `0.25`   | Dropout sebelum projection head CTC.                                     |

---

## 3. Hydra Schema: `train` (`BaseTrainConfig` — Stage 1)

Sumber: [config.py](file:///home/framadhita/Documents/Projects/personal/conformer-CTC-encoder/turboctc/config.py#L72-L284)

### Paths, Eksekusi, & Sumber Data

| Key                              | Tipe            | Default                | Deskripsi                                                                |
| :------------------------------- | :-------------- | :--------------------- | :----------------------------------------------------------------------- |
| `train.manifest_path`            | `Optional[str]` | `None`                 | Path manifest JSONL training.                                            |
| `train.val_manifest_path`        | `Optional[str]` | `None`                 | Path manifest JSONL validasi.                                            |
| `train.shard_urls`               | `Optional[str]` | `None`                 | Glob / brace / URL WebDataset `.tar` shard training.                     |
| `train.val_shard_urls`           | `Optional[str]` | `None`                 | Glob / brace / URL WebDataset `.tar` shard validasi.                     |
| `train.lhotse_cuts_path`         | `Optional[str]` | `None`                 | Path/glob/comma-list manifest Lhotse CutSet (`.jsonl` / `.jsonl.gz`).    |
| `train.lhotse_recordings_path`   | `Optional[str]` | `None`                 | Path manifest Lhotse `RecordingSet`.                                     |
| `train.lhotse_supervisions_path` | `Optional[str]` | `None`                 | Path manifest Lhotse `SupervisionSet`.                                   |
| `train.lhotse_shar_dir`          | `Optional[str]` | `None`                 | Direktori lokal, comma-list, atau URI `hf://owner/repo[/subdir]` Lhotse Shar (`cuts.*.jsonl.gz` + `recording.*.tar`). |
| `train.lhotse_corpus_weights`    | `Optional[str]` | `None`                 | Bobot sampling eksplisit per corpus Lhotse (comma-list float); default pakai `balance_alpha`. |
| `train.text_mode`                | `str`           | `"lowercase"`          | Mode normalisasi teks: `"lowercase"` atau `"pnc"` (kapitalisasi + tanda baca). |
| `train.numbers_to_words`         | `Optional[bool]`| `None`                 | Ekspansi digit ke kata Indonesia (`None` -> `True` untuk `"pnc"`, `False` untuk `"lowercase"`). |
| `train.val_lhotse_cuts_path`     | `Optional[str]` | `None`                 | Path/glob Lhotse CutSet validasi.                                        |
| `train.val_lhotse_shar_dir`      | `Optional[str]` | `None`                 | Direktori lokal atau URI `hf://owner/repo[/subdir]` Lhotse Shar validasi. |
| `train.tokenizer_path`           | `Optional[str]` | `None`                 | Path model SentencePiece `.model`.                                       |
| `train.output_dir`               | `str`           | `"checkpoints/stage1"` | Direktori penyimpanan checkpoint & log.                                  |
| `train.total_steps`              | `Optional[int]` | `None`                 | Total optimizer step (default: `warmup_steps + anneal_steps`).           |
| `train.use_amp`                  | `bool`          | `True`                 | Aktifkan mixed precision AMP.                                            |
| `train.amp_dtype`                | `str`           | `"fp16"`               | Presisi AMP (`"fp16"`, `"bf16"`, `"fp32"`, atau `"auto"`).               |
| `train.device`                   | `Optional[str]` | `None`                 | Device target (`"cuda"`, `"cpu"`, atau `None` untuk auto).               |
| `train.strategy`                 | `str`           | `"auto"`               | Strategi Lightning Fabric (`"auto"`, `"ddp"`, dll.).                     |
| `train.smoke_test`               | `bool`          | `False`                | Gunakan `SyntheticSmokeDataset` (4 steps default).                       |
| `train.mode`                     | `str`           | `"full"`               | Mode training: `"overfit"`, `"mini"`, `"full"`, atau `"cooldown"`.       |
| `train.resume_from`              | `Optional[str]` | `None`                 | `None`, `"auto"` (`output_dir/last.pt`), atau path checkpoint eksplisit. |

### Data & Batching

| Key                            | Tipe    | Default | Deskripsi                                                                     |
| :----------------------------- | :------ | :------ | :---------------------------------------------------------------------------- |
| `train.max_batch_duration_sec` | `float` | `448.0` | Anggaran durasi audio maks per micro-batch (detik).                           |
| `train.grad_accum_steps`       | `int`   | `1`     | Jumlah micro-step sebelum `optimizer.step()`.                                 |
| `train.balance_alpha`          | `float` | `0.8`   | Eksponen temperature balancing multi-corpus (`BalancedDurationBatchSampler`). |
| `train.min_duration_sec`       | `float` | `0.5`   | Filter durasi audio minimum (detik).                                          |
| `train.max_duration_sec`       | `float` | `25.0`  | Filter durasi audio maksimum (detik).                                         |
| `train.filter_ctc_invalid`     | `bool`  | `True`  | Buang sampel jika panjang token + repeat blank melebihi batas frame CTC.      |
| `train.ctc_max_length_ratio`   | `float` | `0.75`  | Rasio maks panjang target CTC terhadap frame output encoder.                  |
| `train.use_bucketed_sampler`   | `bool`  | `True`  | Gunakan `BucketedDurationBatchSampler` untuk manifest lokal.                  |
| `train.num_workers`            | `int`   | `0`     | Jumlah worker PyTorch `DataLoader`.                                           |
| `train.pin_memory`             | `bool`  | `True`  | Aktifkan `pin_memory` saat CUDA tersedia.                                     |
| `train.shuffle_buffer_size`    | `int`   | `1000`  | Buffer shuffle untuk `WebDatasetTarStreamDataset`.                            |
| `train.bucket_pool_size`       | `int`   | `512`   | Ukuran pool bucketing untuk `WebDatasetTarStreamDataset`.                     |
| `train.lhotse_num_buckets`     | `int`   | `10`    | Jumlah bucket durasi untuk Lhotse `DynamicBucketingSampler`.                  |
| `train.lhotse_buffer_size`     | `int`   | `20000` | Ukuran buffer cut di `DynamicBucketingSampler`.                               |
| `train.lhotse_shuffle_shards`  | `bool`  | `True`  | Acak urutan shard/manifest saat membaca Lhotse Shar/CutSet.                   |
| `train.overfit_steps`          | `int`   | `300`   | Jumlah step default saat `mode="overfit"`.                                    |
| `train.overfit_batch_size`     | `int`   | `16`    | Ukuran batch tetap pada Gate 2 overfit.                                       |

### Optimizer, Scheduler, Augmentasi, & Monitoring

| Key                                  | Tipe                        | Default         | Deskripsi                                                        |
| :----------------------------------- | :-------------------------- | :-------------- | :--------------------------------------------------------------- |
| `train.optimizer`                    | `str`                       | `"muonp"`           | Optimizer: `"muonp"` (PolarExpress + hybrid AdamW) atau `"adamw"`. |
| `train.initial_lr`                   | `float`                     | `5e-5`              | Learning rate awal sebelum warmup.                               |
| `train.max_lr`                       | `float`                     | `5e-4`              | Learning rate puncak.                                            |
| `train.final_lr`                     | `float`                     | `1.5e-7`            | Learning rate akhir annealing.                                   |
| `train.warmup_steps`                 | `int`                       | `177000`            | Jumlah step warmup.                                              |
| `train.anneal_steps`                 | `int`                       | `1710000`           | Jumlah step annealing setelah warmup.                            |
| `train.warmup_strategy`              | `str`                       | `"onecycle"`        | Strategi jadwal LR: `"onecycle"` atau `"linear"`.                |
| `train.anneal_strategy`              | `str`                       | `"linear"`          | Kurva annealing: `"linear"` atau `"cos"`.                        |
| `train.weight_decay`                 | `float`                     | `0.01`              | Weight decay (parameter non-bias/non-norm).                      |
| `train.grad_clip_norm`               | `float`                     | `10.0`              | Batas gradient norm clipping.                                    |
| `train.adamw_betas`                  | `Tuple[float, float]`       | `(0.9, 0.95)`       | Koefisien `(beta1, beta2)` AdamW.                                |
| `train.adamw_eps`                    | `float`                     | `1e-8`              | Epsilon AdamW.                                                   |
| `train.muon_lr`                      | `Optional[float]`           | `None`              | Override LR khusus grup MuonP (`None` = ikuti `max_lr`).         |
| `train.muon_momentum`                | `float`                     | `0.95`              | Momentum MuonP.                                                  |
| `train.muon_nesterov`                | `bool`                      | `True`              | Gunakan Nesterov momentum pada MuonP.                            |
| `train.muon_polar_express_steps`     | `int`                       | `5`                 | Jumlah iterasi polinomial PolarExpress.                          |
| `train.muon_adjust_lr`               | `str`                       | `"match_rms_adamw"` | Skala LR matriks MuonP (`"match_rms_adamw"`, `"original"`, `"none"`). |
| `train.muon_weight_decay`            | `Optional[float]`           | `None`              | Override weight decay grup MuonP (`None` = ikuti `weight_decay`). |
| `train.spec_augment_enabled`         | `bool`                      | `True`          | Aktifkan SpecAugment.                                            |
| `train.spec_augment_warmup_steps`    | `int`                       | `0`             | Tunda SpecAugment sampai optimizer step ke-N.                    |
| `train.freq_mask_max`                | `int`                       | `15`            | Lebar maksimum frequency mask (F).                               |
| `train.freq_mask_num_choices`        | `Tuple[int, ...]`           | `(1, 2)`        | Pilihan jumlah frequency mask per sampel.                        |
| `train.freq_mask_skip_prob`          | `float`                     | `0.10`          | Probabilitas melewati frequency masking.                         |
| `train.time_mask_max`                | `int`                       | `24`            | Lebar maksimum absolut time mask (T).                            |
| `train.time_mask_max_ratio`          | `float`                     | `0.03125`       | Rasio batas time mask jika `time_mask_width_ratio` `None`.       |
| `train.time_mask_width_ratio`        | `Optional[float]`           | `None`          | Rasio lebar time mask per klip terhadap panjang frame.           |
| `train.time_mask_num_range`          | `Optional[Tuple[int, int]]` | `None`          | Rentang `(min, max)` jumlah time mask.                           |
| `train.noise_prob`                   | `float`                     | `0.25`          | Probabilitas augmentasi noise waveform.                          |
| `train.noise_snr_range`              | `Tuple[float, float]`       | `(-5.0, 20.0)`  | Rentang SNR noise (dB).                                          |
| `train.log_every_steps`              | `int`                       | `50`            | Interval logging metrik training (step).                         |
| `train.eval_every_steps`             | `int`                       | `500`           | Interval evaluasi validasi (step).                               |
| `train.save_every_steps`             | `int`                       | `1000`          | Interval penyimpanan checkpoint `last.pt` (step).                |
| `train.num_fixed_dev_samples`        | `int`                       | `3`             | Jumlah sampel dev tetap yang dicetak saat evaluasi.              |
| `train.use_tensorboard`              | `bool`                      | `False`         | Aktifkan logging TensorBoard.                                    |
| `train.use_comet`                    | `bool`                      | `False`         | Aktifkan logging Comet ML.                                       |
| `train.comet_project`                | `str`                       | `"turboctc-id"` | Nama project Comet ML.                                           |
| `train.comet_workspace`              | `Optional[str]`             | `None`          | Workspace Comet ML.                                              |
| `train.comet_experiment_key`         | `Optional[str]`             | `None`          | Key eksperimen Comet ML untuk resume.                            |
| `train.early_stop_patience`          | `Optional[int]`             | `None`          | Berhenti jika `val_wer` tidak membaik N kali evaluasi.           |
| `train.abort_on_blank_collapse_step` | `Optional[int]`             | `None`          | Batalkan training bila terdeteksi blank collapse setelah step N. |
| `train.blank_collapse_threshold`     | `float`                     | `0.99`          | Ambang rata-rata rasio `<blank>` untuk deteksi collapse.         |
| `train.blank_collapse_window`        | `int`                       | `50`            | Jendela jumlah step untuk rata-rata deteksi blank collapse.      |

---

## 4. Hydra Schema: `lhotse` (`LhotsePrepConfig`)

Sumber: [hydra_config.py](file:///home/framadhita/Documents/Projects/personal/conformer-CTC-encoder/turboctc/hydra_config.py)

| Key                              | Tipe              | Default                                      | Deskripsi                                                                 |
| :------------------------------- | :---------------- | :------------------------------------------- | :------------------------------------------------------------------------ |
| `lhotse.action`                  | `str`             | `"subset"`                                   | Aksi: `"prepare-gs2"`, `"subset"`, `"to-shar"`, `"export-hf-shar"`, `"restore-pnc"`, `"adjust-pnc"`, `"augment-multi-turn"`, `"augment-noise"`, atau `"train-tokenizer"`. |
| `lhotse.corpus_dir`              | `Optional[str]`   | `None`                                       | Direktori root GigaSpeech 2 (wajib untuk `prepare-gs2`).                  |
| `lhotse.output_dir`              | `str`             | `"data/lhotse_gs2"`                          | Direktori output untuk `prepare-gs2` dan `to-shar`.                       |
| `lhotse.languages`               | `Tuple[str, ...]` | `("id",)`                                    | Daftar bahasa GigaSpeech 2 (`th`, `id`, `vi`).                            |
| `lhotse.num_jobs`                | `int`             | `1`                                          | Jumlah proses paralel Lhotse.                                             |
| `lhotse.write_cuts`              | `bool`            | `True`                                       | Buat dan simpan `gigaspeech2-<lang>_cuts_<split>.jsonl.gz`.               |
| `lhotse.cuts_path`               | `Optional[str]`   | `None`                                       | Path/glob manifest Lhotse `CutSet`.                                       |
| `lhotse.recordings_path`         | `Optional[str]`   | `None`                                       | Path manifest Lhotse `RecordingSet`.                                      |
| `lhotse.supervisions_path`       | `Optional[str]`   | `None`                                       | Path manifest Lhotse `SupervisionSet`.                                    |
| `lhotse.shar_dir`                | `Optional[str]`   | `None`                                       | Direktori Lhotse Shar input.                                              |
| `lhotse.shard_urls`              | `Optional[str]`   | `None`                                       | Glob shard `.tar` WebDataset untuk dikonversi ke Shar (`to-shar`).        |
| `lhotse.output_manifest`         | `str`             | `"data/lhotse_gs2/proxy_150h_cuts.jsonl.gz"` | Path output manifest subset proxy (`subset`).                             |
| `lhotse.min_duration_sec`        | `float`           | `2.0`                                        | Durasi minimum filter proxy subset (detik).                               |
| `lhotse.max_duration_sec`        | `float`           | `15.0`                                       | Durasi maksimum filter proxy subset (detik).                              |
| `lhotse.max_hours`               | `Optional[float]` | `150.0`                                      | Batas jam audio output (`subset` / `to-shar`).                            |
| `lhotse.max_cuts`                | `Optional[int]`   | `None`                                       | Batas jumlah cut output (`subset`).                                       |
| `lhotse.shuffle`                 | `bool`            | `True`                                       | Acak cut secara streaming saat membuat proxy subset.                      |
| `lhotse.seed`                    | `int`             | `42`                                         | Random seed untuk pengacakan proxy subset.                                |
| `lhotse.tokenizer_path`          | `Optional[str]`   | `None`                                       | Path tokenizer `.model` (jika `filter_ctc_invalid=true`).                 |
| `lhotse.filter_ctc_invalid`      | `bool`            | `False`                                      | Filter validitas panjang CTC saat membuat proxy subset.                   |
| `lhotse.audio_format`            | `str`             | `"flac"`                                     | Codec audio untuk Lhotse Shar (`"flac"`, `"wav"`, `"mp3"`).               |
| `lhotse.shard_size`              | `int`             | `1000`                                       | Jumlah cut per shard Shar.                                                |
| `lhotse.tokenizer_output_prefix` | `str`             | `"data/lhotse_gs2/spm_id"`                   | Prefix file output `.model`/`.vocab`/`.corpus.txt`.                       |
| `lhotse.vocab_sizes`             | `Tuple[int, ...]` | `(2560,)`                                    | Daftar ukuran vocab SentencePiece BPE yang dilatih.                       |
| `lhotse.max_lines`               | `int`             | `2000000`                                    | Batas jumlah baris teks untuk pelatihan tokenizer.                        |
| `lhotse.num_threads`             | `Optional[int]`   | `None`                                       | Jumlah thread SentencePiece (`None` = semua CPU).                         |
| `lhotse.text_mode`               | `str`             | `"lowercase"`                                | Mode normalisasi (`"lowercase"` atau `"pnc"`).                            |
| `lhotse.numbers_to_words`        | `bool`            | `True`                                       | Konversi digit ke kata terbilang Indonesia.                               |
| `lhotse.source`                  | `str`             | `"gs2"`                                      | Sumber Hugging Face untuk `export-hf-shar` (`"gs2"`, `"cv"`, `"yodas"`, `"lemas"`, `"hf"`). |
| `lhotse.yodas_repo`              | `str`             | `"espnet/yodas_owsmv4"`                      | Repo dataset YODAS OWSM v4 di Hugging Face (`"espnet/yodas_owsmv4"`). |
| `lhotse.yodas_subset`            | `str`             | `"yodas0.10"`                                | Subset YODAS OWSM v4 di bawah `dump/raw/` (`"yodas0.10"`).             |
| `lhotse.yodas_config`            | `str`             | `"id"`                                       | Filter bahasa YODAS OWSM v4 (`"id"` dipetakan ke `"ind"`).              |
| `lhotse.hf_dataset`              | `Optional[str]`   | `None`                                       | Repo dataset HF untuk `source="hf"` (mis. `"google/fleurs"`).             |
| `lhotse.hf_config`               | `Optional[str]`   | `None`                                       | Config/subset dataset HF untuk `source="hf"` (mis. `"id_id"`).            |
| `lhotse.hf_text_column`          | `Optional[str]`   | `None`                                       | Nama kolom transkrip untuk `source="hf"` (otomatis jika `null`).          |
| `lhotse.hf_audio_column`         | `Optional[str]`   | `None`                                       | Nama kolom audio untuk `source="hf"` (default `audio`/`wav`).             |
| `lhotse.hf_dataset_name`         | `Optional[str]`   | `None`                                       | Tag nama dataset di metadata Shar untuk `source="hf"`.                    |
| `lhotse.hf_trust_remote_code`    | `bool`            | `False`                                      | Izinkan `trust_remote_code=True` untuk `source="hf"`.                     |
| `lhotse.hf_streaming`            | `bool`            | `True`                                       | Stream dataset HF untuk `source="hf"` (`--hf_no_streaming` untuk non-stream). |
| `lhotse.pnc_model`               | `str`             | `"Horizon-Labs/multilingual-punctuation-truecase-small"` | Model token classification untuk restorasi P&C.           |
| `lhotse.pnc_mode`                | `str`             | `"none"`                                     | Mode restorasi P&C (`"none"`, `"always"`, `"if_missing"`).                |
| `lhotse.pnc_cache_db`            | `Optional[str]`   | `None`                                       | Path SQLite cache untuk resume restorasi P&C.                             |
| `lhotse.pnc_batch_size`          | `int`             | `128`                                        | Batch size inferensi model P&C.                                           |
| `lhotse.words_to_numbers`        | `bool`            | `False`                                      | Konversi kata angka Indonesia (mis. `"seribu sembilan ratus sembilan puluh"`) menjadi digit (`"1990"`). |
| `lhotse.convert_single_digit`    | `bool`            | `False`                                      | Jika `true`, konversi juga angka tunggal `"nol"`–`"sembilan"` tanpa konteks numerik. |
| `lhotse.strip_trailing_period_prob` | `float`        | `0.0`                                        | Probabilitas deterministik (berbasis hash `utt_id`) untuk menghapus bias titik (`.`) di akhir kalimat. |
| `lhotse.strip_incomplete_trailing_period` | `bool`   | `False`                                      | Hapus titik (`.`) akhir bila kalimat berakhir pada kata tugas menggantung (`dan`, `yang`, `di`, dll.). |
| `lhotse.period_bias_seed`        | `int`             | `42`                                         | Random seed deterministik untuk `strip_trailing_period_prob`.             |
| `lhotse.hf_repo`                 | `Optional[str]`   | `None`                                       | Repo dataset HF (mis. `user/indo-asr-shar`) untuk streaming upload shard. |
| `lhotse.hf_path_prefix`          | `Optional[str]`   | `None`                                       | Subpath di dalam `hf_repo` (`gs2`, `cv`, `yodas`) agar corpus terpisah.   |
| `lhotse.delete_after_upload`     | `bool`            | `True`                                       | Hapus file shard lokal segera setelah terunggah ke HF Hub.                |
| `lhotse.keep_cuts_local`         | `bool`            | `False`                                      | Hapus `recording.*.tar` setelah upload tetapi simpan `cuts.*.jsonl.gz`.   |
| `lhotse.max_pending_uploads`     | `int`             | `2`                                          | Antrean maksimum file shard sebelum memberi backpressure ke penulis Shar. |
| `lhotse.shard_offset`            | `int`             | `0`                                          | Indeks awal penomoran shard Shar (untuk paralel `--hf_slice`).            |
| `lhotse.min_turns`               | `int`             | `2`                                          | Jumlah giliran pembicara minimum per audio multi-turn (`augment-multi-turn`). |
| `lhotse.max_turns`               | `int`             | `4`                                          | Jumlah giliran pembicara maksimum per audio multi-turn (`augment-multi-turn`). |
| `lhotse.min_turn_duration_sec`   | `float`           | `0.5`                                        | Durasi minimum tiap giliran sumber (detik).                               |
| `lhotse.max_turn_duration_sec`   | `float`           | `10.0`                                       | Durasi maksimum tiap giliran sumber (detik).                              |
| `lhotse.gap_min_sec`             | `float`           | `0.15`                                       | Jeda hening minimum antar giliran pembicara (detik).                      |
| `lhotse.gap_max_sec`             | `float`           | `0.8`                                        | Jeda hening maksimum antar giliran pembicara (detik).                     |
| `lhotse.normalize_rms`           | `bool`            | `True`                                       | Samakan kekerasan (RMS) antar giliran sebelum digabung.                   |
| `lhotse.pool_size`               | `int`             | `256`                                        | Ukuran buffer kandidat giliran untuk menghindari sumber berulang berurutan. |
| `lhotse.repeat_source`           | `Optional[bool]`  | `None`                                       | Ulangi iterasi Shar sumber (`None` = otomatis `True` jika `max_hours`/`max_samples` diisi). |
| `lhotse.max_source_passes`       | `int`             | `100`                                        | Batas maksimum pengulangan pass Shar sumber saat mengejar `max_hours`.    |
| `lhotse.musan_dir`               | `Optional[str]`   | `None`                                       | Direktori MUSAN lokal (`augment-noise`).                                  |
| `lhotse.musan_subsets`           | `Tuple[str, ...]` | `("noise", "music")`                         | Subset MUSAN yang dipakai (`noise`, `music`, `speech`).                   |
| `lhotse.download_musan`          | `bool`            | `False`                                      | Unduh arsip MUSAN OpenSLR jika `musan_dir` kosong.                        |
| `lhotse.noise_bank`              | `Optional[str]`   | `None`                                       | Path bank noise alternatif (folder, `.pt`, atau `.jsonl`).                |
| `lhotse.snr_min_db`              | `float`           | `0.0`                                        | Batas bawah SNR (dB) untuk pencampuran noise (`augment-noise`).           |
| `lhotse.snr_max_db`              | `float`           | `20.0`                                       | Batas atas SNR (dB) untuk pencampuran noise (`augment-noise`).            |
| `lhotse.id_prefix`               | `str`             | `"ns"`                                       | Prefix ID cut unik (`augment-noise`, terpisah dari `mt` multi-turn).      |

---

## 5. CLI Arguments per Modul

### 5.1 `turboctc.training.stage1_base`

Menjalankan training Stage 1: `python -m turboctc.training.stage1_base [FLAGS atau HYDRA_OVERRIDES]`.  
Sumber: [stage1_base.py](file:///home/framadhita/Documents/Projects/personal/conformer-CTC-encoder/turboctc/training/stage1_base.py)

| Flag                             | Tipe / Choices                                                                                         | Default     | Deskripsi                                                                     |
| :------------------------------- | :----------------------------------------------------------------------------------------------------- | :---------- | :---------------------------------------------------------------------------- |
| `--preset`                       | `"default"`, `"indonesian_overfit"`, `"indonesian_mini"`, `"indonesian_full"`, `"indonesian_cooldown"` | `"default"` | Preset model (`indonesian_41m` untuk preset non-default) & `BaseTrainConfig`. |
| `--vocab_size`                   | `int`                                                                                                  | `2560`      | Ukuran vocab (dipakai saat `--preset != default`).                            |
| `--manifest`                     | `str`                                                                                                  | `None`      | Path manifest JSONL training.                                                 |
| `--val_manifest`                 | `str`                                                                                                  | `None`      | Path manifest JSONL validasi.                                                 |
| `--shard_urls`                   | `str`                                                                                                  | `None`      | Glob/brace/URL WebDataset `.tar` shard training.                              |
| `--val_shard_urls`               | `str`                                                                                                  | `None`      | Glob/brace/URL WebDataset `.tar` shard validasi.                              |
| `--lhotse_cuts`                  | `str`                                                                                                  | `None`      | Path/glob manifest Lhotse `CutSet` training.                                  |
| `--lhotse_recordings`            | `str`                                                                                                  | `None`      | Path manifest Lhotse `RecordingSet` training.                                 |
| `--lhotse_supervisions`          | `str`                                                                                                  | `None`      | Path manifest Lhotse `SupervisionSet` training.                               |
| `--lhotse_shar_dir`              | `str`                                                                                                  | `None`      | Direktori Lhotse Shar training.                                               |
| `--val_lhotse_cuts`              | `str`                                                                                                  | `None`      | Path/glob manifest Lhotse `CutSet` validasi.                                  |
| `--val_lhotse_shar_dir`          | `str`                                                                                                  | `None`      | Direktori Lhotse Shar validasi.                                               |
| `--tokenizer`                    | `str`                                                                                                  | `None`      | Path file SentencePiece `.model`.                                             |
| `--output_dir`                   | `str`                                                                                                  | `None`      | Override `train_cfg.output_dir`.                                              |
| `--resume`                       | `str`                                                                                                  | `None`      | `"auto"` atau path checkpoint untuk resume.                                   |
| `--total_steps`                  | `int`                                                                                                  | `None`      | Override `train_cfg.total_steps`.                                             |
| `--warmup_steps`                 | `int`                                                                                                  | `None`      | Override `train_cfg.warmup_steps`.                                            |
| `--warmup_strategy`              | `"linear"`, `"onecycle"`                                                                               | `None`      | Override `train_cfg.warmup_strategy`.                                         |
| `--max_batch_duration`           | `float`                                                                                                | `None`      | Override `train_cfg.max_batch_duration_sec`.                                  |
| `--bucket_pool_size`             | `int`                                                                                                  | `None`      | Override `train_cfg.bucket_pool_size`.                                        |
| `--grad_accum`                   | `int`                                                                                                  | `None`      | Override `train_cfg.grad_accum_steps`.                                        |
| `--grad_clip_norm`               | `float`                                                                                                | `None`      | Override `train_cfg.grad_clip_norm`.                                          |
| `--initial_lr`                   | `float`                                                                                                | `None`      | Override `train_cfg.initial_lr`.                                              |
| `--max_lr`                       | `float`                                                                                                | `None`      | Override `train_cfg.max_lr`.                                                  |
| `--spec_augment_warmup_steps`    | `int`                                                                                                  | `None`      | Override `train_cfg.spec_augment_warmup_steps`.                               |
| `--no_spec_augment`              | flag (`store_true`)                                                                                    | `False`     | Set `train_cfg.spec_augment_enabled = False`.                                 |
| `--abort_on_blank_collapse_step` | `int`                                                                                                  | `None`      | Step ambang deteksi blank collapse (`<= 0` menonaktifkan).                    |
| `--num_workers`                  | `int`                                                                                                  | `None`      | Override `train_cfg.num_workers`.                                             |
| `--save_every_steps`             | `int`                                                                                                  | `None`      | Override `train_cfg.save_every_steps`.                                        |
| `--amp_dtype`                    | `"auto"`, `"bf16"`, `"fp16"`, `"fp32"`                                                                 | `None`      | Override `train_cfg.amp_dtype`.                                               |
| `--strategy`                     | `str`                                                                                                  | `None`      | Strategi Lightning Fabric (`"auto"`, `"ddp"`, dll.).                          |
| `--tensorboard`                  | flag (`store_true`)                                                                                    | `False`     | Aktifkan TensorBoard logging.                                                 |
| `--comet`                        | flag (`store_true`)                                                                                    | `False`     | Aktifkan Comet ML logging.                                                    |
| `--comet_project`                | `str`                                                                                                  | `None`      | Nama project Comet ML.                                                        |
| `--comet_workspace`              | `str`                                                                                                  | `None`      | Workspace Comet ML.                                                           |
| `--comet_experiment_key`         | `str`                                                                                                  | `None`      | Experiment key Comet ML untuk resume.                                         |
| `--smoke_test`                   | flag (`store_true`)                                                                                    | `False`     | Jalankan smoke test sintetis.                                                 |

---

### 5.2 `turboctc.prepare.lhotse`

Menjalankan pipeline Lhotse + SentencePiece: `python -m turboctc.prepare.lhotse <SUBCOMMAND> [FLAGS]` atau mode Hydra (`lhotse.action=...`).  
Sumber: [cli.py](file:///home/framadhita/Documents/Projects/personal/conformer-CTC-encoder/turboctc/prepare/lhotse/cli.py)

#### Subcommand `prepare-gs2`

| Flag           | Tipe                | Default  | Wajib | Deskripsi                                                        |
| :------------- | :------------------ | :------- | :---- | :--------------------------------------------------------------- |
| `--corpus_dir` | `str`               | —        | Ya    | Direktori dataset GigaSpeech 2 lokal (berisi `data/<lang>/...`). |
| `--output_dir` | `str`               | —        | Ya    | Direktori output manifest Lhotse.                                |
| `--languages`  | `str+`              | `["id"]` | Tidak | Kode bahasa yang disiapkan (`id`, `th`, `vi`).                   |
| `--num_jobs`   | `int`               | `1`      | Tidak | Jumlah worker paralel Lhotse.                                    |
| `--no_cuts`    | flag (`store_true`) | `False`  | Tidak | Jangan buat file `gigaspeech2-<lang>_cuts_<part>.jsonl.gz`.      |

#### Subcommand `subset`

| Flag                   | Tipe                | Default | Wajib   | Deskripsi                                  |
| :--------------------- | :------------------ | :------ | :------ | :----------------------------------------- |
| `--cuts`               | `str`               | `None`  | Tidak\* | Path/glob manifest `CutSet`.               |
| `--recordings`         | `str`               | `None`  | Tidak\* | Path manifest `RecordingSet`.              |
| `--supervisions`       | `str`               | `None`  | Tidak\* | Path manifest `SupervisionSet`.            |
| `--shar_dir`           | `str`               | `None`  | Tidak\* | Direktori Lhotse Shar.                     |
| `--output_manifest`    | `str`               | —       | Ya      | Path output manifest subset (`.jsonl.gz`). |
| `--min_duration`       | `float`             | `2.0`   | Tidak   | Durasi minimum cut (detik).                |
| `--max_duration`       | `float`             | `15.0`  | Tidak   | Durasi maksimum cut (detik).               |
| `--max_hours`          | `float`             | `150.0` | Tidak   | Anggaran durasi maksimum subset (jam).     |
| `--max_cuts`           | `int`               | `None`  | Tidak   | Batas jumlah cut maksimum.                 |
| `--no_shuffle`         | flag (`store_true`) | `False` | Tidak   | Jangan acak cut sebelum sampling.          |
| `--seed`               | `int`               | `42`    | Tidak   | Seed pengacakan.                           |
| `--tokenizer`          | `str`               | `None`  | Tidak   | Path `.model` untuk filter CTC.            |
| `--filter_ctc_invalid` | flag (`store_true`) | `False` | Tidak   | Aktifkan filter validitas panjang CTC.     |

_\*Salah satu sumber input (`--cuts`, `--recordings`, atau `--shar_dir`) harus diisi._

#### Subcommand `to-shar`

| Flag             | Tipe / Choices             | Default  | Wajib   | Deskripsi                                                 |
| :--------------- | :------------------------- | :------- | :------ | :-------------------------------------------------------- |
| `--cuts`         | `str`                      | `None`   | Tidak\* | Path/glob manifest `CutSet`.                              |
| `--recordings`   | `str`                      | `None`   | Tidak\* | Path manifest `RecordingSet`.                             |
| `--supervisions` | `str`                      | `None`   | Tidak\* | Path manifest `SupervisionSet`.                           |
| `--shard_urls`   | `str`                      | `None`   | Tidak\* | Glob `.tar` WebDataset untuk dikonversi langsung ke Shar. |
| `--output_dir`   | `str`                      | —        | Ya      | Direktori output Lhotse Shar.                             |
| `--audio_format` | `"flac"`, `"wav"`, `"mp3"` | `"flac"` | Tidak   | Format audio dalam tar Shar.                              |
| `--shard_size`   | `int`                      | `1000`   | Tidak   | Jumlah cut per shard Shar.                                |
| `--num_jobs`     | `int`                      | `1`      | Tidak   | Jumlah proses paralel `to_shar`.                          |
| `--max_hours`    | `float`                    | `None`   | Tidak   | Batas jam saat konversi dari `--shard_urls`.              |
| `--hf_repo`      | `str`                      | `None`   | Tidak   | Repo dataset HF untuk streaming upload shard dari `--shard_urls`. |
| `--hf_path_prefix` | `str`                    | `None`   | Tidak   | Subpath di dalam `--hf_repo` (mis. `gs2`).                |
| `--no_delete_after_upload` | flag (`store_true`) | `False` | Tidak  | Simpan file shard lokal setelah diunggah ke HF.           |
| `--keep_cuts_local` | flag (`store_true`)     | `False`  | Tidak   | Simpan `cuts.*.jsonl.gz` lokal sambil tetap menghapus `.tar`. |
| `--max_pending_uploads` | `int`               | `2`      | Tidak   | Batas antrean background upload HF.                       |
| `--shard_offset` | `int`                      | `0`      | Tidak   | Indeks awal penomoran shard Shar.                         |

_\*Isi `--shard_urls` atau `--cuts` / `--recordings`._

#### Subcommand `train-tokenizer`

| Flag              | Tipe   | Default   | Wajib   | Deskripsi                                                       |
| :---------------- | :----- | :-------- | :------ | :-------------------------------------------------------------- |
| `--cuts`          | `str`  | `None`    | Tidak\* | Path/glob manifest `CutSet`.                                    |
| `--supervisions`  | `str`  | `None`    | Tidak\* | Path manifest `SupervisionSet`.                                 |
| `--shar_dir`      | `str`  | `None`    | Tidak\* | Direktori Lhotse Shar lokal atau URI `hf://owner/repo[/subdir]` (hanya membaca metadata `cuts.*.jsonl*`). |
| `--output_prefix` | `str`  | —         | Ya      | Prefix output tokenizer (`.model`, `.vocab`, `.corpus.txt`).    |
| `--vocab_size`    | `int+` | `[2560]`  | Tidak   | Satu atau beberapa ukuran vocab BPE (mis. `512 1024 2048 2560`). |
| `--max_lines`     | `int`  | `2000000` | Tidak   | Jumlah kalimat maksimum dari manifest.                          |
| `--num_threads`   | `int`  | `None`    | Tidak   | Jumlah thread SentencePiece.                                    |
| `--text_mode`     | `"lowercase"`, `"pnc"` | `"lowercase"` | Tidak | Mode normalisasi teks korpus BPE.                         |
| `--no_numbers_to_words` | flag (`store_true`) | `False` | Tidak | Jangan ekspansi digit ke kata terbilang Indonesia.           |

_\*Isi salah satu dari `--cuts`, `--supervisions`, atau `--shar_dir` (mendukung comma-list direktori lokal maupun `hf://owner/repo[/subdir]`)._

#### Subcommand `export-hf-shar`

Mengekspor langsung dari Hugging Face (`gs2`, `cv`, `yodas`, `lemas`, `hf`) ke direktori Lhotse Shar terpisah (`--source`, `--output_dir`, `--yodas_repo`, `--yodas_subset`, `--yodas_config`, `--yodas_require_pnc`, `--lemas_repo`, `--lemas_config`, `--cv_source`, `--hf_dataset`, `--hf_config`, `--hf_text_column`, `--hf_audio_column`, `--hf_dataset_name`, `--hf_trust_remote_code`, `--hf_no_streaming`, `--hf_slice`, `--text_mode`, `--no_numbers_to_words`, `--pnc_model`, `--pnc_mode`, `--pnc_cache_db`, `--pnc_batch_size`, `--max_hours`, `--shard_size`), serta mendukung streaming upload & hapus lokal otomatis (`--hf_repo`, `--hf_path_prefix`, `--no_delete_after_upload`, `--keep_cuts_local`, `--max_pending_uploads`, `--shard_offset`). Saat selesai, perintah ini juga mengunggah `shar_index.json` (`shar_index.<offset>.json` jika `--shard_offset > 0`) agar statistik jam untuk temperature balancing langsung terbaca tanpa memindai ulang semua manifest.

#### Subcommand `restore-pnc`

Menjalankan restorasi P&C batched (`Horizon-Labs/multilingual-punctuation-truecase-small`) pada `--cuts` atau `--shar_dir` (`cuts.*.jsonl.gz` diperbarui atomik tanpa menyentuh audio `.tar`), mendukung `--pnc_mode`, `--pnc_cache_db`, `--pnc_batch_size`, `--no_numbers_to_words`, `--words_to_numbers`, `--strip_incomplete_trailing_period`, `--strip_trailing_period_prob`, `--period_bias_seed`, serta `--hf_repo` dan `--hf_path_prefix` untuk mengunggah ulang `cuts.*.jsonl.gz` dan `shar_index.json` yang telah diperbarui.

#### Subcommand `adjust-pnc`

Post-processing ringan khusus metadata `cuts.*.jsonl*` (lokal atau `hf://`) tanpa menjalankan ulang model P&C dan tanpa menulis ulang audio `.tar`. Digunakan untuk mengurangi bias titik akhir (`.`) lewat `--strip_incomplete_trailing_period` (aktif default; nonaktifkan dengan `--no_strip_incomplete_trailing_period`), `--strip_trailing_period_prob`, dan `--period_bias_seed`, serta mengonversi angka terbilang verbose bahasa Indonesia menjadi digit lewat `--words_to_numbers` (opsional `--convert_single_digit`). Contoh: `python -m turboctc.prepare.lhotse adjust-pnc --shar_dir hf://user/repo/gs2 --words_to_numbers --strip_trailing_period_prob 0.35`.

#### Subcommand `augment-multi-turn`

Membaca Lhotse Shar yang sudah ada (`--shar_dir`, mendukung comma-list lokal atau `hf://`) lalu menggabungkan beberapa giliran pembicara (`--min_turns`, `--max_turns`) dengan jeda hening (`--gap_min_sec`, `--gap_max_sec`) dan normalisasi RMS (`--no_normalize_rms` untuk menonaktifkan) menjadi Lhotse Shar multi-turn baru di `--output_dir`. Mendukung batas volume output lewat `--max_hours` (mis. `1200`) dan `--max_samples` (secara otomatis mengulang pass sumber dengan seed acak baru hingga target jam tercapai, dikontrol oleh `--repeat_source` / `--no_repeat_source` dan `--max_source_passes`), batas durasi `--min_duration` / `--max_duration`, `--text_mode`, serta streaming upload HF (`--hf_repo`, `--hf_path_prefix`, `--keep_cuts_local`, `--shard_offset`). Untuk mode Hydra, gunakan preset `lhotse=augment_multi_turn` agar default `min_duration_sec=1.0`, `max_duration_sec=25.0`, `max_hours=null`, dan `text_mode=pnc` aktif otomatis.

#### Subcommand `augment-noise`

Membaca Lhotse Shar dasar (`--shar_dir`, lokal atau `hf://`) lalu mencampurkannya dengan klip MUSAN (`--musan_dir` atau `--download_musan`, default `--musan_subsets noise music`, atau `--noise_bank`) pada SNR `--snr_min_db`..`--snr_max_db` (default `0.0`–`20.0` dB). Menghasilkan ID unik berprefix `--id_prefix ns` (berbeda dari `mt_*` pada multi-turn), mendukung batas volume `--max_hours` (mis. `300`) / `--max_samples` dengan multi-pass otomatis, serta upload ke folder HF terpisah melalui `--hf_repo` dan `--hf_path_prefix`. Untuk mode Hydra, gunakan `lhotse=augment_noise`.

---

### 5.3 `turboctc.prepare.gigaspeech2`

Pipeline Gate 1 CPU-only: `python -m turboctc.prepare.gigaspeech2 [FLAGS]`.  
Sumber: [gigaspeech2.py](file:///home/framadhita/Documents/Projects/personal/conformer-CTC-encoder/turboctc/prepare/gigaspeech2.py)

| Flag                       | Tipe / Choices      | Default   | Wajib               | Deskripsi                                                          |
| :------------------------- | :------------------ | :-------- | :------------------ | :----------------------------------------------------------------- |
| `--source`                 | `"hf"`, `"tsv"`     | —         | Ya                  | Sumber data: HuggingFace `speechcolab/gigaspeech2` atau TSV lokal. |
| `--tsv_path`               | `str`               | `None`    | Jika `--source tsv` | Path file TSV (`audio_path<TAB>text[<TAB>duration]`).              |
| `--split`                  | `str`               | `"train"` | Tidak               | Nama split (`train`, `train_refined`, `train_raw`, `dev`, `test`). |
| `--output_dir`             | `str`               | —         | Ya                  | Direktori output JSONL, shard `.tar`, dan tokenizer.               |
| `--tokenizer_model`        | `str`               | `None`    | Tidak               | Path model SentencePiece `.model` yang sudah ada.                  |
| `--train_tokenizer`        | flag (`store_true`) | `False`   | Tidak               | Latih SentencePiece BPE sebelum memproses audio.                   |
| `--vocab_size`             | `int`               | `2560`    | Tidak               | Ukuran kosakata BPE saat melatih tokenizer.                        |
| `--min_duration`           | `float`             | `0.5`     | Tidak               | Durasi minimum audio (detik).                                      |
| `--max_duration`           | `float`             | `25.0`    | Tidak               | Durasi maksimum audio (detik).                                     |
| `--max_hours`              | `float`             | `None`    | Tidak               | Batas jam audio yang diekspor (mis. `50` untuk Gate 3).            |
| `--max_samples`            | `int`               | `None`    | Tidak               | Batas jumlah sampel input.                                         |
| `--write_tar_shards`       | flag (`store_true`) | `False`   | Tidak               | Tulis WebDataset `.tar` shard (FLAC 16 kHz mono + JSON).           |
| `--shard_size_mb`          | `int`               | `1024`    | Tidak               | Ukuran rotasi tiap `.tar` shard (MB).                              |
| `--num_workers`            | `int`               | `None`    | Tidak               | Jumlah worker CPU (`None` = semua CPU).                            |
| `--hf_repo`                | `str`               | `None`    | Tidak               | Repo HuggingFace Dataset untuk upload shard otomatis.              |
| `--no_delete_after_upload` | flag (`store_true`) | `False`   | Tidak               | Pertahankan shard lokal setelah di-upload ke HF.                   |
| `--max_pending_uploads`    | `int`               | `2`       | Tidak               | Jumlah maksimum antrian upload shard ke HF.                        |
| `--hf_slice`               | `str`               | `None`    | Tidak               | Slice stream HF berformat `K/N` (mis. `0/4`).                      |

---

### 5.4 `convert.py`

Konversi checkpoint PyTorch (`.pt`) ke `.safetensors`: `python convert.py [FLAGS]`.  
Sumber: [convert.py](file:///home/framadhita/Documents/Projects/personal/conformer-CTC-encoder/convert.py#L18-L42)

| Flag                     | Tipe / Choices                         | Default         | Deskripsi                                                    |
| :----------------------- | :------------------------------------- | :-------------- | :----------------------------------------------------------- |
| `-i`, `--input`          | `str`                                  | `"best_wer.pt"` | Path checkpoint PyTorch `.pt` input.                         |
| `-o`, `--output`         | `str`                                  | `None`          | Path output `.safetensors` (default: `<input>.safetensors`). |
| `--precision`, `--dtype` | `"keep"`, `"fp32"`, `"fp16"`, `"bf16"` | `"keep"`        | Target casting presisi tensor floating-point.                |
