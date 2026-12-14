# Training & Evaluation Memory: Stage 1–3 Indonesian Causal Conformer-CTC

> Session notes documenting Stage 1 training/cooldown metrics, benchmark evaluation (`val_result.txt`), Stage 2 PnC diagnosis & fixes, and Stage 3 planning.
> **Design constraint:** Target deployment is **pure encoder-only greedy CTC** (no KenLM or external language model at inference).

---

## 1. Model & Setup Summary

- **Architecture preset:** `indonesian_41m_causal` (`indonesian_small_causal` in `turboctc/config.py`)
  - 10 Conformer layers (`layers 0, 1` stride-2 subsampling → 12.5 Hz), `hidden_dim=512`, `num_heads=8`, `head_dim=64`, `ff_mult=2`, `intermediate_layer_idx=4`, `vocab_size=2560` (SentencePiece BPE, `<blank>=0`), ~50.85M parameters.
  - **Causal streaming:** `causal=True`, `causal_chunk_size=8` (640 ms chunks), `causal_left_context_chunks=15` (10.24 s left context), plus `AcousticFrontend(causal=True)` (left-padded STFT, running `cummax` floor, causal cumulative CMVN, causal delta).
- **Text normalization:** Trained in **PnC** mode (`text_mode="pnc"`, `numbers_to_words=True`).

---

## 2. Stage 1 Training & Cooldown Brief

### 2.1 Stage 1 Base Training (~83.5k–88k steps, `indonesian_small_base`)
- **Validation metrics (`val`):**
  - `val/wer`: **0.3498** at step `83.5k` (largely plateaued around `~0.35` from step 50k–88k)
  - `val/wer_sub`: `~0.27`
  - `val/wer_del`: `~0.06`
  - `val/wer_ins`: `~0.02`
  - `val/cer`: `~0.14–0.15`
  - `val/loss`: `~1.55`
  - `val/blank_ratio`: `~0.67` (healthy; no blank collapse)
- **Representative validation `[DEV]` samples at end of Stage 1:**
  - `[DEV #1]` `REF`: `'dan sesuatu hal yang sangat tidak terduga terjadi. Korea akan diserang oleh penyerbu dari tempat yang tidak terduga.'`  
    `HYP`: `'sesuatu hal yang sangat tidak terduga terjadi. Korea akan diserang oleh penyerbu dari tempat yang tidak terduga.'` *(dropped initial word `'dan'`; remainder exact)*
  - `[DEV #2]` `REF`: `'Kebijakan isolasi Joseon pada akhirnya berdampak negatif karena akibatnya Korea tertinggal secara teknologi dan pengaruh politik.'`  
    `HYP`: `'Kebijakan isolasi Joson pada akhirnya berdampak negatif karena akibatnya Korea teringgal secara teknologi. dan pengaruh politik.'` *(`Joseon→Joson`, `tertinggal→teringgal`, extra period after `teknologi`)*
  - `[DEV #3]` `REF`: `'Ratu Seon Deok terkenal dengan mendukung kegiatan kesenian dan ilmu pengetahuan. Dia membangun dua bangunan bersejarah yang terkenal di Korea.'`  
    `HYP`: `'Ratu Sondok terkenal dengan mendukung kegiatan kesenian dan ilmu pengetahuan. Dia membangun dua bangunan bersejarah. yang terkenal di Korea.'` *(`Seon Deok→Sondok`, extra period after `bersejarah`)*

### 2.2 Stage 1 Cooldown Run (2,000 steps logged: 500, 1000, 1500, 2000)
- Did **not** improve over Stage 1 `0.3494`:
  - `val/wer`: `0.359` (step 500) → `0.3572` (step 1000) → `0.353` (step 1500) → `0.3555` (step 2000)
  - `val/cer`: `0.136–0.139`
  - `val/loss`: `1.584–1.595`
  - `val/blank_ratio`: `~0.665`
  - `val/wer_sub`: `~0.270–0.272`, `val/wer_del`: `~0.062–0.066`, `val/wer_ins`: `~0.020–0.021`
- **Takeaway:** `val/loss ≈ 1.55` and `val/cer ≈ 13.6–14%` is a genuine capacity/data/causality ceiling for this 50M `ff_mult=2` causal Stage 1 setup (note also `indonesian_cooldown` in `stage1_base.py` resets optimizer state and only ran 2k of 10k steps at `1e-5`).

---

## 3. Stage 1 Benchmark Evaluation (`val_result.txt`)

Evaluated Stage 1 checkpoint across 4 external Indonesian benchmarks (`val_result.txt`):

| Dataset | Samples | WER% | CER% | PnC WER% | PnC Gap | Exact% | S / D / I | RTFx |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `higgs_multilingual_eval_id` | 100 | **7.03** | **1.90** | **11.64** | +4.61 | 69.0 | 36 / 5 / 14 | 788.47x |
| `cv21_id_sea_audiobench` | 1000 | **12.71** | **5.41** | **18.58** | +5.87 | 57.8 | 497 / 99 / 156 | 728.62x |
| `fleurs_id_val` | 350 | **23.96** | **9.99** | **31.89** | +7.93 | 14.6 | 1034 / 190 / 331 | 611.16x |
| `fleurs_id_test` | 687 | **24.25** | **10.05** | **34.20** | +9.95 | 8.9 | 2098 / 448 / 694 | 533.51x |

### Root-Cause Analysis of Observed Errors
1. **Unnormalized digits in FLEURS references (`DIGITS_IN_REF`) — biggest cause of the ~24% FLEURS WER:**
   - The model outputs spoken Indonesian words per `numbers_to_words=True` (e.g., `1978` → `seribu sembilan ratus tujuh puluh delapan`), whereas the FLEURS evaluator compared against raw digits (`1978`, `1767`, `4892`, `19.500`, `21-20`, `23.35`, `150`, `200`, `1940`, `1537`). All 10/10 worst errors in both `fleurs_id_val` and `fleurs_id_test` had `DIGITS_IN_REF`, inflating insertions/substitutions by ~5–7 errors per number.
   - **Action:** Normalize reference numerals with `normalize_indonesian_numbers` during evaluation (and/or add an ITN post-processor if digit output is desired).
2. **PnC whitespace-split penalty (`+4.61%` to `+9.95%`):**
   - `turboctc/training/metrics.py` splits on whitespace (`ref.strip().split()`), so any misplaced period (`teknologi.`, `bersejarah.`) or capitalization difference counts as a full word substitution.
3. **Utterance-onset consonant/word truncation:**
   - Recurring errors at `t=0`: `Kejujuran → ejujuran`, `Meta → eta`, `Dingin → ingin`, `Sejak → ak`, `dan → <deleted>`, `Tom sangat terkejut → .`.
   - Caused by `AcousticFrontend(causal=True)` cumulative CMVN (`turboctc/preprocessing/features.py`): at `t=0`, `cum_var=0` forces frame 0 to exact `0.0`, and the first ~100–200 ms have unstable running mean/variance alongside `left_padding=6` in causal `ConformerConvModule`.
   - *Cannot be fixed purely in `features.py` without retraining from scratch* (changing feature normalization breaks distribution match for the existing Stage 1 weights). Inference-time lead-in silence padding can be tested cautiously, noting `cummax` `logmel_floor_db=8.0` sensitivity.
4. **Greedy CTC token stuttering & orthography slips:**
   - Examples: `seribu sembilan sembilan ratus`, `puluh puluh lima`, `memadam kam`, `restororasi`, `aslilinya`, `jawab jawab`, `kesalahan-k kesalahan`.
   - Plus KBBI compound differences where HYP is actually standard (`di atas` vs REF `diatas`, `siapa pun` vs `siapapun`, `di dalamnya` vs `didalamnya`).
5. **Rare foreign proper nouns:**
   - Examples: `Joseon → Joson`, `Seon Deok → Sondok`, `Brzezinski → d Simski`, `Dragoon → Beragon`, `Machu Picchu → maju biij`, `Zamenhof → Padaenhov`, `Scotturb → Terusotal`.
   - Pure 50M greedy CTC without an LM maps unfamiliar foreign names phonetically; Stage 2/3 will not fix rare proper nouns (since `AuxiliaryAEDDecoder` is discarded at export).
6. **Comparison vs. fine-tuned Whisper-tiny (~10% WER):**
   - Whisper-tiny (39M) starts from 680k hours of multilingual pretraining, uses 30s full bidirectional attention/normalization, and has an autoregressive Transformer decoder (internal LM). `indonesian_41m_causal` is trained from scratch with 640 ms causal streaming and non-autoregressive greedy CTC.

---

## 4. Stage 2 Diagnosis & PnC Fixes Applied

### What Happened in the Previous Stage 2 Run (~6k–6.75k steps)
- `val/wer` started at `~0.285` (step 250) and plateaued at `~0.240–0.244` (`val/wer_sub ≈ 0.165`) from step 3000–5500, with validation predictions appearing **lowercase and without punctuation**.
- **Root cause:** `DistillTrainConfig.text_mode` defaulted to `"lowercase"`, and `stage2_distill.py` copied `model_config` from `stage1_ckpt` without inheriting `train_config.text_mode` / `numbers_to_words`. Consequently:
  - Validation references were stripped to lowercase without punctuation.
  - The `0.3 * ctc_loss` branch forced the Stage 1 PnC encoder to unlearn PnC, while `teacher_topk.sqlite` (if built with `prepare.lhotse stage2`, which defaults to `pnc`) distilled PnC.
- **Additional Stage 2 bottlenecks noted (not yet modified):**
  - `configs/stage2_causal.yaml` uses `distill: default` (`encoder_max_lr=1e-6`, `decoder_dim=1024`), and `indonesian_colab_t4` uses `encoder_max_lr=1e-5`.
  - `stage2_distill.py` uses `build_plateau_linear_scheduler(..., final_lr=0.0, plateau_fraction=0.0)` (ignoring `distill_cfg.min_lr` and having no warmup for the randomly initialized `AuxiliaryAEDDecoder`), and estimates `steps_per_epoch` assuming 4.0s average utterance duration when `steps_per_epoch` is unset.

### Code Changes Implemented (2026-12-14)
1. `turboctc/config.py`:
   - Changed `DistillTrainConfig.text_mode` and `RobustTrainConfig.text_mode` defaults to `"auto"`.
   - Set `text_mode="pnc"` and `numbers_to_words=True` in `DistillTrainConfig.indonesian_colab_t4()`.
2. `turboctc/training/runtime.py`:
   - Added `resolve_text_mode_from_checkpoint(cfg, ckpt, stage_label, is_main)` to inherit `text_mode` and `numbers_to_words` from upstream checkpoints (`train_config` / `distill_config` / `robust_config`) when `"auto"`, fall back to `"lowercase"` if absent, and warn on explicit mismatches.
3. `turboctc/distillation/stage2_distill.py` & `turboctc/finetuning/stage3_robust.py`:
   - Wired `resolve_text_mode_from_checkpoint` after loading `stage1_ckpt` / `stage2_ckpt`.
   - `stage2_distill.py` now logs runtime `text_mode` and `numbers_to_words` and warns if `TeacherTopKStore` metadata `text_mode` mismatches Stage 2.
4. `turboctc/prepare/distill_teacher.py`:
   - Stores `"text_mode"` and `"normalize_indonesian"` in `TeacherTopKStore` metadata.
5. `turboctc/training/evaluation.py`:
   - Added defensive `"auto" -> "lowercase"` fallback in `build_val_batches`.
6. `tests/test_training_distill_finetune.py`, `tests/test_hydra_config.py`, `docs/arguments.md`:
   - Added unit tests for PnC defaults and checkpoint `text_mode` inheritance; updated docs.
   - *Verification note:* `python3 -m py_compile` passed on all modified files; full `pytest` suite still needs to be run in the training environment (where `torch`, `soundfile`, `lightning` are installed).

---

## 5. Stage 2 vs. Stage 3 Plan & Recommendations (Pure Encoder-Only CTC)

1. **Order of operations:**
   - Run **Stage 2 with PnC** first (make sure `teacher_topk.sqlite` was extracted with PnC; start fresh from `stage1_ckpt`, do **not** resume the tainted lowercase `last.pt`), since Stage 3 interpolates `theta_interp = (1 - gamma) * theta_0 + gamma * theta_r` (`gamma=0.4`) and does not improve PnC/lexical accuracy.
   - If Stage 2 PnC does not beat Stage 1, Stage 1's best checkpoint can be passed directly as `robust.stage2_ckpt`.
2. **Improvements recommended for Stage 3 (`turboctc/finetuning/stage3_robust.py`) before running:**
   - Add validation (`evaluate_validation`), JSONL/TB/Comet metric logging, periodic `last.pt` resume, and save raw `theta_r` so multiple `interpolation_gamma` values (`0.2`, `0.4`, `0.6`) can be evaluated offline without retraining.
   - Always pass `robust.total_steps` explicitly for large Lhotse Shar datasets (otherwise `sum(1 for _ in sampler)` scans the full sampler upfront).
   - Prepare real `MUSAN` + `SLR28` banks (`noise_bank_path`, `rir_bank_path`) instead of relying on synthetic noise/RIR fallback, and monitor clean benchmarks (`higgs`, `cv21`) so distortion augmentation does not regress clean WER.
3. **If substantially lower clean WER is needed later (without KenLM):**
   - Scale to `indonesian_100m_causal` (`16L, hidden_dim=512, ff_mult=4`) — or non-causal / larger chunk size if 640 ms streaming is not strictly required — and reduce Stage 1 harsh `-5 dB` noise and synthetic PnC label noise.
