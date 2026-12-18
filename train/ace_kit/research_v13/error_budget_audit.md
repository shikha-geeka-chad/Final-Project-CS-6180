# CASMI 2026 Phase-1 Error-Budget Forensics & Ace v13 Strategy

**Date:** 2026-12-11 (UTC)  
**Scope:** Quantitative decomposition of the `0.469` MRR@25 error budget (`sanpier-0531 = 0.531` vs `#1 = 0.591`, Gold `#24 ≈ 0.548`) and rigorous empirical testing of Hypotheses 1–4 before launching Phase-2 GPU training on `GPUs 0–6`.

---

## 1. Exact `test.parquet` (400 Visible) vs Validation Benchmarks

| Dataset | Mols | Spectra | Instrument | Merged Multi-CE Spectra | `pos_only` | `dual_mode` | `neg_only` | `na_k_only` | Median Precursor m/z |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`test.parquet` (400 visible)** | **400** | **1,213** | **100% `timsTOF`** | **24.6%** (`20,40,60` & `-60,-40,-20`) | **67.8%** | **24.3%** | **6.8%** | **1.3%** | **329.2 Da** |
| `val_enveda_np` (250) | 250 | 1,184 | 100% `timsTOF` | 34.7% | 40.8% | 52.0% | 7.2% | 0.0% | 353.1 Da |
| `val_fold0_timstof` (500) | 500 | 1,552 | 100% `timsTOF` | 23.5% | 35.6% | 44.0% | 20.0% | 0.4% | 330.2 Da |
| `val_fold0_np` (1,000) | 1,000 | 3,138 | Mixed | 21.6% | 54.1% | 35.0% | 10.0% | 0.9% | 341.1 Da |

**Key Structural Facts on `test.parquet`:**
- **100% Bruker `timsTOF`** (`1,213 / 1,213`), matching `enveda-180` (`1,153,785` spectra in `train.parquet`) and `val_enveda_np`.
- **Adducts:** `[M+H]+` (959), `[M-H]-` (193), `[M+CH2O2-H]-` (31), `[M+Na]+` (22), `[M+NH4]+` (4), `[M+K]+` (2), `[M+Cl]-` (2).
- **CE levels:** `60` (289), `40` (281), `20,40,60` (257), `20` (160), `-40` (81), `-60` (74), `-60,-40,-20` (41), `-20` (30).
- **Visible test `e004` / `e160`:** `12` active (non-library) molecules (`11` covered + `1` blind), with `prefusion` median `25` candidates, `base_tail` median `60` candidates, and `ICE/GL` scoring `793` candidates (`11/11` covered).

---

## 2. Where the `0.469` MRR Loss Lives (Why `#1` Hits `0.591`)

1. **Rank-1 Bottleneck (`KEEP1=True` vs Rank-1 Accuracy & Unlock):**
   - Under `KEEP1=True` (Rank 2–25 only), even an *oracle* reranker gains only `+0.0225` on `sanpier_6P_proxy` (`+0.0433` on `weak_v4g`), whereas **Rank-1 accuracy & unlock** has **4.2×–5.1× more ceiling** (`+0.1067` to `+0.1800` MRR!).
   - **`88.9%` (`88/99`) of `sanpier_6P` Rank-1 errors are DIFFERENT SCAFFOLDS (`Tanimoto < 0.70`)** — meaning better **structural/fragmentation physics discrimination** directly rescues Rank-1!
2. **Exact Remaining Error Budget of the 25-Model `Ace v12` Stack (`clean464`, `MRR = 0.8959–0.8991`, `85/464` errors):**
   - **Oracle(any 1 of 8 model families) = `0.98527`** (`72/85 = 84.7%` of errors are solved by at least one family; only `13/464` are missed by all 8!).
   - **Loss share by mode:**
     - `neg_only` (123 queries): **`42.0%`** of total MRR loss (`v12 = 0.8350`, `GLACIER = 0.7646`, `FIORA v2 = 0.7794`, `ICEBERG = 0.6499`, `MSAlign = 0.6384`, `FragCross = 0.6179`)
     - `pos_only` (170 queries): **`31.7%`** of total MRR loss (`v12 = 0.9101`, `GLACIER = 0.8661`, `FIORA v2 = 0.8477`, `ICEBERG = 0.8023`)
     - `na_k` (46 queries): **`21.6%`** of total MRR loss (`v12 = 0.7734`, `GLACIER = 0.6858`, `FIORA v2 = 0.7298`, `ICEBERG = 0.6381`)
     - `dual_mode` (125 queries): **`4.8%`** of total MRR loss (`v12 = 0.9816`, only 4 errors)
   - **Hardness signature:** Errors have **`mean tan_max_other = 0.5167` vs `0.4440`** on Rank-1 hits — proving that **hard structurally-similar same-formula isomers** are the exact failure mode!
3. **Candidate-Pool Recall & Class-3 Bottleneck:**
   - Real candidate pools are 5×–14× larger than `10`-way `clean464`: `val_enveda_np` median `55` (mean `86.0`), `val_fold0_np` median `54` (mean `90.2`), `val_fold0_timstof` median `108` (mean `140.6`, `55.4%` with `>25` same-formula isomers, `0%` in COCONUT!).
   - Fixed Harvester (`r1_promote=False`) recovers `7/15` missed truths on `val_enveda_np` (`99.2% → 99.6%` Top-25); `MSNovelist v2+v3s1` recovers `69.6%` Top-25 (`0.491` MRR) on masked Class-3.

---

## 3. Empirical Audit of Hypotheses 1–4

### Hypothesis 4 — Zero-Training Forward Inference Upgrades (`FIORA v2` F0 on `clean464`): **TESTED & REJECTED (Baseline Optimal)**
Tested 15 inference/scoring schemes on GPU 0 (`15,971` forward predictions across all `464` queries / `1,701` spectra / `207` merged-CE spectra):
- `base_hyb_mean` (`0.5*ent + 0.5*cos`, single mean-CE, raw mean across spectra): **`0.83698`** (BEST!)
- `merged_hyb_mean` (averaging constituent `{20,40,60}` predicted spectra): `0.83374` (`-0.00324` — hurt because `FIORA v2` already trained on `enveda-180` merged-CE spectra at `mean(ce)`)
- `base_hyb_znorm` (per-spectrum Z-normalization): `0.82306` (`-0.01392` — amplifies noise on flat/low-peak spectra)
- `merged_nl_hyb_mean` (+15% neutral-loss cosine): `0.83217` (`-0.00481`)
- `merged_idf_cos_mean` (within-pool IDF/variance peak weighting): `0.78622` (`-0.05076` — amplifies false-positive hallucinated peaks)
- **Takeaway:** Zero-training heuristics cannot beat `0.5*ent + 0.5*cos` raw mean — real gains MUST come from **stronger trained forward simulators**!

### Hypothesis 2 — Why `ICEBERG-PosNeg` Lags by `-0.10` MRR (`0.743` vs `0.845`):
- `ICEBERG-PosNeg` froze the **positive-only MassSpecGym `FragGNN`** (never trained on negative mode or `Na/K` fragmentation), trained without `ExtLib-Mega-Clean`, and early-stopped at Epoch 6 (`enp = 0.796` vs Epoch 24 `enp = 0.840`). Even at Epoch 24 (`0.840`), `ICEBERG` remains `-0.11` behind `GLACIER` (`0.952`) and `FIORA v2` (`0.956` 5-fold) due to the frozen positive-only fragment generator.

### Hypothesis 1 — Hard-Tanimoto Same-Formula Contrastive & timsTOF-Calibrated Forward Simulators (`Ace-FIORA-v3-HardContr` + `Ace-GLACIER-v3-HardContr`): **#1 HIGHEST-ROI WEAPON (STRONG GO!)**
1. **Why Forward Simulators Dominate Everything Else:**
   - `GLACIER-PosNeg` (`0.8448` F0 / `0.9523` ENP) and `FIORA-PosNeg v2` (`0.8405` F0 / `0.9564` 5-fold ENP / `0.7457` C223) beat EVERY inverse-FP (`0.746`), contrastive embedding (`0.799`), and cross-attention (`0.697–0.751`) model by **`+0.05` to `+0.15` MRR**!
   - AND they directly drive **all 4 Ace mechanisms**: C1 Fusion, Covered 6/6 Unlock (`gl >= 0.20, fi >= 0.25`), Weak Unlock (`fwd3 >= 0.75`), and Blind C2 (`fwd2 >= 0.50`)!
2. **Three Proven Structural Bottlenecks in Current `FIORA v2` & `GLACIER v1`:**
   - **Bottleneck A — Easy Random Decoys:** Both `FIORA v2` (`n_decoys=5`) and `GLACIER v1` (`n_decoys=6`) sampled decoys **uniformly at random** (`mean Tanimoto ~0.20`), NEVER mining **Tanimoto-hardest same-formula isomers** (`mean tan_max_other = 0.517` on errors!).
   - **Bottleneck B — Under-Weighted `timsTOF` (`enveda-180`) + No `foldk_timstof` Selection:** `test.parquet` is **100% timsTOF**, yet `FIORA v2` sampled `pos_timstof` at only `14%` and lumped `neg_timstof` with generic negative spectra! Crucially, in `GLACIER v2` Fold 0, Epoch 18 hit **`0.96429` MRR on `val_enveda_np` (+0.01201 over `GLACIER v1`!)** and Epoch 16 hit **`0.9314` on `neg_only` (+0.0686!)**, yet was discarded because selection ignored timsTOF and `ExtLib-Mega-Clean` unknown-CE noise degraded Orbitrap `comp_mrr`!
   - **Bottleneck C — Modest Contrastive Pressure & Single-Spectrum Loss:** Raising `n_decoys` to **`12` (`6` Tanimoto-Hardest + `6` Random = 13-way Hard Candidate-InfoNCE)** for `FIORA v3` and **`10` (`5` Hardest + `5` Random = 11-way)** for `GLACIER v3`, sharpening `tau` (`0.07 → 0.055`, `0.09 → 0.065`), boosting `contr_weight` (`0.42 → 0.90`, `0.50 → 0.85`), filtering `ExtLib-Mega-Clean` to **clean known-CE + high-quality spectra** for `GLACIER v3`, and selecting strictly on **0%-leak Fold-`k` (`comp_mrr + foldk_timstof`)** with **ZERO peeking at `val_enveda_np`** directly attacks the exact `0.469` error budget!

---

## 4. Phase-2 Execution Plan (Parallel on GPUs `0–6`, Strictly 0%-Leak, Drop-In FP16!)

1. **Shared Leak-Free Data + Hard-Tanimoto Index Builder (`~8 min` CPU/GPU 0):**
   - Reuse `data_cache_fold0.pkl` + build leak-free `data_cache_fold{1..4}.pkl` + strictly Fold-`k` held-out **`vg_timstof` (300 timsTOF `enveda-180` mols/fold, 0% overlap with `val_enveda_np` or Fold-`k` train!)**.
   - Precompute **Tanimoto-Hardest Top-16 Same-Formula Isomer Neighbors** strictly inside each fold's leak-free `train_isomers` (asserting `0` overlap with `heldout_foldk_ik14 ∪ val_enveda_np`).
2. **Weapon 1 (GPUs `0–4`, 5 folds in parallel, ~70–90 min wall time):**
   - **`Ace-FIORA-v3-HardContr` (5 Folds, `24.4 MB` FP16/fold, exact drop-in compatible with `ace_infer.py`!)**
   - Warm-started from 5-fold `FIORA v2`, trained with **13-way Hard-Tanimoto (`6` hardest + `6` random) Same-Formula InfoNCE (`contr_weight=0.90, tau=0.055`)**, timsTOF-boosted all-polarity buckets (`neg_np, neg_timstof, na_k, pos_timstof, pos_np`), clean `ExtLib-Mega-Clean`, strict 0%-leak Fold-`k` (`comp_800 + foldk_timstof`) selection!
3. **Weapon 2 (GPUs `5–6`, 5 folds via 2-GPU DDP, ~90–110 min wall time in parallel with Weapon 1):**
   - **`Ace-GLACIER-v3-HardContr` (5 Folds, `30.3 MB` FP16/fold, exact drop-in compatible with `gl_runner.py`!)**
   - Warm-started from 5-fold `GLACIER-PosNeg v1`, trained with **11-way Hard-Tanimoto (`5` hardest + `5` random) Same-Formula InfoNCE (`contr_weight=0.85, tau=0.065`)**, timsTOF-boosted all-polarity buckets + **known-CE-only** clean `ExtLib-Mega-Clean` (eliminating `v2`'s unknown-CE drift!), strict 0%-leak Fold-`k` (`comp_800 + foldk_timstof`) selection!
