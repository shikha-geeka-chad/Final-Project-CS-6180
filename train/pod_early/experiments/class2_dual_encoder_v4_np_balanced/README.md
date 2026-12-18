# Class 2 Dual Encoder V4: NP-balanced fine-tune

## Question

Does a short natural-product-weighted fine-tune help the V3 spectrum/structure dual encoder rank full-PubChem candidates for natural-product spectra, while preserving its synthetic confirmation performance?

V4 keeps the V3 architecture and starts from the frozen V3 checkpoint. It changes the fitting schedule and the local hard negatives: 80% of scheduled spectra come from natural-product/metabolite identities, 20% are Enveda-180 anchor spectra, and the local candidate negatives are same-formula PubChem candidates outside COCONUT.

## Data and separation

The training source labels were streamed from `data/train.parquet` in Arrow batches; the complete training Parquet was not loaded into memory. Structure assignments use the existing official tautomer-normalized identity keys and the frozen V3 row-to-structure map.

- NP fitting identities: **49,494**, unioned from identities with a `riken`, `gnps`, `msdial`, `massbank`, or `enveda-np-examples` measurement, plus fitting identities in the attached COCONUT index.
- Source overlaps exist, so per-source counts below do not sum to the union.
- Attached COCONUT overlap after the frozen fit/reserved split: **29 structures**. The 250-molecule Enveda NP panel is reserved and remains excluded.
- All **8,040 reserved identities** remain outside fitting and negative labels.
- NP identity spectra: **854,149 rows**. Every eligible spectrum row for those identities was included once.
- Enveda-180 anchor pool: **1,131,027 rows** after excluding selected NP identities. A deterministic sample of **213,537** rows was added without replacement.
- Total schedule: **1,067,686 distinct rows**, exactly 80% NP rows / 20% anchor rows. Each scheduled row was visited once in the epoch.

| Source represented among selected NP identities | Identities |
|---|---:|
| Enveda NP examples | 153 |
| GNPS | 41,456 |
| MassBank | 7,674 |
| MSDIAL | 7,358 |
| RIKEN | 13,037 |
| COCONUT key match | 29 |

These rows overlap across source libraries. See `data_audit.json` for exact frozen counts and hashes.

## Negative candidates

For each selected fitting identity, V4 uses up to six negatives from the V3 source-1 set: V2-ranked, same-formula candidates from the V3 cache-supported PubChem pool. Any key found in COCONUT, any reserved key, and the positive key are removed. The resulting non-COCONUT hard negatives are held fixed during V4 training. V3 had 40,728 of the 49,494 NP identities with at least one such negative; missing slots are masked.

The V3 negative pool is **not** exhaustive full PubChem. V3's negative-mining manifest describes the 1,761,522 cache-supported PubChem candidate universe used. Also, absence from COCONUT does not establish that a molecule is synthetic; “non-COCONUT PubChem negative” is a reproducible catalog-based proxy, not verified provenance.

The loss and architecture are retained from V3: margin InfoNCE, mean-centered same-formula residual InfoNCE, duplicate-masked in-batch InfoNCE, and a small fingerprint auxiliary loss. The spectrum backbone used a 2e-5 learning rate; the projection and structure tower used 5e-5, cosine-decayed to 5e-6. The run was one epoch, batch size 192, on an RTX 5090. No development or final-holdout identity was used for training or checkpoint selection; no checkpoint selection was needed for this one-epoch comparison.

## Results

Both cohorts have already been inspected in prior Class 2 development work. These are comparative development results, not fresh validation or leaderboard estimates. V3 and V4 were scored on the same candidate lists within each cohort. The visible `test.parquet` was not used.

### Slice A: Enveda NP Bruker timsTOF, Full PubChem + COCONUT

There are 93 structures and 417 query spectra; the full mass windows contain the truth for 91/93 structures. The median official-key candidate count was 5,440 for both models. The fixed catalog prior is +0.08 cosine for COCONUT or PubChemLite members. It was selected in previous Slice A development and is replayed unchanged here; no V4-specific prior tuning was done.

| Scorer | Rank 1 | Top 5 | Top 25 | MRR@25 |
|---|---:|---:|---:|---:|
| V3 raw cosine | 9/93 | 25/93 | 47/93 | 0.17985 |
| V4 raw cosine | 10/93 | 26/93 | 47/93 | 0.19825 |
| V3 + frozen 0.08 catalog prior | 20/93 | 39/93 | 65/93 | 0.31380 |
| V4 + frozen 0.08 catalog prior | 20/93 | 41/93 | 65/93 | 0.32548 |

The prior-scored V4 list has a +0.01168 MRR@25 difference from V3, with two additional Top-5 truths and unchanged Top-25 coverage. On paired identities, the prior-scored Top-25 lists had one gain and one loss. Raw V4 had three Top-25 gains and three losses. The user-provided 0.31380 V3 value is the **prior-scored** value; raw Full-PubChem V3 is 0.17985.

### Synthetic Confirmation 200: same full mass-window lists

This previously inspected confirmation set has 258 spectra and 197/200 truths in the mass window.

| Scorer | Rank 1 | Top 5 | Top 25 | MRR@25 |
|---|---:|---:|---:|---:|
| V3 raw cosine | 85/200 | 151/200 | 174/200 | 0.56051 |
| V4 raw cosine | 87/200 | 146/200 | 174/200 | 0.55689 |

For Top 1, V4 had 12 paired gains and 10 losses; for Top 5, 5 gains and 10 losses; for Top 25, 3 gains and 3 losses. The MRR difference is **-0.00363**. V4 preserves Top-25 coverage but is slightly worse overall on this synthetic cohort.

## Interpretation and limitations

This one-epoch fine-tune gives a small positive Slice A comparison under both raw cosine and the frozen catalog prior, while slightly lowering MRR on Synthetic Confirmation 200. Slice A has only 93 molecules and was used previously to inspect the catalog prior; neither set is an untouched final evaluation. This is evidence to continue controlled NP evaluation, not evidence that V4 is the new universal Class 2 leader.

The training signal is limited by the available negative pool and by the catalog proxy. Non-COCONUT candidates are not guaranteed synthetic, the hard-negative universe is cache-supported rather than all 105.9M PubChem structures, and training identities overlap public chemical libraries by design. The frozen 8,040-key exclusions prevent reserved evaluation identities from entering fitting, but do not establish that any pretrained/public resource is free of structure overlap.

## Reproduction and files

```bash
experiments/pretrained_diffms_v1/.venv/bin/python experiments/class2_dual_encoder_v4_np_balanced/prepare_v4_data.py
experiments/pretrained_diffms_v1/.venv/bin/python experiments/class2_dual_encoder_v4_np_balanced/train_v4.py
experiments/pretrained_diffms_v1/.venv/bin/python experiments/class2_dual_encoder_v4_np_balanced/evaluate_confirmation.py
experiments/pretrained_diffms_v1/.venv/bin/python experiments/class2_dual_encoder_v4_np_balanced/evaluate_np_slice_a.py --workers 32 --chunk 2048
```

- `prepare_v4_data.py`, `data_audit.json`: source audit, balanced row schedule, and negative filtering.
- `train_v4.py`, `train_config.json`, `training_history.json`, `training_runtime.json`: one-epoch warm-start fine-tune settings and logs.
- `latest.pt`: resumable training state; `selected.pt`: final one-epoch V4 checkpoint.
- `confirmation_results_v4.json`, `confirm_candidate_scores_v4.parquet`, `confirm_per_molecule_v4.csv`: paired synthetic confirmation evaluation.
- `slice_a_fullpool_results_v4.json`, `slice_a_fullpool_results_v4.parquet`, `slice_a_fullpool_top25_v4.parquet`, `slice_a_fullpool_candidate_scores_v4.parquet`: paired Slice A raw and frozen-prior rankings on Full PubChem + COCONUT.

V3 files and checkpoints were not modified. The final holdout was not scored by V4.
