# Class 2 Dual Encoder V2: self-play hard negatives

## Goal

This experiment tests whether a spectrum/structure dual encoder improves Class 2 ranking when trained against the impostors that fooled Dual Encoder V1. It keeps the PubChem database, mass windows, confirmation cohort, and evaluation protocol fixed. V2 is a comparative development experiment: the 200-molecule confirmation cohort was already inspected during V1 development, so these numbers are not a fresh validation estimate.

The system receives measured spectra and permitted measurement metadata. It does not receive the validation molecule's true formula. The auxiliary formula/ring labels are calculated from training structures only and are used only as training targets.

## Data and exclusions

- Training source: the current `data/train.parquet` (SHA-256 recorded in `train_config.json`).
- Eligible fitting data: **266,155 official structure identities** and **2,337,266 spectrum rows**. Every eligible spectrum row is shuffled into and used once per epoch for all three epochs.
- Identity matching and exclusions use the same tautomer-normalized connectivity key as the scoring pipeline.
- **8,040 reserved identity keys** are excluded from fitting and from mined/replay negatives.
- No visible `test.parquet` data, final-holdout labels, or confirmation labels were used for fitting, mining, checkpoint selection, or tuning.
- The fixed 200-molecule confirmation cohort has **197/200** truths in its ±10 ppm PubChem windows. Each model is evaluated against the same **2,329,539 candidate/query rows**; the candidate list is not truncated before scoring.

## Negative mining

For each of 266,155 fitting identities, the script sampled up to 128 PubChem rows from its neutral-mass ±10 ppm window using seed `20261105`. The sample contained 23,857,233 unique PubChem rows. Official tautomer-normalized keys collapsed these to 21,539,994 valid distinct candidate structures; 1,610 sampled rows were invalid or could not be keyed.

Frozen V1 encoded the sampled structures and the mean spectrum embedding for each fitting identity. V2 retained up to six highest-scoring wrong structures by V1 cosine, then up to two distinct negatives from the clean V1 hard-negative table. When replay entries overlapped or were unavailable, the next hardest sampled candidates filled the open slots. Truths and reserved keys were excluded before writing the table.

| Negative source | Slots |
|---|---:|
| Newly mined V1 dual-encoder impostors | 1,585,296 |
| V1 hard-negative replay | 527,823 |
| Total non-empty negative slots | 2,113,119 |
| Identities with all 8 slots filled | 264,097 / 266,155 |

The negative audit found **zero truth collisions** and **zero reserved-key collisions**.

## Model and training

V2 warm-starts both towers from the frozen V1 checkpoint (`class2_dual_encoder_pubchem_v1/selected.pt`). It keeps the V1 spectrum encoder and GNN/fingerprint structure tower, adds a 12-value spectrum-side auxiliary head for normalized C/H/N/O/P/S/F/Cl/Br/I counts plus total and aromatic ring counts, and trains against the eight identity-level negatives.

The objective is margin-hard InfoNCE with a 0.03 positive cosine margin, plus 0.2 in-batch contrastive loss, 0.05 fingerprint BCE, and 1.0 Smooth-L1 formula/ring regression. The learnable temperature started from V1 and finished at 0.02777. Training used AdamW, batch size 192, a cosine learning-rate schedule from 2e-4 to 1e-5, and three full epochs.

| Epoch | Hard ranking loss | In-batch loss | Fingerprint BCE | Formula/ring loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.69870 | 0.57954 | 0.21015 | 0.001612 | 0.82673 |
| 2 | 0.40700 | 0.48373 | 0.21008 | 0.001338 | 0.51559 |
| 3 | 0.28623 | 0.39620 | 0.20948 | 0.001294 | 0.37723 |

These are training diagnostics, not molecule-recovery metrics. The three epochs each saw exactly 2,337,266 rows. The recorded training-loop runtime was **3,138 seconds (52.3 minutes)** on an NVIDIA GeForce RTX 5090; peak allocated memory reported by this process was 3.03 GB. Other work shared the GPU during the run.

Preprocessing runtimes were: official-key canonicalization **1,296 s**, V1 fitting-query embedding **82 s**, V1 sampled-candidate graph encoding **455 s**, negative selection **142 s**, and V2 training-graph cache construction **87 s**. The final cached confirmation scoring pass took **34 s**; its 2.26M V2 confirmation candidate embeddings had been produced in the preceding evaluation pass. The full 21.54M-structure V1 candidate embedding used a 10.8 GB float16 disk cache and was computed in batches.

### Formula/ring diagnostics

On the confirmation cohort, using only the spectra and permitted metadata at prediction time:

- Mean absolute error over the 12 normalized descriptors: **0.02186**.
- Exact elemental formula after converting predictions back to rounded element counts: **7/200 (3.5%)**.
- Exact match across all ten element counts and both ring counts: **5/200 (2.5%)**.
- Normalized descriptor MAE by element: C 0.0102, H 0.0155, N 0.0333, O 0.0402, P 0.0019, S 0.0286, F 0.0347, Cl 0.0149, Br 0.0043, I 0.0013. Ring-count MAE was 0.0373 and aromatic-ring-count MAE 0.0401.

Exact formula prediction is not the task metric; it is a strict supporting diagnostic. Candidate mass filtering continues to come from the measured precursor/adduct calculation.

## Confirmation results: same candidates, V1 versus V2

All 200 molecules were scored, including the three whose truths were outside the PubChem mass window; missing truths contribute zero to MRR@25. Metrics use the official tautomer-normalized structure key.

| Method | In-window truth | Rank 1 | Top 5 | Top 25 | Top 100 | Top 1,000 | MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 dual encoder | 197/200 | 58/200 | 101/200 | 145/200 | 176/200 | 193/200 | 0.38856 |
| V2 self-play hard-negative | 197/200 | **65/200** | **131/200** | **164/200** | **184/200** | **194/200** | **0.46479** |
| V2 auxiliary fingerprint only | 197/200 | 3/200 | 15/200 | 34/200 | 65/200 | 133/200 | 0.04280 |
| V2 fingerprint/dual fusion, β=0.25 | 197/200 | 23/200 | 50/200 | 95/200 | 130/200 | 177/200 | 0.18548 |
| V2 fingerprint/dual fusion, β=0.50 | 197/200 | 47/200 | 102/200 | 143/200 | 168/200 | 193/200 | 0.35844 |
| V2 fingerprint/dual fusion, β=0.75 | 197/200 | 62/200 | 123/200 | 162/200 | 181/200 | 193/200 | 0.45347 |

V2 dual scoring adds **0.07623 MRR@25** on this previously inspected cohort. Rank 1 increased by 7 net molecules, top 5 by 30, top 25 by 19, and top 100 by 8. The standalone V2 fingerprint head scores **0.04280 MRR@25**, below the established standalone V1 fingerprint baseline of **0.05848**. Fixed-weight fusions did not beat V2 dual-only; β=0.75 was closest at 0.45347. No fusion weight was selected on this cohort.

Paired per-molecule changes (V2 gains / V2 losses / both remain within the cutoff):

| Cutoff | Gains | Losses | Both |
|---:|---:|---:|---:|
| 1 | 26 | 19 | 39 |
| 5 | 37 | 7 | 94 |
| 25 | 22 | 3 | 142 |
| 100 | 11 | 3 | 173 |

The rank-1 movement is mixed: 26 molecules improved to rank 1 while 19 that were rank 1 in V1 moved down. The larger net benefit is at ranks 2–25. This is evidence for continued development, not independent confirmation.

## Top-100 handoff

`confirm_ranked_predictions_top100.parquet` contains exactly 100 distinct official structure keys per each of the 200 confirmation molecules (20,000 rows total), ranked by V2. It also carries the V1 and V2 scores. This file is ready as input to a later stage-2 experiment. No cross-attention reranker or forward spectral simulator was run in this experiment.

## Feature edge-case handling

While encoding sampled PubChem structures, the V1 featurizer raised on some valid structures where RDKit marked a bond as not-in-ring even though removing it did not disconnect the graph. V2 uses a local helper (`graph_features_v2.py`) that leaves all V1 features unchanged and sets the two cut-mass fields to zero only for that ambiguous edge, for which a two-fragment mass is undefined. The same helper built V2 training graphs. The V1 implementation and checkpoint were not modified.

## Reproduction and artifacts

Run from the repository root with `/venv/main/bin/python`:

```bash
python experiments/class2_dual_encoder_pubchem_v2/sample_pubchem_windows.py
python experiments/class2_dual_encoder_pubchem_v2/canonicalize_sampled_rows.py
python experiments/class2_dual_encoder_pubchem_v2/encode_training_queries_v1.py
python experiments/class2_dual_encoder_pubchem_v2/encode_sampled_candidates_v1.py
python experiments/class2_dual_encoder_pubchem_v2/select_dual_v1_negatives.py
python experiments/class2_dual_encoder_pubchem_v2/build_v2_training_graph_cache.py
python experiments/class2_dual_encoder_pubchem_v2/train.py
python experiments/class2_dual_encoder_pubchem_v2/evaluate_confirmation_v2.py
```

`train.py` saves resumable `latest.pt` state and epoch checkpoints. Data, split, reserved-key, negative-table, and graph-cache hashes are recorded in `train_config.json` and the associated manifests. Primary outputs are:

- `selected.pt`, `epoch_1.pt`–`epoch_3.pt`, `training_history.json`, `training_runtime.json`
- `negative_mining_manifest.json`, `canonicalization_manifest.json`, `training_graph_cache_manifest.json`
- `confirmation_results_v2.json`, `confirm_per_molecule_ranks_v2.csv`, `confirm_candidate_scores_v2.parquet`
- `confirm_ranked_predictions_top100.parquet` and `confirm_ranked_predictions_top25_v2.parquet`
- `confirm_ranked_predictions_fused_beta_0.25.parquet`, `...beta_0.50.parquet`, and `...beta_0.75.parquet`

Candidate encoding and canonicalization can be resumed from their saved arrays/chunk markers. See `experiment_manifest_v2.json` for SHA-256 hashes of the principal code and result files.

## Interpretation

The result supports the specific hypothesis that self-play negatives and a small formula/ring auxiliary task can improve ordering among a fixed pool of mass-compatible PubChem candidates. It does not improve mass-window coverage, establish a natural-product generalization result, or address genuinely novel Class 3 structures. The confirmation cohort was reused and previously inspected, so the score is comparative development evidence. Next, run any stage-2 reranker only on a newly reserved identity-disjoint cohort or treat its result on this file as exploratory.
