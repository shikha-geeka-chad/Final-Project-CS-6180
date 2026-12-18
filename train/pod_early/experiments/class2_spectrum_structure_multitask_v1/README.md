# Class 2 spectrum-to-structure-feature model

## Plain-language summary

For Class 2, the correct structure has no usable reference spectrum. The model therefore reads each measured spectrum and predicts a compact description of the molecule: a 512-bit structural fingerprint, three ring counts, and four chemical-group probabilities. At prediction time, precursor mass is still calculated from the measured precursor m/z, adduct, and charge. It sets the PubChem search window; the neural model does not estimate or replace it.

RDKit calculates the same feature targets for training structures and candidate structures. Candidate features are compared with the model's **probabilities**. No predicted group or ring label is thresholded to discard candidates. PubChem supplies structure candidates only; its structure-only records are not treated as paired spectrum training examples.

## Model and training

The model is a four-layer, 256-wide Transformer spectrum encoder with the same continuous peak inputs and multiscale Fourier encoding of actual fragment m/z used by Class 3 mass-encoding V2. Its shared encoder was initialized from the internal V2 checkpoint; the SMILES decoder is not part of this Class 2 model. The fingerprint head is the primary output. Ring-count and chemical-group heads are auxiliary outputs.

- Morgan fingerprint: radius 2, 512 bits, no chirality.
- Identity preparation: remove stereochemistry, canonicalize with the official RDKit tautomer enumerator, then take the stereo-free InChIKey first 14 characters. This is the competition's scoring identity.
- Ring outputs: categorical distributions for total, aromatic, and aliphatic ring counts. Counts are capped at 15; the final category means 15 or more. Training structures contain raw maxima of 32, 32, and 22 for those counts.
- Group outputs: alcohol, aromatic ring, amine, and carboxylic acid/carboxylate, using the checked RDKit SMARTS logic in `spectrum_smiles_group_supervision_v3/group_labels.py`.
- Loss: mean fingerprint binary cross-entropy + 0.1 × mean ring-count cross-entropy + 0.1 × mean group binary cross-entropy.
- Checkpoint selection: lowest molecule-averaged fingerprint bit-MSE on the existing 200-identity Class 2 tune set.

The frozen structure split supplies **266,155 fitting identities and 2,337,266 spectrum rows**. All eligible spectrum rows were scheduled exactly once in each of three epochs. A 16-row overfit check reduced combined loss from 1.069 to 0.135. The selected epoch-3 fit took 20.0 minutes on an NVIDIA RTX 5090; measured peak PyTorch allocation was 1.28 GiB. `latest.pt` supports resume; `best.pt` is the selected checkpoint.

The 200 tune and 200 confirmation identities were excluded from fitting. The confirmation set was previously used for ridge fingerprint diagnostics, so the results below are **comparative development**, not an untouched estimate. The 350 fixed_v1 identities, the 7,440 prior-reserved identities in the frozen spectrum split, and the 300 final-holdout identities were excluded from this model's fitting. The final holdout was not scored. No visible `test.parquet`, external spectra, or external pretrained model was used.

## Feature-prediction results

Predictions from multiple confirmation spectra were averaged per official structure key. On the 200 confirmation structures, the new encoder improved fingerprint prediction over the earlier ridge predictor using the **same canonical-tautomer target labels**:

| Confirmation measure | Ridge | Multitask encoder |
|---|---:|---:|
| Morgan bit-MSE | 0.06031 | **0.05625** |
| Micro ROC-AUC | — | 0.8290 |
| Micro average precision | — | 0.5318 |
| Mean precision among 32 highest-probability bits | 0.536 | **0.591** |
| Mean recall among those 32 bits | 0.387 | **0.427** |

The bit-MSE reduction is 6.7%. This is evidence of better structure-feature prediction, not by itself a molecule-identification score.

Auxiliary head results on the same confirmation set:

| Target | Positives / 200 | Average precision | ROC-AUC |
|---|---:|---:|---:|
| Alcohol | 15 | 0.143 | 0.703 |
| Aromatic ring | 196 | 1.000 | 0.991 |
| Amine | 80 | 0.880 | 0.893 |
| Carboxylic acid | 9 | 0.855 | 0.987 |

The aromatic label is present in 98% of this cohort, so its near-perfect values are not evidence of strong separation. Alcohol performance is weak, and the acid estimate is based on only nine positives. Predicted ring-count mean absolute errors are 0.395 total, 0.268 aromatic, and 0.424 aliphatic rings.

## Candidate ranking diagnostic

The model was used to rank every official-key-deduplicated PubChem structure in each confirmation molecule's query-derived ±10 ppm mass window. Both scores used the same candidates and the same RDKit Morgan fingerprint preparation:

1. **Fingerprint-only:** soft Tanimoto between the 512 candidate bits and predicted fingerprint probabilities.
2. **Fingerprint + descriptors:** fingerprint score plus 0.1 times the within-window z-scored group log-likelihood and 0.1 times the ring-count log-likelihood.

Descriptor probabilities never filtered candidates. The score weights were fixed at 0.1 each; they were not tuned on the confirmation identities.

| Stage / result, 200 structures | Fingerprint-only | Fingerprint + groups/rings |
|---|---:|---:|
| Truth in attached PubChem ±10 ppm window | 197 | 197 |
| Truth in top 1,000 | 129 | 132 |
| Correct at rank 1 | 4 | 5 |
| Correct in top 5 | 11 | 11 |
| Correct in top 25 | 37 | 38 |
| MRR@25 | 0.04478 | 0.04715 |

The auxiliary score gained one net top-25 answer and increased MRR by 0.00237. That is a small development gain, not evidence that these auxiliary labels are a major ranking improvement. The primary fingerprint predictor is stronger than the ridge predictor on bit metrics, but the end-to-end Class 2 ranking remains difficult: 197 answers pass mass search and only 38 reach top 25 with the simple score.

This confirmation cohort is not the fixed_v1 300 and its score must not be combined with earlier Class 2 runs on other cohorts. The fixed_v1 identities remain unscored by this experiment. No Class 1 results changed.

## Reusable interface and artifacts

`inference.py` provides `load_model`, `prepare_spectrum_inputs`, `predict_features`, `standardize_candidate`, and candidate feature scoring helpers. Eight sampled structures were checked to produce exactly the same official key, fingerprint bits, ring counts, and group targets as the training label archive.

- `structure_labels.npz`, `row_structure_index.npy`, `label_manifest.json`: standardized training and reserved evaluation targets, row mapping, preparation settings, and source hashes.
- `model.py`, `train.py`, `tiny_check.py`, `prepare_labels.py`: architecture, full-data training, implementation check, and label construction.
- `best.pt`, `latest.pt`, `train_config.json`, `training_history.csv`, `training_results.json`: checkpoint, resume state, settings, training curve, and hardware summary.
- `evaluation_results.json`, `tune_structure_predictions.csv`, `confirm_structure_predictions.csv`, `model_predictions.npz`: feature diagnostics and probabilities.
- `candidate_rank.py`, `candidate_ranked_confirm_top1000.parquet`, `candidate_rank_metadata.csv`, `candidate_evaluation_results.json`, `candidate_ranking_results.csv`: full-window confirmation ranking and results. `candidate_rank_partials/` preserves per-molecule resumable results.
- `run_manifest.json`: SHA-256 hashes for source data, checkpoints, code, and scored outputs.

## Next step

Use this encoder's fingerprint probabilities as one candidate feature in a candidate-aware ranker developed on identity-disjoint structures. Descriptor heads should remain optional signals until a larger untouched set shows that they improve ranking. The current result does not justify changing the Class 1 system or opening the final holdout.
