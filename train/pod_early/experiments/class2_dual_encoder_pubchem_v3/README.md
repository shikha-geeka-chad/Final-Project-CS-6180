# Class 2 Dual Encoder V3: Same-Formula Hard Negatives

## Purpose

V3 tests whether explicitly training on difficult same-formula alternatives improves spectrum-to-structure ranking. It warm-starts both towers from the V2 dual encoder, keeps its spectrum and GINE structure architecture unchanged, and adds a mean-centered residual contrastive loss over the positive molecule and same-formula negatives.

This is a comparative development experiment. The 200-molecule confirmation cohort has been inspected in earlier Class 2 experiments and is not an untouched validation set.

## Training data and separation

- 266,155 fitting identities and 2,337,266 spectrum rows per epoch.
- Every spectrum row in `Corpus.train_indices` is shuffled once and used exactly once in each epoch. The training code asserts row-index uniqueness and equality with the eligible row set.
- The 8,040 reserved identity keys are excluded from fitting and from negative labels. Positive and negative identities use the competition's tautomer-normalized official key.
- Three epochs, batch size 192, AdamW, cosine learning-rate decay from `1.5e-4` to `1e-5`, seed `20261108`.
- Warm start: `experiments/class2_dual_encoder_pubchem_v2/selected.pt` (SHA-256 recorded in `train_config.json`).
- No visible `test.parquet`, final holdout, or confirmation identity was used in fitting or checkpoint selection.

## Negative mining: important coverage limitation

The local 105,875,489-row PubChem tier stores neutral mass and concatenated SMILES bytes/offsets, but not a precomputed formula, CID, or graph tensor. V3 therefore could not score every same-formula candidate in every full PubChem mass window as the proposed plan requested.

Instead, exact neutral formulas and masses were calculated with RDKit for the 2,086,341 structures in the existing V2 graph cache. The miner used 1,761,522 official-key structures that are both in V2's seeded sampled candidate universe and represented in that graph cache, excluding reserved keys. This is a cache-supported subset, not an exhaustive search of the 105.9M tier; the selected top-six same-formula impostors are top-ranked only within that subset. The support audit records these scope limits and coverage counts.

Across all fitting identities, the repaired negative table contains 2,071,572 valid distinct negative slots:

| Source | Slots |
|---|---:|
| Highest-scoring same-formula candidates (V2) | 1,474,204 |
| Different-formula mass-window backfill | 110,705 |
| Different-formula mass-window anchor | 245,016 |
| V2 replay or different-formula fallback | 241,647 |

There are 239,961 identities with all 8 slots, 24,217 with 1–7 slots, and 1,977 without a usable negative. Missing slots are masked in the loss. Independent verification found zero formula mismatches for same-formula slots, zero formula matches in the other source slots, zero truth/reserved collisions, zero duplicate negative keys, and zero selected negatives outside the neutral ±10 ppm window. See `negative_table_verification.json`.

The initial negative table needed two data repairs before training: 21 out-of-window replay anchors were replaced, and 16 duplicate anchor rows were replaced. Eight slots remained unfillable after these repairs. The repaired table was reverified before the full run; no partial checkpoint from the interrupted pre-repair attempt was resumed.

## Model objective

The V2 spectrum encoder and structure tower are unchanged. The fingerprint head remains as a weak auxiliary task, with weight `0.05`. The total loss is:

`margin InfoNCE (margin 0.02) + 0.5 × same-formula residual InfoNCE + 0.1 × in-batch InfoNCE + 0.05 × fingerprint BCE`.

For the residual term, the model centers the positive and available source-1 same-formula candidate embeddings for each training example, normalizes each centered vector, then applies InfoNCE at temperature `0.07`. The V2 formula head remains in the checkpoint but is not supervised by V3.

## Training outcome and cost

All three epochs completed on an NVIDIA GeForce RTX 5090. Epoch-level total loss decreased from 1.3161 to 1.0212 to 0.8525. At epoch 3, unweighted components were hard loss 0.5773, residual loss 0.4356, in-batch loss 0.4686, and fingerprint BCE 0.2106. These are optimization diagnostics, not structure-identification metrics.

Training runtime was 3,362.6 seconds (56.0 minutes); peak allocated GPU memory was 2.99 GB and peak reserved memory was 4.52 GB. `latest.pt` includes optimizer, scheduler, and RNG states for resuming. `selected.pt` is the completed epoch-3 model.

## Confirmation evaluation

The unchanged V2 confirmation mass-window candidate table was used for every method: 200 molecules, 258 query spectra, 2,329,539 candidate rows, and 197/200 truths in the mass window. Scores were averaged across each molecule's spectra and candidates were ordered by the official connectivity key. A missing truth contributes zero to MRR@25. This is comparative development on a previously inspected cohort, not a fresh validation result.

| Scorer | Rank 1 | Top 5 | Top 25 | Top 100 | Top 1,000 | MRR@25 |
|---|---:|---:|---:|---:|---:|---:|
| V2 raw dual cosine | 65 | 131 | 164 | 184 | 194 | 0.46479 |
| V3 raw dual cosine | 85 | 151 | 174 | 184 | 192 | 0.56051 |
| 0.3 × V2 + 0.7 × V3 raw cosine | 85 | 150 | 172 | — | — | 0.56220 |
| V3 top-10 centered, γ=0.1 | 82 | 150 | 174 | 184 | 192 | 0.55278 |

V3 raw versus V2 had 25 rank-1 gains and 5 losses; 22 top-5 gains and 2 losses; and 13 top-25 gains and 3 losses. The raw V3 MRR@25 gain is 0.09572 on this reused development cohort. The fixed centering variant did not improve on raw V3: it had three fewer rank-1 answers and lower MRR. Gamma was not tuned on this cohort.

The requested direct cosine blend (0.3 × V2 score + 0.7 × V3 score) gave MRR@25 0.56220, only +0.00169 over V3 raw and still below 0.58. Rank 1 stayed at 85; top 5 fell by one and top 25 fell by two versus V3 raw. This is a small development-cohort change, not evidence of a robust ensemble gain.

For the 62 previously identified cases where V2 ranked a same-formula truth from rank 2–5, V3 raw moved 19 to rank 1, put 60 in the top 5 and all 62 in the top 25. Truth rank improved for 31, worsened for 13, and was unchanged for 18. The centered variant put 18 at rank 1 and 59 in the top 5. This subset is also previously inspected development data, not an independent test.

Additional context on those 62 pairs is in `same_formula_v3_error_analysis.json`: Morgan-512 Tanimoto similarity between V2's rank-1 impostor and the truth had median 0.489 (28/62 below 0.40; 17/62 above 0.65). The earlier cleavage-mass diagnostic found that simple 1-bond exact fragment matching tied at zero for all 62 at the stated top-20/15-ppm test. These are clues about the errors, not proof that a particular next model will fix them.

## Database provenance diagnostic

Neither the truth nor the V2 rank-1 impostor was present in the attached COCONUT, PubChemLite, or combined ChEBI/LIPID MAPS indexes for any of the 62 pairs. CID comparison could not be performed: local PubChem arrays and ranked candidate files have no CID field. Catalog membership is not used as a CID proxy. Therefore, this local provenance check did not distinguish the close same-formula candidates.

## Reproduction and outputs

Run training with:

```bash
experiments/pretrained_diffms_v1/.venv/bin/python experiments/class2_dual_encoder_pubchem_v3/train.py
```

After training, reproduce the confirmation comparison with:

```bash
experiments/pretrained_diffms_v1/.venv/bin/python experiments/class2_dual_encoder_pubchem_v3/evaluate_confirmation_v3.py
```

Key artifacts include `train.py`, `model.py`, `train_config.json`, `training_history.json`, `training_runtime.json`, `selected.pt`, `latest.pt`, `negative_mining_manifest.json`, `negative_table_verification.json`, `confirm_candidate_scores_v3.parquet`, `confirm_ranked_predictions_top100_v3.parquet`, `confirm_per_molecule_ranks_v3.csv`, and the same-formula pair CSV/JSON. `experiment_manifest.json` records hashes for the key source, data, checkpoint, and result artifacts.
