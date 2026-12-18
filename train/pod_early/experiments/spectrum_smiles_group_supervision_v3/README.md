# Spectrum-to-SMILES generation with four chemical-group labels

> **Superseded exploratory run.** Its initialization audit compared against a raw V2 constructor, while the actual V2 training code replaced 65 shared initial state tensors with V1-initialized values. This run therefore has an initialization confound and cannot isolate the effect of group supervision. The corrected experiment is in [`../spectrum_smiles_group_supervision_v3_controlled/`](../spectrum_smiles_group_supervision_v3_controlled/). Results below are retained for provenance only.

This controlled v3 development experiment asks whether a small auxiliary prediction head helps V2's spectrum encoder generate **exact structures**. V2's multiscale fragment-mass encoder, SMILES decoder, frozen structure split, all eligible training rows, three-epoch budget, and 32-beam generation/ranking rule are retained. The head is trained jointly but **is not used to generate, filter, or rank candidates**. V2 remains the generation baseline while this comparison is developed; the 300-structure final holdout is reserved.

## Checked labels

[`group_labels.py`](group_labels.py) defines four RDKit labels from each known `normalized_smiles`; [`pattern_checks.json`](pattern_checks.json) records 20 passing examples. Definitions are fixed before training:

| Label | RDKit rule |
|---|---|
| Alcohol | An `OH` oxygen bonded to an aliphatic sp3 carbon; phenols alone do not count. |
| Aromatic ring | At least one RDKit aromatic ring atom, including heteroaromatics. |
| Amine | Aliphatic nitrogen bonded to carbon (including anilines), excluding amides/amidines, sulfonamides, nitro/N–O groups, non-single N bonds, and quaternary ammonium without N–H. |
| Carboxylic acid | `C(=O)OH` or its deprotonated carboxylate form. |

`materialize_groups.py` streams the frozen row assignments and computes labels for **2,337,266 training** and **1,937 development** spectra. It does not calculate labels for final-holdout rows. All training spectra remain in the schedule. [`group_label_manifest.json`](group_label_manifest.json) records pattern/data hashes and prevalence. Of 266,155 training official keys, **358** have source SMILES whose group labels disagree; labels are assigned from each row's own known SMILES and those rows are retained. No development official key has a label conflict. The development set is highly aromatic (1,875/1,937 spectrum rows), so accuracy alone can be misleading; group results will include prevalence, average precision, AUROC, and F1.

## Architecture and fitting

[`model.py`](model.py) keeps V2's encoder and decoder intact and adds `LayerNorm(256) → Linear(256,128) → GELU → Linear(128,4)` to the encoder's metadata token. The training objective is next-token SMILES cross-entropy (PAD ignored) plus **0.2 × unweighted four-label BCE**. The weight, threshold 0.5, and molecule group aggregation (mean of per-spectrum probabilities) are fixed before development evaluation. Validation inputs to both heads are peaks, precursor/adduct, polarity, collision energy, and instrument; the SMILES-derived group labels are used only as evaluation answers.

The first initialization audit matched all 140 tensors of a **raw V2 constructor**, but did not reproduce V2's actual training initialization, which copies 65 shared tensors from the V1 model. Its bitwise-logit check therefore also used the wrong reference initialization. The tiny-batch check reached 8/8 exact SMILES and 32/32 correct group bits in 100 updates, and verified the group-head gradient, causal mask, source padding mask, and full row schedule (`tiny_check_results.json`). The corrected experiment fixes the initial-state comparison.

The experiment links to the unchanged frozen data arrays rather than duplicating them. `train_config.json`, `group_label_manifest.json`, and the linked `array_hashes.json` record settings and hashes. [`data_audit.json`](data_audit.json) verifies that each of the three epoch schedules visits every training row exactly once, training/development group labels are present, and no final-holdout group labels were materialized. Training uses all 2,337,266 rows per epoch, fused AdamW, bf16 compute with fp32 parameters, and the same three-epoch cosine schedule as V2. `latest.pt` supports resuming; `best.pt` is selected only by lowest development next-token loss, so group-label quality does not choose the checkpoint.

## Development comparison

The V3 and frozen V2 checkpoints will each generate 32 beam candidates independently for the same 1,937 development spectra. Both use official-key pooling, the same length-normalized SMILES likelihood averaged over spectra, query-derived ±10 ppm mass filtering, and up to 25 distinct predictions per molecule. `development_freeze.json` will record the checkpoint and inference code hashes before decoding. `group_predict.py` will report group quality separately at spectrum and molecule level; `compare_development.py` will report paired exact-generation outcomes. The final holdout will not be evaluated in this development cycle.

Training completed all **three full epochs**, 41,706 optimizer updates, in **39.0 minutes** on an RTX 5090. Progress logs showed about 2.0 GiB peak PyTorch allocation; ten-second GPU samples reached 3,112 MiB total device use (`hardware_summary.json`, `gpu_usage.csv`). The epoch-3 checkpoint was selected by lowest development token loss:

| Epoch | Training token NLL | Training group BCE | Development token NLL |
|---:|---:|---:|---:|
| 1 | 0.6107 | 0.3370 | 0.4612 |
| 2 | 0.4054 | 0.2874 | 0.4063 |
| 3 | 0.3576 | 0.2659 | **0.3868** |

### Chemical-group prediction

[`development/group_metrics.json`](development/group_metrics.json) reports spectrum-level and molecule-level results. Molecule probabilities are means over that molecule's spectra; the 0.5 decision threshold was fixed before evaluation. On the 300 development molecules:

| Group | Positive molecules | Average precision | AUROC | F1 at 0.5 | Recall at 0.5 |
|---|---:|---:|---:|---:|---:|
| Alcohol | 24 (8.0%) | 0.397 | 0.830 | 0.080 | 0.042 |
| Aromatic ring | 292 (97.3%) | 0.999 | 0.961 | 0.988 | 1.000 |
| Amine | 92 (30.7%) | 0.833 | 0.879 | 0.671 | 0.522 |
| Carboxylic acid/carboxylate | 25 (8.3%) | 0.820 | 0.977 | 0.744 | 0.640 |

These labels are learned above prevalence-only average precision for alcohol, amine, and acid; aromatic-ring average precision needs caution because 97.3% of molecules are positive. Alcohol ranking is informative, but the fixed 0.5 threshold calls only 1 of 24 positive molecules. In an exploratory mass-matched check requiring a shared adduct and polarity plus neutral masses within 0.1 Da, the positive member received the higher group probability in 35/46 alcohol, 10/11 aromatic, 108/121 amine, and 32/33 acid opposite-label pairs (`mass_matched_group_pairs.json`). Pairs reuse molecules, so these are descriptive, not independent validation samples.

### Exact generated structures: V2 versus V3

[`comparison_results.json`](comparison_results.json) and [`paired_per_structure.csv`](paired_per_structure.csv) compare exactly the same 300 development identities and 1,937 query spectra. Each model generated **61,984** beam strings, with the same official-key pooling, ±10 ppm query-mass filter, likelihood aggregation, and 25-result limit.

| Measure | V2 baseline | V3 group head |
|---|---:|---:|
| Development token NLL | **0.3863** | 0.3868 |
| RDKit-parseable strings | 61,509 (99.23%) | 61,445 (99.13%) |
| Distinct generated keys per molecule, mean / median | 149.9 / 143.5 | 151.3 / 144 |
| Molecules with a mass-compatible candidate | **232/300** | 228/300 |
| Correct structure generated anywhere | **38/300** | 31/300 |
| Correct at rank 1 | **13/300** | 10/300 |
| Correct within rank 5 | **26/300** | 24/300 |
| Correct within rank 25 | **37/300** | 31/300 |
| MRR@25 | **0.05980** | 0.05202 |

V3 gained six correct generated pools but **lost thirteen** that V2 generated. It gained six top-25 hits and lost twelve. Per-molecule MRR improved for 14, worsened for 21, and stayed unchanged for 265. The group head therefore learns useful functional-group signals, including on some similarly massive structures, but **did not improve exact generation** under this fixed run. The token-loss difference is tiny and is not molecule-identification evidence.

The dominant V3 failure is still proposal coverage: **269/300** truths were absent from its generated pool. Seventy-two molecules had no mass-compatible candidate; 197 had mass-compatible candidates but none correct. Every one of V3's 31 generated truths passed the mass check and reached its top 25 (`failure_analysis.json`). The auxiliary head was never used to filter or rerank. Group-stratified top-25 gains/losses are in `group_stratified_generation.json`; no group shows a clear recovery improvement on this small development set.

**Decision from this run:** retain **V2** as the strongest generation baseline. Because of the initial-state confound, the difference cannot be assigned to auxiliary supervision. The corrected experiment is being run separately. This V3 result is a comparative development result on identities previously inspected through V2. It does not justify scoring the reserved final holdout or claiming novel structures absent from PubChem. The concise summary is in [`report.md`](report.md), and [`integrity_check.json`](integrity_check.json) confirms the frozen hashes, same candidate budget, paired keys, and untouched V3 final holdout.
