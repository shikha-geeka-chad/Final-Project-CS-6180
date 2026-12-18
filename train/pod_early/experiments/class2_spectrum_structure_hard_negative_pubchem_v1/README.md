# Class 2 PubChem hard-negative fine-tune, V1

## Question

Does fine-tuning the existing spectrum-to-fingerprint model against difficult wrong structures from the **actual PubChem mass windows** improve candidate ranking? This is a separate experiment; prior model experiments, fixed split files, and Class 1 results are preserved unchanged.

## Method

- Initialized from `experiments/class2_spectrum_structure_multitask_v1/best.pt`.
- Used all 266,155 fitting identities and all 2,337,266 fitting spectrum rows in each of three epochs. The existing identity split, encoder, fingerprint/group/ring heads, input representation, optimizer, and batch size were retained.
- For each fitting identity, estimated neutral mass from query-visible metadata, taking the median across its spectra. Searched the attached mass-sorted PubChem tier (105,875,489 structures) at ±10 ppm.
- Deterministically sampled 16 PubChem rows from each fitting identity's mass interval. RDKit removed stereochemistry, canonicalized tautomers, and generated the competition key (InChIKey first 14 characters). The true identity and every identity reserved for evaluation were removed before ranking negatives. The frozen starting model scored the remaining sampled structures using soft Tanimoto between its mean 512 fingerprint probabilities and each candidate's fixed Morgan fingerprint. Up to four highest-scoring wrong candidates were retained per identity.
- The 16-row sample is not exhaustive: the attached PubChem intervals have a median 11,292 rows. Evaluation ranks every official-key-distinct structure in the complete interval.
- The ranking objective was added to the existing fingerprint BCE, ring cross-entropy, and chemical-group BCE: weights 1.0, 0.1, 0.1, and 0.25, with pairwise softplus margin 0.05. Candidate fingerprints remained fixed.
- Trained with BF16 autocast on an NVIDIA RTX 5090. Each epoch visited all 2,337,266 rows once; training took 24.6 minutes and peak allocated GPU memory was 1.28 GiB. The corrected negative-mining pass took 30.5 minutes on CPU, reusing frozen V1 predictions already computed on GPU.

## Exclusion audit and mining coverage

The negative filter covers 8,040 reserved structure identities: the prior experiment-reservation list, the frozen generation development and final identities, fixed_v1, and the Class 2 tune/confirmation identities. Assertions confirm that no fitting identity overlaps this reserved set, no reserved key occurs in a negative slot, and no negative key equals its training truth under the official identity rule.

The cache provides up to four PubChem negatives for 264,178/266,155 fitting identities (99.26% coverage), 1,056,649 negative slots total. The frozen starting model scored the hardest retained sampled wrong candidate above the truth for 118,089 identities (44.70% of identities with negatives).

## Development results

Epoch selection used only the existing 200-identity tune cohort. The baseline had 2/200 truths in the full-window fingerprint top 25 (MRR@25 0.00117); selected epoch 2 also had 2/200, with MRR@25 0.00161. This tune cohort is difficult for both systems, so the selected epoch's confirmation comparison is the more informative development result.

On the existing confirmation cohort, the true structure survived mass search for 197/200 molecules in both systems. Both were ranked against the same complete PubChem windows, with RDKit official-key deduplication. These identities were inspected in prior Class 2 work, so the result is **comparative development evidence**, not a fresh untouched validation score.

| Scoring | Rank 1 | Top 5 | Top 25 | Top 1,000 | MRR@25 |
|---|---:|---:|---:|---:|---:|
| V1 fingerprint only | 4/200 | 11/200 | 37/200 | 129/200 | 0.04478 |
| PubChem hard-negative fingerprint only (epoch 2) | 8/200 | 13/200 | 43/200 | 138/200 | 0.05848 |
| V1 fingerprint + fixed group/ring rerank | 5/200 | 11/200 | 38/200 | 132/200 | 0.04715 |
| Hard-negative fingerprint + same group/ring rerank | 6/200 | 14/200 | 42/200 | 140/200 | 0.05330 |

Fingerprint-only gained six top-25 answers and lost none, with four rank-1 gains and no rank-1 losses. MRR@25 improved by 0.01371 (about 30.6% relative). The fixed group/ring rerank lowered the selected model's MRR and top-25 count, although it retained two more answers in the top 1,000. Fingerprint-only is therefore the selected scoring method.

## Caveats and next use

- The confirmation set has prior exposure and is not a fresh validation set.
- The model only gets a hard-negative sample of 16 rows per fitting identity; it does not train against every structure in each mass window or refresh negatives during training.
- Three confirmation structures are absent from their PubChem ±10 ppm windows, so no ranker can recover them from this retrieval pool.
- No COCONUT gate, candidate quota, external spectrum library, new training corpus, final holdout, or visible `test.parquet` data was used.
- The first attempt used 861 reserved structures in negative slots. It was excluded from the reported results and its checkpoints/results are preserved in `superseded_reserved_identity_negative_leakage/`. The final negative cache and clean retrain filter all 8,040 reserved keys.

## Files

- `mine_pubchem_hard_negatives.py`, `finalize_mining.py`: PubChem negative mining and exclusion validation.
- `reserved_identity_keys.npy`, `reserved_identity_sources.json`: complete reserved-key union and its sources.
- `pubchem_hard_negative_mining.json`, `pubchem_hard_negative_mining.csv.gz`: coverage, ranking diagnostics, mass-window counts, and hashes.
- `train.py`, `train_config.json`, `training_history.csv`, `training_results.json`: resumable full-data fine-tuning setup and logs.
- `epoch_1.pt`–`epoch_3.pt`, `selected.pt`, `latest.pt`: checkpoints; epoch 2 selected on tune.
- `rank_all_epochs.py`, `rankings/`: full-window tune selection and the baseline/selected confirmation rankings.
- `confirmation_comparison.json`, `confirmation_per_molecule.csv`, and the two selected top-25 CSVs: paired results and predictions.
- `run_manifest.json`: hashes for inputs and outputs.
