# Class 2 PubChem dual encoder (V1)

This experiment tests whether a spectrum encoder can rank mass-compatible PubChem structures better when it learns a shared spectrum/structure space, with a molecular graph encoder on the structure side. It preserves the clean hard-negative fingerprint experiment and its candidate windows.

## Data and exclusions

- Training used all **266,155 fitting structures** and **2,337,266 spectrum rows per epoch** from the frozen structure-level split. The row schedule is shuffled and asserted to contain every eligible row exactly once per epoch.
- The four-slot clean PubChem hard-negative table supplied **1,056,649 valid negative slots** across fitting structures (**1,003,764 unique wrong structures**). Negative candidates with the same official identity as the positive, and all **8,040 reserved evaluation keys**, were excluded.
- The source checkpoint and spectrum encoder were initialized from `experiments/class2_spectrum_structure_hard_negative_pubchem_v1/selected.pt`, the clean checkpoint whose standalone fingerprint result is **MRR@25 0.0584844**.
- The confirmation evaluation is the existing, previously inspected 200-molecule cohort. It is a comparative development result, not a fresh untouched validation score. No visible `test.parquet` rows or final holdout rows were used for training or evaluation.
- The 200 confirmation molecules have 258 query spectra (one or two spectra per molecule); query-to-candidate scores are averaged across all spectra for that molecule.
- The catalog is the attached 105.9M-row PubChem tier. Each molecule uses the same frozen neutral-mass ±10 ppm window as the fingerprint baseline. The 200 windows contain **2,795,698 PubChem rows** and **2,329,539 distinct official-key candidates**; **197/200** truths are in those windows.

## Structure cache

`build_cache.py` creates a one-time cache over the union of fitting positives, clean hard negatives, and every distinct confirmation-window candidate. It contains **3,425,756 structures**, **80,126,925 atom nodes**, and **171,327,998 directed bond edges**. The cache builder confirmed that the reconstructed candidate counts match the frozen V1 windows. Sampled cached Morgan fingerprints exactly match the frozen training label archive.

The cache uses memory-mapped arrays for training and batched inference, plus `unique_mol_graphs.pt` as a portable tensor archive. Temporary graph shards and the SQLite staging database were removed after the cache was finalized. Node features encode atom type, degree, formal charge, hybridization, aromaticity, attached hydrogen count, ring-size membership, and atom-plus-attached-hydrogen exact mass. The atom vocabulary also reserves an explicit-hydrogen category. Edge features encode bond type, conjugation, ring membership, and the smaller/larger component exact masses for bridge bonds.

## Model and training

- **Spectrum tower:** the clean V1 mass-aware Transformer encoder and 512-bit fingerprint head, warm-started from the selected checkpoint. A two-layer 256-dimensional projection produces normalized spectrum embeddings.
- **Structure tower:** a two-layer Morgan-fingerprint MLP plus four residual GINE-style message-passing layers (width 256), mean/max graph pooling, and a vector gate initialized to 0.1. The fused structure representation is normalized to 256 dimensions.
- **Temperature:** learned from 0.07 and clamped to [0.02, 0.20].
- **Loss:** local InfoNCE against up to four mined mass-window negatives, plus 0.2-weighted in-batch InfoNCE (same-key positives masked as negatives), plus 0.5-weighted 512-bit fingerprint BCE.
- **Schedule:** three full epochs, batch size 192. Epoch 1 freezes the spectrum backbone and trains the heads at 1e-3. Epochs 2–3 unfreeze the backbone (1e-4) and train heads/structure tower at 5e-4. Cosine decay is applied within each epoch, down to 10% of that phase's starting rate.
- **Runtime:** 1,936 seconds on an NVIDIA RTX 5090; this process peaked at 2.25 GB allocated GPU memory. Per-epoch losses and resumable checkpoints are saved alongside the selected epoch-3 checkpoint.

## Confirmation results

Every scorer ranked the same complete mass-window candidates. For dual matching, each validation spectrum was scored independently against cached candidate embeddings and query scores were averaged per molecule. Fingerprint predictions were averaged across a molecule's spectra. Fusion standardizes each score within the query's mass window and combines the trained auxiliary-fingerprint score with the dual score.

| Scorer | Rank 1 | Top 5 | Top 25 | Top 100 | Top 1,000 | MRR@25 |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged clean V1 fingerprint checkpoint | 8/200 | 13/200 | 43/200 | 71/200 | 138/200 | **0.05848** |
| Dual encoder only | **58/200** | **101/200** | **145/200** | **176/200** | 193/200 | **0.38856** |
| Trained auxiliary fingerprint head only | 5/200 | 14/200 | 36/200 | 71/200 | 129/200 | 0.04647 |
| Trained auxiliary fingerprint + dual, β=0.25 | 17/200 | 35/200 | 75/200 | 105/200 | 171/200 | 0.13312 |
| Trained auxiliary fingerprint + dual, β=0.50 | 27/200 | 72/200 | 115/200 | 147/200 | 188/200 | 0.23654 |
| Trained auxiliary fingerprint + dual, β=0.75 | 50/200 | 102/200 | 145/200 | 171/200 | 194/200 | 0.36757 |

Candidate embedding and scoring took **85.3 seconds** on the RTX 5090, with 0.21 GB peak PyTorch allocation in that inference process. The candidate embedding file is about 1.1 GB in fp16.

For dual-only, Top-100 recall is **176/200 overall** (**176/197** of mass-covered truths, 89.3%); Top-1,000 recall is **193/200 overall** (**193/197** covered, 98.0%).

All MRR values average over 200 molecules; a truth outside the mass window contributes zero. The unchanged checkpoint reproduces the reported 0.0584844 score exactly on these candidates. In this comparison, dual-only is the strongest method; the updated auxiliary fingerprint head alone is below the preserved baseline, and adding it to the dual score does not improve MRR. These results are promising but exploratory because this confirmation cohort has already been inspected during prior Class 2 work.

Against the unchanged fingerprint baseline, dual-only gained **54** rank-1 answers and lost **4**, gained **92** top-5 answers and lost **4**, and gained **105** top-25 answers and lost **3**. The dual model still has the same 197/200 mass-window coverage; the three missing truths remain unrecoverable from these candidate lists.

Of the **43 molecules ranked 2–5**, rank 1 beat the true candidate by a mean cosine gap of **0.01571** (median 0.01191; SD 0.01257). The rank-1 structure's Morgan radius-2, 512-bit Tanimoto similarity to the truth averaged **0.3806** (median 0.3333; SD 0.2019). The rank distribution was 17 at rank 2, 11 at rank 3, 8 at rank 4, and 7 at rank 5. Per-molecule values are in [`dual_rank2_5_diagnostics.csv`](dual_rank2_5_diagnostics.csv).

The three truths outside the mass windows cannot be ranked by any of these scorers. Among covered answers, the dual encoder places 145 in its top 25 and 58 at rank 1. This is retrieval/ranking of catalog structures; it does not test de novo Class 3 generation.

## Reproduction and outputs

1. Run `build_cache.py` to reconstruct the frozen graph/candidate cache (requires the attached PubChem tier and current frozen experiments).
2. Run `train.py`; it resumes from `latest.pt` and writes `epoch_1.pt` through `epoch_3.pt`, `selected.pt`, and training history.
3. Run `evaluate_confirmation.py`; it writes the fp16 candidate embedding cache, complete candidate scores, molecule-level ranks, and ranked top-25 SMILES.

Key files:

- `train_config.json`, `training_history.json`, `training_runtime.json`: settings and training evidence.
- `graph_cache_manifest.json`, `cache_validation.json`: cache dimensions, source hashes, and consistency checks.
- `confirm_candidate_embeddings.fp16.npy`: one cached embedding per unique candidate in the confirmation windows.
- `confirmation_results.json`: machine-readable metrics.
- `confirm_per_molecule_ranks.csv`: paired ranks by method for each identity.
- `confirm_ranked_predictions_top25.parquet`: up to 25 SMILES per query and method.
- `confirm_candidate_scores.parquet`: scores for every candidate in every confirmation window.

The confirmation cohort is not a proper untouched estimate of generalization. Select and confirm the dual-encoder design on new identity-disjoint structures before treating this gain as an expected competition score.
