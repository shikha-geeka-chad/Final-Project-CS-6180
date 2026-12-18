# Class 3 Analog Enumeration V1

## Status

The inference-only, four-row comparative benchmark is complete. It used the frozen Dual Encoder V3 checkpoint; no training or fine-tuning was performed. The original requirement for a 100–200-identity untouched, verified natural-product holdout could not be met from the available reserved data. The subsequently authorized comparison therefore reports the small conservative-NP group and the source-defined Spectraverse group separately, alongside two retrospective Class 2 development cohorts. The latter cohorts are useful comparisons but are not fresh validation.

The split feasibility audit found:

| Audit item | Count |
|---|---:|
| Reserved identities in the frozen pool | 8,040 |
| Identities already used by documented Class 2 evaluation/development cohorts | 7,053 |
| Remaining reserved identities | 987 |
| Remaining identities in COCONUT | 1 |
| Remaining identities in LOTUS | 13 |
| Remaining identities in PubChemLite | 28 |
| Remaining identities in ChEBI/LIPID MAPS | 0 |
| Remaining identities in any of those catalogs | 36 |
| Remaining COCONUT-or-LOTUS identities (conservative NP evidence) | 13 |

The other comparatively large source among the remaining identities is Spectraverse (295 identities). The attached source does not provide an NP-specific label, so these cannot be described as verified natural products. Selecting 100–200 of them would change the requested cohort definition. The recent Class 2 NP audit accounts for 4,853 reserved identities and is excluded from this new evaluation rather than reused.

The initial feasibility audit streamed only `inchikey14` and `ingest_lib` from `train.parquet`; the completed benchmark loaded the local fitting corpus through the existing V3 data loader. It did not read `test.parquet`, create folds, fit a model, or fine-tune a model.

## Experiment pipeline

Once an eligible cohort is established, the frozen V3 model will be used for all four stages:

1. **Truth-deleted evaluation:** all 8,040 reserved keys are forbidden as seeds. For each query, its truth key is also excluded even if it is outside that reserved set. This creates a retrieval-excluded analog-generation test. “Absent from these banks” is the claim this setup supports; it does not establish absence from all public chemical databases.
2. **Cross-mass seed search:** search only fitting-set training structures and the allowed COCONUT bank around the 24 implemented biochemical mass shifts. Use ±15 ppm around each shifted seed mass and retain at most 30 distinct seed identities per spectrum, ranked by frozen V3 spectrum-to-structure cosine.
3. **Graph mutation and filtering:** enumerate the selected seeds' corresponding RDKit edits, sanitize, canonicalize with the competition scoring key, deduplicate, and retain structures within ±10 ppm of the query's neutral monoisotopic mass.
4. **Frozen V3 ranking:** pool generated candidates across a molecule's query spectra, encode each unique generated structure once with the V3 structure tower, score against each query embedding, and average a candidate's cosine score across that molecule's query spectra. Return up to 25 distinct structures. No retrieval-only candidates enter the scored list.

The frozen checkpoint is `experiments/class2_dual_encoder_pubchem_v3/selected.pt` (SHA-256 `e0bfa59d0b8b8261a568ec86d750f6905aa9b3360390a5b620e1eff62dd4987a`). No model files have been modified.

## Mutator audit and corrections

The source file `class_3_analog_graph.py` was copied into this experiment as `analog_mutator.py`; the original remains unchanged. Before use, the experiment copy was corrected in three ways:

- Structure identity now follows the official scoring convention used by the V3 graph code: parse SMILES, remove stereochemistry, canonicalize tautomers, then use the first 14 characters of the InChIKey. It does not apply fragment-parent cleanup or uncharging.
- Mass search uses a strict ppm window. A former 0.005 Da minimum tolerance would have widened the requested 15 ppm seed window for low-mass molecules.
- The seed cap is applied to distinct official structure keys, rather than `(seed, shift)` pairs, so one seed cannot occupy multiple slots through different transformations.
- Hexose, deoxyhexose, and pentose edits now attach the glycosyl residue with the anomeric hydroxyl removed. The previous whole-sugar attachment was 15.9949 Da too heavy.

The audit in `mutator_audit.json` passed on RDKit 2026.03.3: tautomer/stereochemistry key checks matched the V3 implementation, and all 24 signed edit types produced valid examples at their expected exact mass deltas. This is a unit-level chemistry/mass check, not evidence that enumeration recovers evaluation truths.

## Files

- `analog_mutator.py` — experiment-local corrected copy of the provided `class_3_analog_graph.py`.
- `audit_mutator.py`, `mutator_audit.json` — official-key and exact-mass checks for each edit type.
- `audit_split_feasibility.py` — read-only split audit, including the explicit Class 2 cohort exclusions.
- `reserved_candidates_audit.csv` — one row per remaining reserved identity with source and attached-catalog membership.
- `split_feasibility.json` — machine-readable counts, hashes, exclusions, and the decision not to create an undersized split.

## Data and identity provenance

The audit used `data/train.parquet` with SHA-256 `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98` and the reserved-key file `experiments/class2_spectrum_structure_hard_negative_pubchem_v1/reserved_identity_keys.npy` with SHA-256 `4dbcd2e14e1cef9cc027f3642e6a5bd66e39962d4f3852c56b7be9db14822087`. Split decisions are based on the official 14-character connectivity key. `test.parquet` was not consulted.

## Original holdout-size constraint

The original 100–200 identity *untouched, verified NP* requirement could not be met from the attached reserved data. The later comparative plan adds the source-defined Spectraverse set and two explicitly retrospective Class 2 cohorts; it does not make the latter untouched or independently held out.

## Requested stratified benchmark run

The user subsequently authorized a stratified comparative run on all available sets. `run_class3_benchmark.py` implements inference-only evaluation with the frozen V3 checkpoint and the following separately reported cohorts:

| Cohort | Requested identities | Provenance |
|---|---:|---|
| Untouched Reserved — Conservative NP | 13 | Remaining reserved identities with COCONUT or LOTUS membership; one has no local query spectrum |
| Untouched Reserved — Spectraverse | 295 | Remaining reserved identities with Spectraverse query rows |
| Slice A — Enveda Bruker timsTOF NP | 93 | Previously inspected in the Class 2 read-only audit |
| Confirmation 200 — Synthetic | 200 | Previously used as Class 2 development data |

Nine identities overlap between the first two cohorts, so their deduplicated union is **299**, not 308. They remain separate rows for source-stratified reporting. The Class 2 cohorts are retrospective comparisons, not untouched validation.

All 8,040 reserved identity keys are excluded from seed structures, including COCONUT; the fitting-train seed pool itself contains 266,155 identities and the local COCONUT asset contains 436,389 rows. The structural oracle uses the exact truth neutral mass and exact formula only to decide whether any allowed seed/edit can reconstruct the target. V3 seed retrieval and candidate ranking use query-spectrum embeddings and query-visible neutral masses. The final candidate score averages V3 cosine across that molecule's query spectra.

The exact oracle audit was substantially slower than the proposed millisecond estimate. The complete run took 15,806.5 seconds (4 h 23 m 27 s), with peak allocated GPU memory of about 103 MiB on an NVIDIA GeForce RTX 5090. During execution, more than four hours elapsed in per-identity oracle/candidate generation; encoding 152,706 generated graphs and final scoring took only the last few minutes. The run did not record per-function timings, so it cannot attribute the generation time precisely among formula filtering, graph mutation, SMILES parsing, and tautomer canonicalization. The run log is `run.log`.

The `+C2H4` mutation is defined as one ethylation edit. Two separate methyl additions were removed from V1 because they formed an unbounded two-edit combinatorial branch; this scope is recorded in `analog_mutator.py`.

## Results

| Cohort | N | Oracle ceiling: seed/edit reconstructs truth | Truth recovered from V3 top-30 seeds | Rank 1 | Top 5 | Top 25 | MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Untouched Reserved — Conservative NP | 13 | 10 | 5 | 0 | 2 | 4 | 0.08814 |
| Untouched Reserved — Spectraverse | 295 | 129 | 85 | 12 | 29 | 56 | 0.06867 |
| Slice A — Enveda Bruker timsTOF NP | 93 | 76 | 59 | 6 | 17 | 40 | 0.12394 |
| Confirmation 200 — Synthetic | 200 | 0 | 0 | 0 | 0 | 0 | 0.00000 |

The oracle column asks whether at least one permitted fitting-train/COCONUT seed, after one of the 24 implemented edits, produces the truth key within the exact-mass check. It uses the truth's formula and exact neutral mass only for this diagnostic. V3 seed retrieval uses query spectra and query-visible metadata; it does not receive the hidden formula. The “Truth recovered” column is the truth reconstructed from a selected top-30 seed. Because candidates are generated only from those selected seeds, it equals “truth generated anywhere” in this implementation.

The conservative-NP row has 13 identities but only 12 queryable structures; the remaining identity has no local query spectrum and contributes zero to molecule-level metrics. The first two rows overlap in 9 identities, so their deduplicated union is 299 rather than 308. Keep both rows separate as requested. Slice A and Confirmation are retrospective development results. These are simulated truth-deletion results: they test this seed bank and edit set, not verified absence from all public chemical databases and not official hidden Class 3 performance.

The synthetic cohort's zero is explained upstream: none of its 200 truths had an allowed one-step seed/edit reconstruction under the tested mass/formula rules, so all later retrieval and ranking stages had no way to emit the answer. This does not establish that the structures have no chemical analogs; it establishes a zero oracle ceiling for this particular seed pool and mutation vocabulary.

The run guarantees retrieval-only MRR@25 = 0 by construction because all reserved keys are forbidden as seeds. The correct structure can enter output only as a newly edited graph. All final ranking uses the competition's official identity: stereochemistry removed, tautomers canonicalized, and InChIKey14 compared.

## Output artifacts

- `cohort_metrics.csv` and `benchmark_results.json` — cohort-level funnel and settings.
- `per_molecule_results.parquet` — per-identity oracle, top-30, generated-candidate, and rank fields.
- `ranked_generated_predictions_top25.parquet` — up to 25 ranked generated structures per queryable molecule.
- `molecule_checkpoints/` — durable per-identity candidate-generation checkpoints.
- `run.log` — progress, output metrics, runtime, and GPU-memory summary.

## Saved-candidate rerank diagnostic

A read-only re-score was run on all saved generated candidates using the proxy score `mean V3 target cosine + 0.3 × best stored seed cosine`. The checkpoints retain only one best seed and one rule per generated candidate, so they do **not** retain all seed-to-product paths. The requested `0.05 × log(1 + number of converging seeds)` term cannot be reconstructed from these files. Setting the missing count to 1 would add the same constant to every candidate and would not change ranks.

| Cohort | Scorer | Rank 1 | Top 5 | Top 25 | MRR@25 |
|---|---|---:|---:|---:|---:|
| Slice A — Enveda Bruker timsTOF NP | Target cosine | 6 | 17 | 40 | 0.12394 |
| Slice A — Enveda Bruker timsTOF NP | Target + 0.3 × best seed cosine | 8 | 22 | 38 | 0.15222 |
| Untouched Reserved — Spectraverse | Target cosine | 12 | 29 | 56 | 0.06867 |
| Untouched Reserved — Spectraverse | Target + 0.3 × best seed cosine | 12 | 33 | 60 | 0.07264 |

On Slice A the proxy gained 2 rank-1 and 5 top-5 answers, with no rank-1/top-5 losses, but lost 2 answers from top 25. On Spectraverse it gained 6 top-5 answers while losing 2, and gained 4 top-25 answers; rank 1 was unchanged. MRR improved in both rows. These are exploratory re-scores on previously evaluated cohorts, not independent validation.

Among the 59 Slice A and 85 Spectraverse truths generated in the saved candidate pools, the most frequent **single best stored provenance** rules were: `+O` 24, `+CH2` 22, `-O` 21, `-CH2` 18, and `+H2` 10. These counts do not enumerate all successful seed/edit paths for each truth.

### Runtime diagnosis

The suggestion that the completed benchmark tautomer-canonicalized every mutated product before checking its mass does not match the executed benchmark code. In `run_class3_benchmark.py`, the oracle worker checks exact mass before calling `canonicalize_to_ik14`; the retrieved-seed mutation path likewise checks product mass before tautomer canonicalization. The separate convenience function in `analog_mutator.py` does canonicalize before its final mass check, but the benchmark did not call that function. The benchmark also cached each `(seed, rule)` mutation list and each `(seed, rule, query mass)` canonicalized product list, so it did not repeatedly parse those seeds for every spectrum.

There is still avoidable work: the exhaustive oracle reparses seed SMILES for formula filtering and again in worker tasks, and raw-product duplicates are not globally deduplicated before official tautomer canonicalization. The saved-candidate audit re-encoded the 152,706 unique candidates but did not rerun mutation or oracle enumeration. Any optimized V2 should profile these stages separately and preserve a result-equivalent oracle before comparing speed or recall.

The re-score script and outputs are `audit_saved_rerank.py`, `saved_candidate_rerank_summary.csv`, `saved_candidate_rerank_per_molecule.csv`, `reconstructed_truth_rule_counts.csv`, and `saved_candidate_rerank_report.json`.
