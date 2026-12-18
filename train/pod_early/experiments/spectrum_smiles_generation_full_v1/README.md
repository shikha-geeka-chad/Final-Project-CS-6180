# Full-data spectrum-to-SMILES generation baseline

This experiment asks whether a Transformer can **generate the correct molecule from measured spectra**, without choosing among PubChem candidates. A low next-token loss means it predicts pieces of a SMILES string; only the generated-structure metrics below measure molecule identification.

## Split frozen before fitting

`split_freeze.json` was written before data materialization or model fitting. The official identity is the RDKit 2026.03.3 stereo-free, tautomer-canonical InChIKey first 14 characters, matching the competition metric. Every spectrum with one key receives one partition. The development and final groups were chosen by a fixed SHA-256 ordering of previously unselected Enveda no-reference structures. They have 300 distinct keys each and were frozen separately before training. The final group is not used for checkpoint or decoding choices.

The following previously reserved or inspected identities were excluded from **all** fitting rows. These source groups are disjoint in this workspace; `prior_reserved_keys.csv` records the exact keys and reasons.

| Earlier set | Structures | Excluded spectra | Prior use |
|---|---:|---:|---|
| `fixed_v1` Class 1 and no-reference | 350 | 11,926 | Fixed validation and exploratory follow-up |
| Fingerprint tune and confirmation | 400 | 2,358 | Model selection and confirmation |
| Candidate-ranker development partitions | 500 | 3,010 | Ranker fitting, tuning, confirmation |
| Shortlist development and confirmation | 400 | 2,589 | Shortlist design and comparison |
| Peak-shortlist holdout | 300 | 1,902 | Complete Class 2 pipeline comparison |
| First Transformer development | 100 | 650 | Checkpoint and generation exploration |
| Transformer-fusion fresh confirmation | 200 | 1,200 | Frozen Class 2 comparison |
| Class 1 pairwise tuning | 2,604 | 85,859 | Model/blend selection |
| Class 1 pairwise confirmation | 2,586 | 89,042 | Independent matcher check |
| **Total unique prior keys** | **7,440** | **198,536** | Excluded here |

| Partition | Structures | Spectrum rows |
|---|---:|---:|
| Training | **266,155** | **2,337,266** |
| Development | 300 | 1,937 |
| Final holdout | 300 | 1,869 |
| Earlier reserved identities | 7,440 | 198,536 |

All **2,539,608** input spectrum rows are assigned. No row was excluded for an invalid SMILES or official key. Training uses all 2,337,266 rows of its 266,155 keys, including repeated measured spectra of one structure. No 80,000-key cap, one-spectrum-per-key sampling, or arbitrary target-length filter remains. The local `train.parquet` SHA-256 is `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`; `test.parquet` is not used. `split_manifest.json` gives the spectrum-row count for every exclusion reason and source library.

`array_hashes.json` records SHA-256 hashes of all 13 materialized NumPy arrays; `split_manifest.json` and `train_config.json` hash the source Parquet, row assignments, split, tokenizer, feature settings, and model source. The peak and target arrays are memory mapped, so training never loads the full source Parquet into RAM.

The development group has median query-derived neutral mass 334.6 Da and median six spectra per molecule; the final group has 327.2 Da and median five. Both contain positive and negative spectra. `holdout_distributions.json` records their mass, spectrum-count, and polarity distributions. These metadata summaries were made without evaluating generated structures.

## Model and data audit

The architecture imports the earlier `spectrum_smiles_transformer_v1/model.py`: four encoder layers and four decoder layers, width 256, eight heads, feed-forward width 1,024. Encoder self-attention reads up to 128 strongest cleaned peaks sorted by m/z; each has continuous m/z and intensity-derived values. A metadata token contains only query-visible precursor/adduct-derived neutral mass, precursor m/z, polarity, collision energy, adduct, and instrument type. The decoder has causal self-attention and cross-attention to the encoder. Neither the hidden true molecular formula nor any structure-derived descriptor enters the input.

One spectrum is one training input. Its `normalized_smiles` is the target. The fixed printable-ASCII tokenizer supports every observed target character; no token is mapped to `<unk>`. Targets are dynamically padded within length buckets, shifted as decoder input `[BOS, ...]` and next-token labels `[..., EOS]`, and padding is ignored in cross-entropy. The longest target is **444 tokens** including BOS/EOS; the model position capacity is 1,024. **No SMILES target is truncated.** The input peak representation caps peaks at 128 by intensity in 83,381 rows, and 11,092 rows are empty after the documented noise filter; both kinds of spectrum remain in their partitions.

`tiny_check_results.json` verifies the causal mask, source padding mask, cross-attention response, target shift and EOS, padding-free loss, longest-target handling, and exactly-once coverage of all training rows in an epoch. On eight fitting pairs, greedy decoding reached **8/8 exact training SMILES after 100 updates**, with token loss falling from 5.038 to 0.0089. This is an implementation check, not validation accuracy.

Full training uses bf16 CUDA with fp32 parameters, length-bucketed batches, fused AdamW, cosine learning-rate decay, and resumable checkpoints that save optimizer, scheduler, batch position, and random states. `train_config.json` fixes three complete epochs and selects `best.pt` by development next-token loss. `latest.pt` supports resuming an interrupted epoch. Every complete epoch schedules each of the 2,337,266 eligible training rows exactly once.

| Complete epoch | Training token NLL | Development token NLL |
|---:|---:|---:|
| 1 | 0.6407 | 0.5268 |
| 2 | 0.4563 | 0.4915 |
| 3 | 0.4159 | **0.4793** |

Epoch 3 is selected by the predefined development-loss rule. Training made 41,706 GPU updates in 36.7 minutes; peak allocated GPU memory was 1.9 GiB. These token losses are **not** molecule-identification accuracy.

## Generation and scoring rule

For each validation spectrum, the selected checkpoint independently generates beam SMILES without a candidate database. RDKit checks syntax, computes candidate neutral exact mass, and supplies the official tautomer-normalized connectivity key. Candidates from all spectra of one molecule are pooled and deduplicated by that key. Before filtering, every distinct valid generated candidate receives a score against **every** spectrum of its molecule: mean log probability per nonpadding SMILES character and EOS, then arithmetic mean over spectra. For output, candidates must be within ±10 ppm of median neutral mass inferred from the query precursors and adducts. The highest-scoring 25 distinct structures are returned; a molecule may receive fewer if generation supplies fewer mass-compatible candidates. No hidden formula is used for the mass check.

Development compared only two beam widths using the same checkpoint, mass tolerance, and aggregation rule. Ten beams generated a mass-compatible candidate for **49/300** molecules and no exact answer. Thirty-two beams reached **83/300** and generated **one** exact answer, ranked first. `decoding_selection.json` records the choice of **32 beams** before final inference. `generation_freeze.json` hashes the selected checkpoint, generation code, ranking code, and settings before final holdout inference. `final_holdout` predictions and labels are scored once after that freeze.

## Results

The final holdout was decoded, ranked, and evaluated **once**, after `generation_freeze.json` was written. The selected 32-beam rule gives:

| Measure | Development (300 structures) | Final holdout (300 structures) |
|---|---:|---:|
| Next-token NLL | 0.4793 | 0.4714 |
| Generated strings RDKit can parse | 61,948/61,984 (99.94%) | 59,771/59,808 (99.94%) |
| Molecules with ≥1 mass-compatible candidate | 83 (27.7%) | 76 (25.3%) |
| Correct structure generated anywhere | 1 | **0** |
| Exact structure at rank 1 / 5 / 25 | 1 / 1 / 1 | **0 / 0 / 0** |
| Molecule-level MRR@25 | 0.00333 | **0** |

| Candidate accounting | Development | Final holdout |
|---|---:|---:|
| Raw beam strings, before parsing/deduplication | 61,984 | 59,808 |
| Complete, RDKit-valid strings before deduplication | 61,948 | 59,771 |
| Distinct official structure keys after pooling/deduplication | 38,125 | 36,400 |
| Distinct candidates within query-derived ±10 ppm mass | 237 | 193 |
| Ranked candidates returned across all 300 molecules | 237 | 193 |
| Molecules returning zero candidates | 217 | 224 |

Most outputs are syntactically valid, but that does not identify the molecule. The median absolute difference between a pooled generated candidate's mass and its molecule's query-derived mass is about **4.0 Da** in both groups (`posthoc_mass_diagnostics.json`). At roughly 330 Da, a ±10 ppm window is only about ±0.0033 Da. This post hoc description explains why few candidates pass the mass filter; it was not used to retune the final method. The sole development exact hit came from the wider beam and ranked first. The final group had no exact hit even **before** mass filtering, so a different ranking of this generated pool could not fix its zero score.

Each decoding run has its own named directory: `runs/beam10_development/`, `runs/beam32_development/`, and `runs/beam32_final_holdout/`. Each contains its query spectra, per-spectrum beams, pooled candidates, counts, ranked predictions, and evaluation. The original `development_beam10/`, `development/`, and `final_holdout/` paths are compatibility links so the frozen scripts and hashes remain valid. `training_history.csv`, `train_config.json`, `latest.pt`, and `best.pt` preserve the training trajectory and checkpoints. The final evaluation guard prevents scoring the same holdout twice through the provided script.

## Reproducibility files

`split.py` and `split_freeze.json` define the partitions; `row_assignments.parquet` records every source row's partition. `materialize.py`, `data.py`, `dataset_settings.json`, `vocab.json`, and `array_hashes.json` define the memory-mapped inputs and tokenizer. `tiny_check.py` records the implementation checks. `model_snapshot.py` is a byte-for-byte local copy of the audited architecture imported from the earlier Transformer prototype; `train_config.json` records the original source and hash used at fitting time. `train.py` automatically resumes from `latest.pt` if interrupted; a completed run is recorded in `training_results.json`. `generate.py`, `rank_generated.py`, and `evaluate.py` produce the saved validation outputs, while `generation_freeze.json` records the exact final inference settings and hashes. The split, generation freeze, and final evaluation scripts guard against accidental replacement or a second final score. A new experiment should use a new directory rather than rerun these frozen steps in place.

This is generation on **unseen training identities**. Holding out exact identities does not prove that a structure is absent from PubChem, and no Class 3 novelty claim will be made from this split alone.

**Decision:** this Transformer baseline learns SMILES syntax and some spectral signal, but its unconstrained beam decoder rarely produces an exact-mass candidate and did not recover a new structure on the untouched holdout. A later, separate generation experiment would need mass-aware candidate construction or decoding based only on precursor/adduct information, followed by another new holdout. PubChem retrieval and Transformer-assisted Class 2 ranking are not part of the metrics above.
