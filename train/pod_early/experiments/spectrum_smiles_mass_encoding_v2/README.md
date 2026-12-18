# Class 3 generation experiment: multiscale fragment-mass encoding

This experiment tests one architectural change to the full-data spectrum-to-SMILES Transformer: richer encoding of measured fragment m/z. Success means **the exact connectivity key is generated and ranked highly**, not merely that SMILES strings parse or token loss decreases. It uses generated candidates only; no PubChem retrieval, hidden formula, extra supervision, or new decoding constraint enters the evaluation. The 300-structure final holdout from v1 remains untouched in this development cycle.

## Frozen v1 audit

[`audit_v1.json`](audit_v1.json) records paths and SHA-256 hashes of the actual model, loader, preprocessing, training, generation, ranking, split, checkpoint, and data settings. V1's `sys.path` insertion resolves `model` to `experiments/spectrum_smiles_transformer_v1/model.py` and `data.Corpus` to `experiments/spectrum_smiles_generation_full_v1/data.py`; the older prototype has no competing `data.py`. Corpus memory maps the 13 arrays named in the audit. The source Parquet hash is `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`.

The official key is the stereo-free, tautomer-canonical InChIKey first 14 characters. The frozen split has 266,155 fitting structures / 2,337,266 spectra, 300 development structures / 1,937 spectra, and 300 final structures / 1,869 spectra; 7,440 previously inspected keys are excluded. No official key occupies two partitions. Sorting the schedule indices for **each** of the three epochs exactly matches the full training-index array: no duplicates or missing rows.

Peak cleaning keeps finite positive m/z and finite intensity at least 0.005, drops m/z above precursor +2 Da, takes the 128 strongest intensities, then sorts retained peaks by m/z and renormalizes their intensities. Stored peak m/z and intensity, precursor m/z, and metadata are float32; counts are uint8. Float32 spacing is about 0.0000305 Da at 500 Da and 1.19e-7 for intensity 1.0, so the new sub-0.1-Da Fourier scales are computed from the stored mass precision. The five metadata numbers are query-derived neutral mass/500, precursor m/z/500, mean collision energy in eV/50, a known-energy flag, and polarity sign. Adduct and instrument are separate category embeddings.

The tokenizer is fixed printable ASCII with PAD/BOS/EOS/UNK IDs 0/1/2/3. Target input is `target[:, :-1]`, next-token labels are `target[:, 1:]`, and cross-entropy ignores PAD. The decoder has a strict future-token causal mask, target and source padding masks, and 1,024 target positions; the longest observed target is 444 tokens. V1 beam search uses 32 beams per spectrum, up to 512 tokens, blocks PAD/BOS/UNK output, allows finished beams only to extend with EOS at zero additional score, and stops when all beams finish or the length limit is reached. Training and generation both call this same `Corpus.inputs`; an earlier feature comparison had maximum absolute difference 2.38e-7.

There is one **operational** v1 issue: its resume guard compares JSON-loaded lists with tuple constants and would reject a restart after interruption. V1 completed its fit, so this did not alter its model or reported predictions. V2 stores those settings as JSON lists and supports restart. The audit found no bug that changes v1 training or prediction behavior; no corrected v1 baseline is needed.

## Does v1 use spectra?

The read-only [`diagnostic_v1.json`](diagnostic_v1.json) uses development inputs and the frozen v1 checkpoint. Donor spectra always have a different official key. For a peak-only exchange, donor peaks are re-encoded with the recipient's precursor while recipient metadata, adduct, and instrument remain. An entire-input exchange also swaps metadata. The matched donor has the same adduct and polarity for 1,933/1,937 spectra; the other four match polarity. Median donor neutral-mass difference is 0.060 Da.

| Development input for original SMILES target | Next-token NLL | Change from correct |
|---|---:|---:|
| Correct peaks and metadata | 0.4793 | — |
| Random other-structure peaks, original metadata | 0.5226 | +0.0433 |
| Mass/adduct/polarity-matched other-structure peaks, original metadata | 0.5111 | +0.0318 |
| Random other-structure entire input | 0.8621 | +0.3828 |
| Matched other-structure entire input | 0.5098 | +0.0305 |

Among 100 fixed development spectra, the top generated official key changed for 89 with random peak exchange, 88 with matched peak exchange, 99 with random entire-input exchange, and 84 with matched entire-input exchange. These are **confirmed** input-sensitivity findings: v1 does use spectral information. They do not prove that its mass representation is sufficient or that input sensitivity implies correct structure recovery. Under the same 32-beam generation, official-key pooling, ±10 ppm query-mass filter, and likelihood ranking, v1 recovered 0/50 exact structures in a fixed 252-spectrum training sample (`train_recovery_sample_keys.csv`, `train_recovery_per_structure.csv`), versus 1/300 on the full development group. All 8,064 training-sample beams ended with EOS (`train_recovery_eos_check.json`). The sample differs from the development distribution, so the two recovery fractions are descriptive rather than a controlled generalization estimate.

## Controlled change and data

[`model.py`](model.py) changes only the old six-feature peak projection. It concatenates those six features with sine/cosine pairs of **actual stored fragment m/z in daltons** at periods 0.01, 0.1, 1, 10, and 100 Da, then uses a small Linear–GELU–Linear–LayerNorm MLP to reach the same 256-dimensional width. The periods are configurable in `train.py` and recorded in `train_config.json`; a period P Da means phase advances by 2π when m/z increases by P Da. Fourier phases and trigonometry are float32 even under bf16 mixed precision. No existing Transformer depth, width, heads, target, peak selection, metadata, optimizer, split, three-epoch budget, or 32-beam decoding setting is changed. Default PyTorch initialization is used for the new peak MLP; all **133 unchanged state tensors** are copied from a freshly initialized v1 architecture under the same seed, and v1's post-initialization RNG state is restored for training.

The v2 [`data.py`](data.py) appends raw fragment m/z as a seventh input feature while keeping the original six unchanged. It reads the **same frozen memory-mapped arrays** through links in this experiment directory, so no data copies or new split are made. `model_v1.py` is a local byte-for-byte snapshot for controlled shared-layer initialization. The initial preflight run was stopped before any checkpoint to remove the shared-weight initialization confound; its config is saved as `aborted_preflight_config.json` and is not a scored model.

The v2 tiny-batch check reached 8/8 exact training strings in 100 updates (token NLL 4.862→0.0045). Future-token and source-padding changes had zero effect on valid logits, while a 0.001-Da change to one real peak produced finite, distinct embeddings. [`mass_feature_audit.json`](mass_feature_audit.json) repeats the finite/distinct check at 50–2,000 Da; [`input_equivalence_v2.json`](input_equivalence_v2.json) confirms that the original six features, metadata, and masks are bitwise identical on 200 sampled rows. The 2,337,266-row epoch schedule still has exact coverage. This checks implementation, not generalization.

## Development comparison

The selected checkpoint is chosen by full development next-token loss after each of three complete epochs. Both models then get exactly 32 generated strings per each of the same 1,937 development spectra. Valid candidates are pooled by official key, scored against all spectra of their molecule by the same length-normalized SMILES likelihood, filtered by query-derived ±10 ppm neutral mass, and limited to 25 distinct structures. [`development_freeze.json`](development_freeze.json) hashes the selected v2 checkpoint and inference code before decoding. [`compare_development.py`](compare_development.py) writes paired results. Final-holdout rows are not used in fitting, selection, or evaluation; the loader checks only their partition count.

Each epoch visited all **2,337,266 spectra of 266,155 eligible structures**, with 13,902 batches and no row sampling. The same three-epoch budget and fused AdamW/cosine schedule as v1 took **36.9 minutes** on an RTX 5090; the progress log showed 1.9 GiB peak PyTorch allocation. Ten-second `nvidia-smi` samples in [`gpu_usage.csv`](gpu_usage.csv) reached 3,092 MiB device memory use; [`hardware_summary.json`](hardware_summary.json) records those observations. [`latest.pt`](latest.pt) contains model, optimizer, scheduler, batch cursor and RNG state for resuming; [`best.pt`](best.pt) is the epoch-3 checkpoint selected by development loss. [`training_history.csv`](training_history.csv), `train_config.json`, and the linked `array_hashes.json` preserve the curve, settings, seed, and data hashes.

| Complete epoch | Training token NLL | Development token NLL |
|---:|---:|---:|
| 1 | 0.6175 | 0.4600 |
| 2 | 0.4066 | 0.4067 |
| 3 | 0.3571 | **0.3863** |

### Generated-only development results

The selected v2 rule and v1 use identical 32-beam budgets, query-derived mass checks, official-key deduplication, multi-spectrum likelihood aggregation, and top-25 limit. [`comparison_results.json`](comparison_results.json) and [`paired_per_structure.csv`](paired_per_structure.csv) give the full paired comparison. All percentages below use the same 300 development structures as denominator.

| Measure | Frozen v1 | Mass encoding v2 |
|---|---:|---:|
| Next-token NLL | 0.4793 | **0.3863** |
| RDKit-parseable generated strings | 61,948/61,984 (99.94%) | 61,509/61,984 (99.23%) |
| Distinct official keys per molecule, mean / median | 127.1 / 119 | 149.9 / 143.5 |
| Molecules with any mass-compatible candidate | 83/300 | **232/300** |
| Correct structure generated anywhere | 1/300 | **38/300** |
| Exact structure at rank 1 | 1/300 | **13/300** |
| Exact structure within rank 5 | 1/300 | **26/300** |
| Exact structure within rank 25 | 1/300 | **37/300** |
| MRR@25 | 0.00333 | **0.05980** |

Paired by official structure key, v2 gained 37 correct generated pools with **zero losses**; it gained 12 top-1, 25 top-5, and 36 top-25 answers with **zero losses** in each category. MRR improved for 36 molecules, worsened for none, and was unchanged for 264. Mass-candidate availability improved for 162 molecules and worsened for 13. Thus the better generation result is not explained solely by a lower token loss: more correct connectivity keys are actually present in generated pools. V2's parseable fraction fell by 0.71 percentage points, although it remains above 99%.

The main remaining failure is candidate generation: **262/300** correct structures never appeared in v2's pool. Of those, 68 molecules had no mass-compatible candidate at all and 194 had mass-compatible candidates but none correct. All 38 generated truths passed the ±10 ppm check; one was ranked **35th** among 44 mass-compatible candidates and missed the top 25. [`failure_analysis.json`](failure_analysis.json) gives these counts. This is a strong **development** improvement on previously inspected identities, not a fresh final-holdout result or proof of novel-structure identification. The final holdout remains reserved for a later frozen evaluation decision.

The v2 run outputs are together in [`development/`](development/): per-spectrum beams, pooled candidates, candidate counts, ranked top-25 SMILES, per-structure outcomes, and summary metrics. No PubChem retrieval or true validation formula was used.

For a short result summary, see [`report.md`](report.md). [`integrity_check.json`](integrity_check.json) verifies frozen hashes, unchanged data links, paired development identities, full training-row count, and the absence of v2 final-holdout outputs.

Possible **subsequent** experiments are chemical-group prediction or adding spectrum summary statistics. Neither is included or launched here.
