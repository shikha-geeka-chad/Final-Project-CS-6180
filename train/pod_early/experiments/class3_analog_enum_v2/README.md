# Class 3 Analog Enumerator V2

## Purpose

V2 tests whether shift-aware seed selection, additional two-step graph edits, and explicit tracking of converging seed paths can recover the true structure when it is deleted from the seed bank.

This is inference-only: no model was trained. It uses the frozen Class 2 Dual Encoder V3 checkpoint to retrieve and score seed/product structures. The exhaustive structural oracle was intentionally skipped, so the results measure only products reachable from retrieved seeds.

## Method

### Seed bank and exclusions

- Fitting seed structures: **266,155**.
- COCONUT structures added after official-key deduplication: **436,359**.
- Unique allowed seeds: **702,514**.
- All **8,040 reserved identity keys** were forbidden as seeds, including each query truth.
- Seed mass windows: **±15 ppm** around the mass implied by each shift rule.
- Product mass filter: **±10 ppm** around query neutral mass.

The run reused saved query-spectrum embeddings from the V1 benchmark and the frozen V3 checkpoint (`selected.pt`, SHA-256 `e0bfa59d0b8b8261a568ec86d750f6905aa9b3360390a5b620e1eff62dd4987a`).

### Seed selection and edits

For each query spectrum, the run selected up to **60 unique seeds**. It first reserved up to one seed per each of the 34 shift routes, then filled remaining places by V3 seed cosine. It applied all **24 single-shift rules** from the V1 mutator and these ten ordered two-step edits:

| Two-step edit | Net mass shift (Da) |
|---|---:|
| +2O | +31.989830 |
| +2CH2 | +28.031300 |
| +O then +CH2 | +30.010565 |
| -2O | -31.989830 |
| -2CH2 | -28.031300 |
| -O then -CH2 | -30.010565 |
| +CH2 then -O | -1.979265 |
| +O then -CH2 | +1.979265 |
| +O then +H2 | +18.010565 |
| +CH2 then +H2 | +16.031300 |

Two-step edits were applied sequentially. Intermediate and final masses were checked before tautomer canonicalization. Products were deduplicated by the competition’s tautomer-normalized connectivity key, InChIKey14.

For each product, V2 recorded the distinct supporting seed identities, their mean V3 seed cosine, and the seed/rule paths. Its score was:

```text
mean target V3 cosine
+ 0.30 × best distinct-seed mean cosine
+ 0.05 × log(1 + number of converging seed identities)
```

Repeated routes from one seed count as one supporting seed; different seed identities count separately. `sum_seed_cosine` is the sum of the mean cosine for each distinct supporting seed. The requested convergence bonus was enabled in this run.

## Results

MRR@25 is molecule-level and uses the official connectivity key. A truth absent from the generated pool, outside the top 25, or with no query spectra contributes zero. The cohorts were evaluated separately and are not combined into one headline score.

| Cohort | Molecules | Queryable | Truth generated | Rank 1 | Top 5 | Top 25 | MRR@25 | Mean generated candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Untouched Reserved — Conservative NP | 13 | 12 | 8 | 0 | 2 | 4 | 0.08333 | 2,111.8 |
| Untouched Reserved — Spectraverse | 295 | 295 | 104 | 16 | 39 | 58 | 0.08778 | 3,171.2 |
| Slice A — Enveda Bruker timsTOF NP | 93 | 93 | 70 | 16 | 23 | 42 | **0.21812** | 2,260.8 |
| Confirmation 200 — Synthetic | 200 | 200 | 1 | 0 | 0 | 1 | 0.00022 | 793.1 |

The 0.21812 Slice A result is the highest V2 MRR@25 among these cohorts. It is comparative development evidence: the Class 3 V1 benchmark had already examined these cohorts, so the reserved cohort names do not make this V2 result a fresh untouched score. The low Synthetic Confirmation result shows the analog rules did not reconstruct these synthetic truths under this seed-selection setup.

## Runtime and limitations

- Runtime: **53,703 seconds** (about **14 hours 55 minutes**).
- Device: NVIDIA GeForce RTX 5090.
- Peak allocated GPU memory: about **106 MB**.
- No visible `test.parquet` scoring, neural training, or oracle scan was performed.
- The run was substantially slower than the earlier 15–20 minute estimate. The 601-molecule benchmark generated and encoded 1,283,786 unique products; CPU-side RDKit mutation/canonicalization and product processing dominated elapsed time.
- The V2 score includes the `0.05 × log(1 + converging seeds)` term. A later proposal that omits this term is a different scoring rule and needs a fresh full-candidate rerank; the saved top-25 alone is insufficient to reproduce it.
- “Catalog missing” here means excluded from the specified seed banks for the diagnostic. It does not establish absence from PubChem or official Class 3 novelty.

## Artifacts

- [run_class3_v2.py](run_class3_v2.py) — inference and ranking implementation.
- [benchmark_results_v2.json](benchmark_results_v2.json) — configuration, cohort metrics, hashes, runtime, and limitations.
- [cohort_metrics_v2.csv](cohort_metrics_v2.csv) — compact per-cohort results.
- [per_molecule_v2.parquet](per_molecule_v2.parquet) — molecule-level candidate coverage and ranks.
- [ranked_predictions_top25_v2.parquet](ranked_predictions_top25_v2.parquet) — ranked generated candidates and seed-convergence evidence.
- `molecule_checkpoints/` — resumable per-molecule generated candidate records and run manifest.
- [run.log](run.log) — execution progress and final cohort table.
