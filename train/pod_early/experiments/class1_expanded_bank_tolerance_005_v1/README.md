# Expanded-bank Class 1: 0.05 Da tolerance test

## Purpose

This is one controlled follow-up to `class1_reference_expansion_entropy_v1`. It tests whether a wider direct peak-matching tolerance recovers some of the 31 truths that were absent from the expanded-bank cosine top 50. All 2,567 frozen confirmation queries are evaluated, so gains and losses from the changed matching rule are counted across the whole set.

The previous expanded-bank entropy experiment remains unchanged and is the comparison baseline.

## Single change

The fragment matching tolerance changes from **0.02 Da to 0.05 Da** for both cosine reference matching and the existing weighted-entropy score. The expanded 709,208-row reference bank, query identities and rows, official keys, identity partitions/exclusions, ±10 ppm neutral-mass window, same-polarity and same-library rules, intensity floor, precursor ceiling, 256-peak cap, intensity transform, cosine best-reference selection, entropy formula, top-50 candidate budget, and top-25 output stay fixed. There is no precursor-shifted matching and no training.

This is a comparative development result on an already inspected confirmation set, not a fresh validation.

## Error partition and results

At the expanded-bank 0.02 Da baseline, the 2,567 queries split into 31 truths absent from cosine top 50, 75 truths ranked 2–25, and 2,461 rank-1 truths.

| Metric | Expanded bank, 0.02 Da | Expanded bank, 0.05 Da |
|---|---:|---:|
| Truths in cosine top 50 | 2,536 | 2,546 |
| Correct at rank 1 | 2,461 | 2,466 |
| Correct at rank 5 | 2,529 | 2,537 |
| Correct at rank 25 | 2,536 | 2,546 |
| MRR@25 | 0.97000 | **0.97222** |

Of the original 31 candidate misses, **10 entered cosine top 50; all 10 reached the entropy top 25 and 4 ranked first**. That leaves 21 of the original candidate misses unrecovered. Among the 75 baseline ranking errors, 3 moved to rank 1 and 72 remained in ranks 2–25; none fell out of the top 25. The overall paired comparison had 7 rank-1 gains and 2 losses, 10 top-25 gains and no losses, and an MRR@25 increase of **0.00222**. The new error partition is 21 candidate misses, 80 ranks 2–25, and 2,466 rank 1.

The widened tolerance also strengthened wrong matches: the maximum wrong-candidate cosine increased for 1,074 queries (mean delta 0.0183; median 0). The relatively small net gain and the remaining 21 candidate misses suggest that tolerance alone addresses only part of the coverage problem. The independent near-peak audit found many misses with no close processed peak even after expanding references.

The earlier audit listed 41 truths with a positive match in raw-eligible references. One of those has only one cleaned peak and is excluded by the frozen minimum-three-cleaned-peaks rule; 40 are valid positive-match cases under this experiment's unchanged preprocessing. Candidate recovery is measured from the full search, so this run does not promote that one-peak reference.

## Runtime and artifacts

The run took **44.8 seconds** and reached **1,788 MB peak RSS** on CPU.

- `run.py`: rebuilds the expanded index and evaluates the 0.05 Da setting.
- `settings.json` and `results.json`: protocol, single parameter change, results, runtime, and memory.
- `baseline_31_candidate_misses.csv`: frozen 0.02 Da misses and their 0.05 Da outcomes.
- `baseline_75_ranking_errors.csv`: frozen baseline rank-2–25 cases.
- `tolerance_005_candidate_top50.csv` / `.parquet`: the complete expanded cosine candidate budget after entropy ordering.
- `tolerance_005_candidate_misses.csv` and `tolerance_005_ranking_errors.csv`: errors after the change.
- `tolerance_005_ranked_top25.csv` / `.parquet`: ranked SMILES, official keys, and selected reference evidence.
- `paired_comparison.csv`: molecule-level baseline and 0.05 Da outcomes.

The next useful comparison should focus on the remaining 21 candidate misses using a distinct, controlled change such as direct-plus-precursor-shifted matching or an intensity-retention ablation. Do not combine those changes with this tolerance result.
