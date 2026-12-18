# Class 1 reference expansion with weighted entropy v1

## Question

Does searching the full set of eligible reference acquisitions improve actual Class 1 predictions when the matching and ranking rules stay fixed? This is a comparative development run on the existing confirmation identities, which have already been evaluated in prior experiments.

## Controlled comparison

The query identities, query spectrum per identity, official structure keys, identity exclusions, train/confirm reference partitions, same-library exclusion, same-polarity requirement, ±10 ppm neutral-mass window, peak cleaning, 0.02 Da tolerance, cosine reference selection, weighted entropy score, top-50 candidate budget, and top-25 output were held fixed. No model was trained. The visible placeholder test data, modified cosine, and tolerance changes were not used.

The historical build has two successive reference restrictions: `prepare_corpus.py` retains at most two rows per structure/library/polarity, then `build_pairs.py` deduplicates to the first row per group before building the searched bank. The effective original index had **98,124** references. The expansion searches **709,208** eligible source acquisitions for every structure in the frozen cross-library identity pool and allowed reference partition, adding **611,084** rows (7.23× the original index). All competing structures receive the same expanded search.

For each query, the unchanged retrieval rule selects the highest-cosine reference acquisition for each distinct official structure key across the complete mass window. The unchanged weighted-entropy score is calculated on that selected reference, and it reorders cosine's top 50 distinct structures. The single frozen query per molecule means the existing query aggregation rule remains unchanged.

The 41-molecule “newly matchable” cohort comes from the prior full-source audit. One of those, `UJOBWOGCFQCDNV`, has positive cosine only on references that clean to one peak; the existing matcher removes references with fewer than three cleaned peaks. It therefore stays out under the fixed preprocessing. The other 40 have at least one usable positive-cosine reference in the expanded index.

## Results

| Metric | Capped reference bank | Expanded reference bank |
|---|---:|---:|
| Confirmation structures | 2,567 | 2,567 |
| Truths in cosine top 50 | 2,496 | 2,536 |
| Correct at rank 1 | 2,340 | 2,461 |
| Correct at rank 5 | 2,479 | 2,529 |
| Correct at rank 25 | 2,495 | 2,536 |
| MRR@25 | 0.93580 | **0.97000** |

On the 41 newly matchable truths, **40 entered cosine's top 50, all 40 reached entropy's top 25, and 36 ranked first**. The remaining one was filtered by the unchanged minimum-three-cleaned-peaks rule described above.

Paired against the saved entropy baseline, expansion produced **137 rank-1 gains and 16 losses** (net +121), **41 top-25 gains and no losses**, and **+0.03420 MRR@25**. The top-25 gains consist of the 40 newly available truths plus one prior rank-30 truth that moved into the top 25.

Additional references also strengthened wrong candidates. The maximum wrong-candidate cosine increased for **1,277/2,567** queries (mean increase 0.0461; median 0). The expanded cosine top 50 contained **629 additional wrong-candidate entries across 484 queries** compared with the capped list. Thus reference expansion improves truth coverage, but it also gives competitors more chances to find strong matches; ranking and top-25 outcomes are measured above rather than inferred from coverage alone.

The capped-index reproduction matches the saved entropy rank for all 2,567 query identities, counting the 71 missing truths as missing in both runs.

## Runtime and files

The run took **44.0 seconds** and reached **1,837 MB peak RSS** on CPU. It scored 209,488 mass-window reference comparisons after excluding same-library references to the query identity.

- `run.py`: full uncapped-source scan, fixed cosine retrieval, entropy reranking, and paired scoring.
- `settings.json`: frozen matching and retrieval settings.
- `results.json`: metrics, paired changes, runtime/memory, data hashes, and checks.
- `confirm_tasks.csv`: frozen query rows.
- `eligible_identity_partitions.csv`: frozen cross-library identity pool and partitions.
- `newly_matchable_truths_uncapped_source.csv`: 41-identity diagnostic cohort.
- `expanded_candidate_scores.parquet`: entropy-ranked expanded top-50 candidates and selected references.
- `expanded_ranked_top25.csv` / `.parquet`: final expanded predictions.
- `expanded_per_structure.csv`: per-identity candidate recall and rank diagnostics.
- `paired_comparison.csv`: baseline versus expanded per-identity outcomes.

This remains comparative development evidence, not untouched validation. In particular, 41 added correct candidates do not imply 41 gains; the observed top-25 gain was 41 after reranking the complete competing candidate pool.
