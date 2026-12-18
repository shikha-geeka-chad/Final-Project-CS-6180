# Models trained on this machine, and how they were ensembled

The report PDF includes a short version of this section. This file is the full inventory of the models trained or adapted here, and of the two different ways those models were later combined.

A weight soup averages parameters. A score ensemble keeps each model intact and mixes its scores on the same candidate list. Both were tried. They did not do the same job.

## What each model is for

The contest has three situations, and they were not solved by one network.

| Situation | What is known | Model that was aimed at it |
|---|---|---|
| Class 1 | A reference spectrum exists | Library cosine. Neural rankers were not allowed to override a strong library hit. |
| Class 2 | The structure is in a catalog, but no reference spectrum exists | Spectrum rankers (v80 and its fine-tunes), forward simulators (GLACIER and the later FIORA / ICEBERG heads), fingerprint models (DreamsFP and the later Spec2FP / UltraMS / DreaMS heads). |
| Class 3 | The structure is not in the catalog | A generator. FRIGID, conditioned on a fingerprint and a formula. |

## FRIGID

FRIGID is a spectrum-to-structure generator from the Coley group. It does not pick from PubChem. It writes a structure as a SAFE string, conditioned on a predicted fingerprint and a molecular formula. The decoder checkpoint `DLM.ckpt` is the official release. It was not trained from scratch here.

What was trained here is the fingerprint encoder that FRIGID reads. That encoder is a MIST model. A weight soup of the fine-tuned encoder, taken at step 6,000, was saved as `mist_np_promoted.pt`. On a three-seed COCONUT test at or below 500 Da, with the correct formula given to the decoder, the official encoder averaged 7 exact matches out of 90. The soup averaged 10 out of 90. Soup 6,000 matched soup 5,000 on exact matches and had the higher Tanimoto, so 6,000 is the one that was kept.

That 10/90 number is an upper bound. The decoder was handed the true formula. On timsTOF spectra with an inferred formula, the same generator recovered 12 of 488 structures with the first formula and 16 of 488 across the top three formulas. Those are generator hits before they are inserted into a competition list.

The insertion that was submitted did not use the generator as a ranker. It added at most one new structure into a weak list:

| Insertion | Ranks locked | Submission | Public | Private |
|---|---|---:|---:|---:|
| Light rescue, one candidate at rank 8 | 1–7 | `59329811` | 0.521 | 0.363 |
| Budgeted FRIGID on the 0.511 stack, library below 0.70, mass at most 500 Da | 1–4 | `59077390` | 0.511 | 0.362 |

The code that does the second insertion is `kaggle_v80/frigid_cell.py` in the workspace. It loads `DLM.ckpt` and `mist_np_promoted.pt` together. The public score did not move, because a generated structure that is not then confirmed by a forward simulator is usually a false candidate. FRIGID was left as a candidate source, not as a member of the later score mix.

## Spectrum ranker: v80, R0, and the Stage-4 fine-tune

v80 is the spectrum tower used as the neural channel on the early public notebooks. It had been fit on the full training identities, so a fold-clean copy, R0, was trained with fold 0 held out.

On 50 fold-0 queries the order was: library 0.084, the public v1 channel 0.595, R0 0.674, and the memorized v80 0.773. R0 beat v1 on that small panel. On the leaderboard the R0 channel scored public 0.504 and private 0.367 (`59282348`). The same model with analogs turned off scored public 0.494 and private 0.360 (`59224904`).

Stage 4 started from v80, froze the molecule tower, and trained the spectrum tower and the fingerprint head on hard negatives mined in Stage 3.

| Checkpoint | What was trained | Local MRR@25, standalone | Same model ensembled with v1 |
|---|---|---:|---:|
| Frozen v80 | Nothing new | 0.6405 | 0.6028 |
| A, rank plus fingerprint | Spectrum tower and fingerprint head | 0.6701 | 0.6275 |
| B, rank plus fingerprint plus distillation | Same, plus a distillation term | 0.6689 | 0.6268 |

A is the better of the two fine-tunes. The local gain is real: 0.6405 to 0.6701.

## Weight soups

Stage 5 mixes v80 and fine-tune A in weight space: `(1 − α) · v80 + α · A`. The local score against v1 rises with α.

| α | Ensemble with v1, MRR@25 |
|---:|---:|
| 0.00 | 0.6028 |
| 0.25 | 0.6133 |
| 0.50 | 0.6224 |
| 0.75 | 0.6263 |
| 1.00 | 0.6275 |

Dropped into the Kaggle stack, the same idea lost. Fine-tune A as the neural channel scored public 0.491 and private 0.353 (`59144850`). The α = 0.75 soup scored public 0.484 and private 0.354 (`59168366`). A local weight average is not a leaderboard ranker. The parent list, the library prior, and the mass window are doing most of the work. Replacing the neural channel throws that away.

A second weight soup was the GLACIER timsTOF intensity head. Five folds were trained on timsTOF spectra with the base GLACIER trunk frozen. Fold 0 cosine on timsTOF went from 0.547 to 0.606, and the replay set went from 0.614 to 0.640. The five heads were averaged, and a 50/50 blend with the base checkpoint was the recommended soup. A fold-0 ranking head on the same trunk moved the locked blend by about 0.001, so the other four folds of that head were not trained.

That soup, plus a rank-1 gate that was locally 8 correct and 0 wrong, scored public 0.515 and private 0.362 (`59574079`). Using the soup only on ranks 2–25, at weight 0.10, scored public 0.519 and private 0.367 (`59620271`). The cosine gain survived training and did not survive the leaderboard.

## DreamsFP

DreamsFP is a fine-tune of the public DreaMS self-supervised backbone. The loss is fingerprint cross-entropy, a windowed contrastive term against same-mass negatives, and a small element-count term. The checkpoint used in submissions is one run, `dreamsfp_d2.pt`, not the average of the later InChIKey folds.

On a natural-product holdout, blending it into ranks 2–25 at weight 0.25 moved library MRR from 0.7815 to 0.7915, with no rank-1 demotion. On the 0.531 stack that blend scored public 0.531 and private 0.364 (`59533369`), the same private score as the stack without it. On the 0.532 stack, weight 0.25 scored public 0.530. Weight 0.10, and an 8 percent share inside the neon17 mix, tied public 0.532 and did not raise the private score.

The InChIKey folds were trained and then not submitted as an average. Fold selection used half natural-product and half natural-product-library score. Averaging them would have been another ensemble. It was not the one that shipped.

## The later score ensemble

The Ace stack, documented in the Hugging Face kit and in the PDF, is a score ensemble, not a weight soup. Each family keeps its own weights. For each molecule the scores are turned into z-scores and mixed, then mixed again with reciprocal-rank fusion: `0.75 · z + 0.25 · RRF`. Rank 1 stays put unless several families agree.

By v12b that mix had about 25 scorers: forward models (FIORA, GLACIER, ICEBERG), fingerprint models (Spec2FP, UltraMS, DreaMS), and graph models that do not use a fingerprint (FragCross, MSAlign, and the eight neon17 architectures). Public MRR was 0.532. Private MRR was 0.371. That is the frozen-shortlist line in the PDF.

v17 did not add another weight soup. It added candidates the frozen list had missed, from a 106-million PubChem scan, and scored those new candidates with four of the families already in the ensemble: FragCross, the fragmentation-energy model, PhysBreak, and a natural-product prior. Private MRR went from 0.364 on the baseline to 0.398. Public MRR fell from 0.532 to 0.519.

FRIGID was not folded into that 25-model z-score. The MIST soup that feeds it remained a Class 3 generator. The GLACIER timsTOF weight soup and the Stage-5 v80 soup were not the GLACIER or the neural channel inside v17. Those earlier soups had already been measured, and they had lost or tied.

## What the ensemble comparison says

| How the models were combined | Local result | Leaderboard |
|---|---|---|
| MIST weight soup inside official FRIGID | 7/90 to 10/90 exact, oracle formula | Inserting one generated structure: public 0.521 and 0.511 |
| Stage-5 weight soup of v80 and fine-tune A | Local MRR rose with α, best at α = 1 | Public 0.484 to 0.491 |
| GLACIER timsTOF weight soup | TimsTOF cosine up about 0.06 | Public 0.515 with a rank-1 gate, 0.519 as a tail blend |
| DreamsFP score blend on ranks 2–25 | Natural-product MRR 0.7815 to 0.7915 | Public 0.530 to 0.532, no private gain |
| Ace z-score plus RRF, many families, frozen list | — | Public 0.532, private 0.371 |
| Same families, but scoring new PubChem candidates | — | Public 0.519, private 0.398 |

Weight soups helped when the test looked like the training loss: cosine, exact match given the true formula, or a rank diagnostic on a fixed candidate list. They did not help when the submission replaced a channel that the rest of the pipeline already trusted. The score ensemble helped when each model was left intact and only the candidate list changed.
