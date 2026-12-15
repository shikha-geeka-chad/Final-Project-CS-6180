# Negative results

Side experiments run outside the packaged Ace v12b / v17 kit. Several of them improved a local or cross-validation number and then did not raise the Kaggle leaderboard. Scores below are the official public and private MRR@25 for those submissions. The comparison bars are the unchanged 0.532 reproduction (`59669245`: public **0.532**, private **0.370**) and, where a private-board comparison matters, Ace v17 Gold (`59838012`: public 0.519, private **0.398**).

A local win here means a gain on a held-out table that was not the hidden test: the natural-product holdout, the 459 timsTOF molecules with no reference spectrum, or a training-fold diagnostic. Those tables can move while the leaderboard does not, because the hidden test is small and is mostly limited by whether the true structure is already in the top 25.

## 1. Local wins that lost or tied on the leaderboard

| Experiment | What the local table did | Submission | Public | Private | Against 0.532 / 0.370 |
|---|---|---:|---:|---:|---|
| GLACIER timsTOF weight soup, α = 0.50, plus a 0.10 ICE+GL rank-1 gate | NP holdout 8 correct promotions, 0 demotions. Clean 459: 4 / 0. | `59574079` | 0.515 | 0.362 | −0.017 public, −0.008 private |
| Same 0.10 gate on base GLACIER, soup removed | NP holdout 7 / 0. Clean 459: 4 / 0. | `59595994` | 0.511 | 0.360 | −0.021 public, −0.010 private |
| Pattern A: soup cosine blended into ranks 2–25 at w = 0.10, rank 1 locked | NP tail MRR 0.80753 → 0.80941 (6 up, 2 down, 0 rank-1 demotions). Clean 459: 0.013544 → 0.013550 (1 up, 0 down). | `59620271` | 0.519 | 0.367 | −0.013 public, −0.003 private |
| DreamsFP D2 on the 0.531 stack, ranks 2–25, w = 0.25, rank 1 locked | NP library MRR 0.7815 → 0.7915 (26 up, 4 down, 0 rank-1 demotions, 242 molecules). | `59533369` | 0.531 | 0.364 | Matched the 0.531 public line. Private stayed at 0.364, the same as the neural rank-1 swap. |
| DreamsFP after neon17, w = 0.25, rank 1 locked | Same NP blend as above. The 0.75 side was the post-neon17 order, not a rebuilt 6-model score. | `59766825` | 0.530 | 0.369 | −0.002 public, −0.001 private |
| DreamsFP inside the neon17 z-score mix at 0.08 of the linear mix. 0.75·z + 0.25·RRF unchanged. Rank 1 locked. | Intended to stop DreamsFP from overriding the other 12 scorers. | `59785272` | 0.532 | 0.369 | Public tie. Private −0.001. |
| Same after-neon17 blend at w = 0.10 | A lighter pull than the 0.530 run. | `59785293` | 0.532 | 0.370 | Tie on both boards. No gain. |

The rank-1 gate is the clearest miss. It was only allowed to swap rank 1 when ICEBERG and GLACIER agreed and the margin was at least 0.10, and the local counts were perfect (no wrong demotion on the NP holdout or on the 459). Both the soup version and the base-GLACIER version still lost about two points of public MRR. A gate that never fires on the wrong local pair can still fire on the wrong hidden-test pair.

Pattern A and DreamsFP were restricted to ranks 2–25, so they could not demote a correct rank 1. The local gains were real and small (about +0.002 NP MRR for the soup blend, about +0.010 NP MRR for DreamsFP at w = 0.25). On the public board the soup blend lost 0.013. DreamsFP at w = 0.25 lost 0.002. At w = 0.10, and as a 0.08 column inside neon17, DreamsFP tied 0.532 and did not move the private score in a useful direction (0.370 and 0.369).

## 2. Training diagnostics that did not survive contact with the stack

These checkpoints were trained in this project. The diagnostic number is not a leaderboard number.

**Stage-4 spectrum-tower fine-tune (A) and the Stage-5 weight soup.** On the local rank diagnostic, frozen v80 was 0.6405 MRR@25 and A was 0.6701. A weight-space mix with the public model looked better as more weight moved toward A (ensemble-with-v1 MRR@25 from 0.6028 at α = 0 to 0.6275 at α = 1). Inserted into the Kaggle stack:

| Drop-in | Submission | Public | Private |
|---|---:|---:|---:|
| FT-A as the neural channel | `59144850` | 0.491 | 0.353 |
| Soup α = 0.75 | `59168366` | 0.484 | 0.354 |
| Light blend 0.25·v1 + 0.75·v80, after FT-A was closed | `59181953` | 0.498 | 0.354 |

A later GLACIER ensemble pass on the stronger stack (`59412086`) scored public 0.524 and private 0.364, level with “rerank only where it helps” (`59405126`, 0.524 / 0.364) and below the 0.531 line. The timsTOF intensity heads did improve cosine on tims and replay folds (for example fold 0 tims cosine 0.547 → 0.606). That cosine gain is what the soup was built from. It did not become MRR@25 on the hidden test. A fold-0 ranking head on top of the same GLACIER trunk moved the locked-blend MRR by about 0.001 or less, so folds 1–4 were not trained and it was not submitted.

**R0, a fold-clean copy of v80.** On 50 fold-0 queries the local ordering was library 0.084, public v1 0.595, R0 0.674, memorized v80 0.773. On the leaderboard the R0 channel was public **0.504** / private **0.367** (`59282348`). The fold-clean R0 run with analogs off was public **0.494** / private **0.360** (`59224904`). The 50-query holdout was not the leaderboard.

**Dual Encoder V3 and Class-3 analog fill.** V3 reordering ranks 2–25 scored public 0.481 / private 0.360 (`58117999`). Using V3 as the mass-window ranker together with a one-step analog tail scored public **0.160** / private **0.149** (`58110831`). Putting analog products into ranks 21–25 on the 0.492 pipeline scored public 0.477 / private 0.356 (`58459000`). V3 had memorized training identities. It was not a candidate for a later submission.

## 3. Measured, and not submitted, because the clean count was already bad

**UltraMS-Search, zero-shot.** On the 459 molecules with no reference spectrum the MRR stayed at the library floor, 0.00413, with no rank-1 change. On the NP holdout (249 lists) it made 21 correct rank-1 promotions and **77 wrong demotions**. A fine-tune on UltraMS-Unsupervised was not started.

**LambdaRank on the candidate lists.** On a 4,324-molecule panel that includes the current rank and library features, MRR went from 0.504 to 0.842, with 1,986 correct rank-1 promotions and 34 wrong ones. That panel is not a clean split: the features can see the list the baseline already sorted. On the clean 459, LambdaRank MRR was 0.0235 (9 promotions, 0 demotions) and a hand blend of the same scores was 0.0255 (11 promotions, 0 demotions). The hand blend won. LambdaRank was not submitted.

**DreamsFP as a rank-1 voter.** On the clean lists it had 12 correct promotions and 0 demotions. The 0.532 stack already has a neural rank-1 swap that requires 4 of 4 scorers. A second rank-1 rule is the same failure mode as the 0.10 gate, which was locally clean and publicly 0.515 and 0.511. DreamsFP was kept off rank 1. The two blends that were submitted (section 1) only touched ranks 2–25.

## 4. Flat or harmful stack edits

These were one change at a time on an earlier public stack. None of them is the private-board jump in the kit (that jump is candidate recall on PubChem, not another reranker).

| Change | Submission | Public | Private | Reading |
|---|---:|---:|---:|---|
| Pairwise gate, one swap from ranks 2–4, gap ≥ 0.10, library &lt; 0.70 | `59470501` | 0.527 | 0.362 | No movement past the 0.527 neighbour line. |
| Candidate rank-stability rerank | `59463268` | 0.527 | 0.362 | Same. |
| Analog neighbourhood 8 → 12 | `59458227` | 0.527 | 0.362 | +0.001 public from 0.526. Private unchanged. |
| Analog channel turned off | `59328625` | 0.516 | 0.363 | Public drop. |
| GNPS NIST14 matches restored (117 rows) | `59308178` | 0.520 | 0.363 | No gain. |
| Light FRIGID rescue, at most one candidate, ranks 1–7 locked | `59329811` | 0.521 | 0.363 | No gain. |
| FRIGID on the 0.511 v80 stack, ranks 1–4 locked | `59077390` | 0.511 | 0.362 | Flat. |
| Gated rank-1 swap, margin ≥ 0.75 | `58459588` | 0.475 | 0.351 | Rank 1 got worse. |
| v214 | `59350253` | 0.522 | 0.360 | Below the 0.526 line. |

`TOP_NEIGHBOURS` 12 → 16 was not submitted. The 8 → 12 step had already shown a +0.001 public change and a flat private score.

## 5. What repeated

1. **A clean local promotion count is not a leaderboard result.** The ICE+GL gate was 8/0 and 7/0 on the NP holdout and 4/0 on the 459, then 0.515 and 0.511 public.
2. **A small tail MRR gain does not show up in MRR@25 on ~125 public molecules.** Pattern A’s NP gain was +0.0019. DreamsFP’s NP gain was about +0.010. Public scores were 0.519 and 0.530–0.532.
3. **Cosine and in-fold MRR moved more than the leaderboard.** GLACIER timsTOF cosine, Stage-4 A (0.6405 → 0.6701), and R0 on 50 fold-0 queries all improved a training or holdout metric. The corresponding submissions were 0.484–0.524 public.
4. **Rank 1 is where a false swap is expensive.** Gates and V3-style rank-1 rules lost. Locks on rank 1 avoided that failure and also capped the upside: the DreamsFP ties at 0.532 did not beat the untouched reproduction.
5. **The private board did not reward these rerankers.** Across this list the private scores sit at 0.351–0.370. The private jump to 0.395–0.398 is the PubChem candidate-expansion path in the kit, not another blend of scores on a frozen top 25.
