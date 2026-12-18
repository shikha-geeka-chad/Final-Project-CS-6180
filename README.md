# Naming a molecule from its mass spectrum

CS6180 Final Project. Problem: Enveda CASMI 2026 — Molecule ID From Mass Spectra.

Shikha Sen, Steve George, Tridev Prabhu.

The final full report is [`report/Final Report.pdf`](report/Final%20Report.pdf). The earlier short write-up is the supplementary report, [`report/report.pdf`](report/report.pdf).

The task is to rank 25 candidate structures for each tandem mass spectrum. The score is MRR@25 after stereochemistry is removed and the tautomer is canonicalized. The headline result is a private MRR of **0.398**, against a baseline of **0.364**. The gain comes from searching a 106-million-structure bank for molecules the frozen top 25 had missed. Blends that only re-sorted that frozen list did not raise the private score. Those runs are reported in the PDF.

## Install

```bash
pip install -r requirements.txt
```

Python 3.10 or newer. The command below needs `matplotlib` and `fpdf2`. It does not need a GPU, RDKit, or the model weights.

## One command

```bash
python analysis/build_report.py
```

That command reads `analysis/leaderboard_scores.csv` and writes:

- `report/figures/mrr_vs_baseline.png`
- `report/report.pdf`

It prints the headline private MRR, the baseline, and the difference. It does not resubmit to Kaggle. The hidden test was scored by the contest. This command rebuilds the figure and the report from the archived scores.

## Where the data come from

| Piece | Source |
|---|---|
| Spectra, labels, and the MRR@25 definition | Kaggle competition `enveda-CASMI26-molecule-id-mass-spectra` |
| Every public and private number in the supplementary report | `analysis/leaderboard_scores.csv`, copied from the Kaggle submission log. Each row has a submission id. |
| Leaderboard rows cited by the final report, including R0 and the two FRIGID inserts | `analysis/final_report_submissions.csv`, copied from the same Kaggle submission log. |
| Metric implementation | `code/metric.py`, function `compute_mrr_at_25`. Needs RDKit 2026.03.3, the contest version. |
| Headline method | `code/ace_v17_ext.py` (`super_graph_bridge_v17`) and `code/ace_v14_pubchem_scanner.py` |
| Notebook that submits that method | `code/build_v17_gold.py` |
| Training code, Ace families and the earlier pod experiments | `train/README.md`. Weights are not in this repo. Checkpoints stay in the private Hugging Face repo `knis27/enveda-casmi26-ace-kit`. |
| Longer notes on runs that lost | `docs/negative_results.md` |
| Models trained here, including FRIGID, and how they were ensembled | `docs/trained_models.md` |

Candidate structures used by the method are public banks: PubChem (about 106 million, with a popularity prior), a virtual natural-product set (about 48 million), and open spectral libraries (GNPS, MassBank, MoNA). NIST rows were not used.

## From a number to a file

| Number | File | Submission |
|---|---|---|
| 0.398 private, the headline | `analysis/leaderboard_scores.csv` row `v17`, and `analysis/final_report_submissions.csv`, produced by `code/ace_v17_ext.py` | `59838012` |
| 0.367 private, R0 channel | `analysis/final_report_submissions.csv` | `59282348` |
| 0.363 private, FRIGID light insert | `analysis/final_report_submissions.csv` | `59329811` |
| 0.362 private, FRIGID budgeted insert | `analysis/final_report_submissions.csv` | `59077390` |
| 0.364 private, the baseline | `analysis/leaderboard_scores.csv` row `baseline` | `59485871` |
| 0.371 private, best frozen shortlist | `analysis/leaderboard_scores.csv` row `shortlist` | `59682825` |
| 0.511 public, rank-1 gate that looked perfect locally | `analysis/leaderboard_scores.csv` row `gate` | `59595994` |
| 0.530 public, DreamsFP at weight 0.25 | `analysis/leaderboard_scores.csv` row `dreams_w25` | `59766825` |
| MRR@25 itself | `code/metric.py`, `compute_mrr_at_25` | — |

`python analysis/build_report.py` rebuilds the supplementary report and the figure. It does not rewrite `report/Final Report.pdf`.

The panel statistics, leakage audits, GLACIER head comparison, MIST seed reruns, and FRIGID oracle tests in the final report stay in that PDF. Those experiment logs were absent from this workspace, so no extra result files were added for them.
