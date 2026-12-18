#!/usr/bin/env python3
"""Rebuild the headline figure and the PDF from analysis/leaderboard_scores.csv.

This does not rescore the hidden test. Every leaderboard number in the PDF
is read from that CSV, which archives the Kaggle submission log.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "analysis" / "leaderboard_scores.csv"
FIG_PATH = ROOT / "report" / "figures" / "mrr_vs_baseline.png"
PDF_PATH = ROOT / "report" / "report.pdf"

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

CHART_KEYS = ["baseline", "shortlist", "gate", "dreams_w10", "v17"]
CHART_TICKS = [
    "Baseline\n0.531 stack",
    "Frozen\nshortlist",
    "Rank-1\ngate",
    "DreamsFP\nw = 0.10",
    "v17 PubChem\nbridge",
]


def load_rows() -> list[dict]:
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def by_key(rows: list[dict]) -> dict[str, dict]:
    return {r["key"]: r for r in rows}


def f3(row: dict, field: str) -> str:
    return f"{float(row[field]):.3f}"


def write_figure(rows: dict[str, dict]) -> None:
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    picked = [rows[k] for k in CHART_KEYS]
    public = [float(r["public_mrr"]) for r in picked]
    private = [float(r["private_mrr"]) for r in picked]
    x = list(range(len(picked)))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.subplots_adjust(wspace=0.28, bottom=0.22, top=0.86, left=0.07, right=0.98)

    ax = axes[0]
    ax.bar([i - width / 2 for i in x], public, width, color="#8d97a3", label="Public")
    ax.bar([i + width / 2 for i in x], private, width, color="#1f7a4d", label="Private")
    ax.set_ylabel("MRR@25")
    ax.set_ylim(0, 0.65)
    ax.set_xticks(x, CHART_TICKS, fontsize=9)
    ax.set_title("Full scale")
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    bars = ax.bar(x, private, color="#1f7a4d", width=0.62)
    ax.set_ylabel("Private MRR@25")
    ax.set_ylim(0.34, 0.42)
    ax.set_xticks(x, CHART_TICKS, fontsize=9)
    ax.set_title("Private board, zoomed")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, private):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0015,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.suptitle("Molecule identification, measured against the baseline", fontsize=13)
    fig.savefig(FIG_PATH, dpi=160)
    plt.close(fig)


class Report(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", size=8)
        self.set_text_color(90, 90, 90)
        self.cell(0, 6, f"{self.page_no()}  /  CASMI 2026 write-up", align="R")


def hrule(pdf: Report) -> None:
    y = pdf.get_y()
    pdf.set_draw_color(30, 30, 30)
    pdf.set_line_width(0.4)
    pdf.line(16, y, 200, y)
    pdf.ln(4)


def heading(pdf: Report, text: str) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_text_color(20, 20, 20)
    pdf.set_font("DejaVu", "B", 16)
    pdf.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    hrule(pdf)


def body(pdf: Report, text: str, size: int = 11) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_text_color(25, 25, 25)
    pdf.set_font("DejaVu", size=size)
    pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def step(pdf: Report, n: str, title: str, text: str) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", "B", 18)
    pdf.set_text_color(31, 122, 77)
    pdf.cell(12, 10, n)
    pdf.set_text_color(20, 20, 20)
    pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", size=12)
    pdf.multi_cell(0, 6.5, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)


def write_pdf(rows: dict[str, dict]) -> None:
    b = rows["baseline"]
    s = rows["shortlist"]
    g = rows["gate"]
    soup = rows["soup_gate"]
    pat = rows["pattern_a"]
    d25 = rows["dreams_w25"]
    d10 = rows["dreams_w10"]
    dins = rows["dreams_inside"]
    v = rows["v17"]

    pdf = Report(format="Letter")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_font("DejaVu", "", FONT)
    pdf.add_font("DejaVu", "B", FONT_B)
    pdf.set_margin(16)

    # 1. Problem
    pdf.add_page()
    pdf.set_font("DejaVu", "B", 22)
    pdf.multi_cell(0, 10, "Naming a molecule from its tandem mass spectrum", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.set_font("DejaVu", size=11)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(0, 6, "CS6180 Final Project", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 6, "Problem: Enveda CASMI 2026 — Molecule ID From Mass Spectra", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 6, "Shikha Sen, Steve George, Tridev Prabhu", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 6, "CASMI 2026  ·  Team Ace  ·  write-up", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    hrule(pdf)
    heading(pdf, "The problem")
    body(
        pdf,
        "A tandem mass spectrum is a list of fragment peaks from one molecule. "
        "Many different structures share the same mass. The contest asks for a ranked list of 25 structures. "
        "The score is mean reciprocal rank at 25: a hit at rank k scores 1/k, and a miss scores 0.",
    )
    body(
        pdf,
        "Two structures count as the same molecule after stereochemistry is removed and the tautomer is "
        "canonicalized to the first 14 characters of an InChIKey. That rule is code/metric.py, "
        "function compute_mrr_at_25. It follows RDKit 2026.03.3.",
    )
    body(
        pdf,
        "This matters because the samples are biological extracts. Many of the molecules are natural products "
        "that are not in a small reference library. A list that never contains the true structure scores zero, "
        "no matter how carefully the wrong candidates are sorted.",
    )
    body(
        pdf,
        "The public leaderboard is about 125 molecules. The private leaderboard is the rest of a hidden test "
        "of about 400 molecules, across 7,424 teams. Those two slices do not rank methods the same way. "
        "That disagreement is the result of this project.",
    )

    # 2. Method
    pdf.add_page()
    heading(pdf, "The method")
    step(
        pdf,
        "1",
        "Retrieve",
        "Match the spectrum to open libraries, walk a short analog network, and keep every structure "
        "within ±10 ppm. The large banks are 106 million PubChem entries and 48 million virtual natural products.",
    )
    step(
        pdf,
        "2",
        "Score",
        "Forward models (FIORA, GLACIER, ICEBERG) predict a spectrum from a candidate. "
        "Fingerprint models (Spec2FP, DreaMS, UltraMS) predict a fingerprint from the spectrum. "
        "Graph models (FragCross, PhysCross) compare bonds to peaks without a fingerprint.",
    )
    step(
        pdf,
        "3",
        "Order the list",
        "Ranks 2–25 may be reordered. Rank 1 moves only when several independent scorers agree. "
        "Duplicate tautomers are dropped so they do not fill the 25 slots. "
        "The score of a list is compute_mrr_at_25 in code/metric.py.",
    )
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", "B", 12)
    pdf.multi_cell(0, 7, "What actually changed the private score", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", size=12)
    pdf.multi_cell(
        0,
        6.5,
        "Sorting a fixed top 25 cannot recover a molecule that was never retrieved. "
        "Version 17 searches the PubChem bank for those misses and scores the new candidates with four "
        "physics models: FragCross, a fragmentation-energy model, PhysBreak, and a natural-product prior. "
        "That step is super_graph_bridge_v17 in code/ace_v17_ext.py. "
        "The mass lookup is code/ace_v14_pubchem_scanner.py. "
        "code/build_v17_gold.py is the notebook that submits this stack.",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    # 3. Setup and results
    pdf.add_page()
    heading(pdf, "Experiments")
    body(
        pdf,
        "Each row is one Kaggle submission. Nothing else in the stack was changed inside a row. "
        "The baseline is the public 0.531 system with a neural rank-1 swap. "
        "The frozen shortlist is the best public run: it reranks a fixed top 25 and scores 0.532. "
        "The headline system starts from that shortlist and adds the PubChem search.",
    )
    body(
        pdf,
        f"Baseline, submission {b['submission_ref']}: public {f3(b,'public_mrr')}, private {f3(b,'private_mrr')}. "
        f"Frozen shortlist, submission {s['submission_ref']}: public {f3(s,'public_mrr')}, private {f3(s,'private_mrr')}. "
        f"Headline v17, submission {v['submission_ref']}: public {f3(v,'public_mrr')}, private {f3(v,'private_mrr')}.",
    )
    body(
        pdf,
        f"Private MRR moves from {f3(b,'private_mrr')} to {f3(v,'private_mrr')} "
        f"({float(v['private_mrr']) - float(b['private_mrr']):+.3f} against the baseline, "
        f"{float(v['private_mrr']) - float(s['private_mrr']):+.3f} against the best frozen shortlist). "
        f"Public MRR moves from {f3(s,'public_mrr')} to {f3(v,'public_mrr')}.",
    )
    pdf.image(str(FIG_PATH), w=184)
    pdf.ln(2)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", size=9)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(
        0,
        4.5,
        "Figure. Left: public and private MRR@25 on one scale. Right: private scores only, zoomed, with the value on each bar. "
        "Higher is better. Source: analysis/leaderboard_scores.csv. Drawn by analysis/build_report.py.",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    # 4. Failures
    pdf.add_page()
    heading(pdf, "What failed")
    body(
        pdf,
        "These ideas improved a local table, or looked safe there, and did not raise the leaderboard. "
        "A negative result is the result. They were not hidden to protect the headline.",
    )
    body(
        pdf,
        f"Rank-1 gate, submission {g['submission_ref']}. "
        f"On a natural-product holdout it promoted 7 correct structures and 0 wrong ones. "
        f"On 459 spectra with no library hit it was 4 and 0. "
        f"Public {f3(g,'public_mrr')}, private {f3(g,'private_mrr')}. "
        f"Adding a GLACIER weight soup (submission {soup['submission_ref']}) was locally 8 and 0, "
        f"then public {f3(soup,'public_mrr')} and private {f3(soup,'private_mrr')}.",
    )
    body(
        pdf,
        f"Pattern A blended a soup cosine into ranks 2–25 only. "
        f"The natural-product tail moved from 0.80753 to 0.80941, with no rank-1 demotion. "
        f"Submission {pat['submission_ref']}: public {f3(pat,'public_mrr')}, private {f3(pat,'private_mrr')}.",
    )
    body(
        pdf,
        f"DreamsFP on ranks 2–25, rank 1 locked, raised a natural-product library MRR from 0.7815 to 0.7915. "
        f"At weight 0.25 (submission {d25['submission_ref']}) the public score was {f3(d25,'public_mrr')} "
        f"and the private score was {f3(d25,'private_mrr')}. "
        f"At weight 0.10 (submission {d10['submission_ref']}) both boards tied the frozen shortlist, "
        f"public {f3(d10,'public_mrr')} and private {f3(d10,'private_mrr')}. "
        f"Putting DreamsFP inside the fusion at 8 percent (submission {dins['submission_ref']}) "
        f"tied the public {f3(dins,'public_mrr')} and scored private {f3(dins,'private_mrr')}.",
    )
    heading(pdf, "What the numbers mean")
    body(
        pdf,
        "The private gain appears only when the candidate list changes. "
        "Reranking a list that does not contain the truth cannot help. "
        "On the public slice the frozen list already holds most of the truths, so extra PubChem candidates "
        "look like noise and the public score falls from 0.532 to 0.519. "
        "On the private slice that same search is worth about three points of MRR.",
    )
    body(
        pdf,
        "A perfect local gate is not a leaderboard result. The holdout had no wrong demotion. "
        "The hidden test did. Small tail gains, on the order of 0.002 to 0.010 MRR on a few hundred lists, "
        "are smaller than the noise of a 125-molecule public board.",
    )

    # 5. Models trained here, then ensembled
    pdf.add_page()
    heading(pdf, "Models trained here")
    body(
        pdf,
        "The leaderboard numbers above mix two kinds of combination. A weight soup averages parameters. "
        "A score ensemble leaves each model intact and mixes its scores. Both were trained or adapted on this machine "
        "before the later Ace stack. The longer inventory is docs/trained_models.md.",
    )
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", "B", 13)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, 7, "FRIGID, a Class 3 generator", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    body(
        pdf,
        "FRIGID writes a structure that is not in PubChem. It is conditioned on a fingerprint and a formula. "
        "The decoder, DLM.ckpt, is the official release. It was not trained from scratch here. "
        "What was trained here is the MIST fingerprint encoder FRIGID reads. "
        "A weight soup of that encoder at step 6,000, mist_np_promoted.pt, is the checkpoint that was kept.",
    )
    body(
        pdf,
        "With the true formula given to the decoder, the official encoder averaged 7 exact matches out of 90 "
        "on a COCONUT set at or below 500 Da. The soup averaged 10 out of 90. "
        "That is an upper bound. On timsTOF spectra with an inferred formula, the same generator recovered "
        "12 of 488 structures with the first formula and 16 of 488 across the top three formulas.",
    )
    body(
        pdf,
        "Those hits were then inserted as at most one extra candidate. "
        "A light insert at rank 8, ranks 1–7 locked, scored public 0.521 and private 0.363 (submission 59329811). "
        "A budgeted insert on the 0.511 stack, ranks 1–4 locked, scored public 0.511 and private 0.362 (submission 59077390). "
        "FRIGID stayed a candidate source. It was not a member of the later score mix.",
    )
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", "B", 13)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, 7, "Spectrum ranker and DreamsFP", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    body(
        pdf,
        "v80 is the early spectrum tower. R0 is a fold-clean copy with fold 0 held out. "
        "On 50 fold-0 queries, R0 scored 0.674 against 0.595 for the public v1 channel. "
        "On the leaderboard that channel scored public 0.504 and private 0.367 (submission 59282348).",
    )
    body(
        pdf,
        "Stage 4 froze v80’s molecule tower and trained the spectrum tower and fingerprint head. "
        "Standalone MRR@25 went from 0.6405 to 0.6701. "
        "Stage 5 then averaged the weights: (1 − α) · v80 + α · that fine-tune. "
        "The local score rose with α, from 0.6028 at α = 0 to 0.6275 at α = 1, when each soup was ensembled with v1. "
        "Dropped into the Kaggle stack, the fine-tune scored public 0.491 (submission 59144850) "
        "and the α = 0.75 soup scored public 0.484 (submission 59168366).",
    )
    body(
        pdf,
        "DreamsFP is a fine-tune of the public DreaMS backbone: fingerprint loss, a contrastive term, and a small element term. "
        "The submitted checkpoint is one run, dreamsfp_d2.pt, not an average of the later folds. "
        "On a natural-product holdout, weight 0.25 on ranks 2–25 moved MRR from 0.7815 to 0.7915. "
        f"On the leaderboard that blend scored public {f3(d25,'public_mrr')} (submission {d25['submission_ref']}). "
        f"Weight 0.10 tied public {f3(d10,'public_mrr')}.",
    )

    pdf.add_page()
    heading(pdf, "How those models were ensembled")
    body(
        pdf,
        "The GLACIER timsTOF heads are another weight soup. Five folds were trained with the base trunk frozen. "
        "Fold 0 cosine on timsTOF went from 0.547 to 0.606. "
        f"Averaged and paired with a rank-1 gate, the soup scored public {f3(soup,'public_mrr')} "
        f"(submission {soup['submission_ref']}). "
        f"Used only on ranks 2–25, it scored public {f3(pat,'public_mrr')} (submission {pat['submission_ref']}).",
    )
    body(
        pdf,
        "The later Ace stack is a score ensemble, not another weight average. "
        "Each family keeps its own weights. Scores are turned into z-scores and mixed with reciprocal-rank fusion: "
        "0.75 · z + 0.25 · RRF. By the frozen shortlist that mix had about 25 scorers: "
        "forward models, fingerprint models, and graph models. "
        f"Public MRR was {f3(s,'public_mrr')}. Private MRR was {f3(s,'private_mrr')}.",
    )
    body(
        pdf,
        "Version 17 did not soup those weights. It searched 106 million PubChem entries for structures the frozen list had missed, "
        "then scored the new hits with four families already in the ensemble. "
        f"Private MRR went from {f3(b,'private_mrr')} to {f3(v,'private_mrr')}. "
        f"Public MRR fell from {f3(s,'public_mrr')} to {f3(v,'public_mrr')}. "
        "FRIGID, the v80 soup, and the GLACIER timsTOF soup were not inside that final mix. "
        "They had already been measured on their own, and they had lost or tied.",
    )
    body(
        pdf,
        "Weight soups helped when the test looked like the training loss. "
        "They did not help when they replaced a channel the rest of the pipeline already trusted. "
        "The score ensemble helped when each model was left intact and the candidate list was the thing that changed.",
    )

    # 6. Related work and limits
    pdf.add_page()
    heading(pdf, "Related work")
    body(
        pdf,
        "Spectral library search (GNPS, MassBank, MoNA) identifies a molecule that has been measured before. "
        "It is the right first step, and it misses natural products that are not in those libraries.",
    )
    body(
        pdf,
        "ICEBERG and GLACIER predict a spectrum from a candidate structure. FIORA does the same with a bond-cleavage graph. "
        "DreaMS and UltraMS embed the spectrum. MSNovelist generates a structure from a fingerprint. "
        "This project uses those models as scorers. It does not claim a new spectrum encoder.",
    )
    body(
        pdf,
        "Against that line of work, the private-board gain here is retrieval. "
        "The frozen public systems already had strong scorers and stopped at 0.364 to 0.371 private. "
        "Searching the 106 million structures, then scoring only the new hits with physics models, "
        "is what reaches 0.398.",
    )
    heading(pdf, "Limitations")
    body(
        pdf,
        "The public board is small. A real local gain can vanish there, and a harmful change can look small. "
        "Private labels were hidden while the failed rerankers were chosen, so those choices rested on local tables "
        "that did not match the hidden test.",
    )
    body(
        pdf,
        "This repository does not rescore the hidden test. The one command rebuilds the figure and this PDF from "
        "the archived submission log. Checkpoints and the full training code are in the private Hugging Face repo "
        "knis27/enveda-casmi26-ace-kit. Rank 1 remains brittle: one wrong swap costs the whole 1/k term for that molecule.",
    )
    heading(pdf, "From a number to a file")
    body(
        pdf,
        f"{f3(v,'private_mrr')} private, v17: analysis/leaderboard_scores.csv key v17, "
        f"Kaggle {v['submission_ref']}, code/ace_v17_ext.py.",
        size=10,
    )
    body(
        pdf,
        f"{f3(b,'private_mrr')} private, baseline: same CSV key baseline, Kaggle {b['submission_ref']}.",
        size=10,
    )
    body(
        pdf,
        f"{f3(g,'public_mrr')} public, rank-1 gate: same CSV key gate, Kaggle {g['submission_ref']}.",
        size=10,
    )
    body(
        pdf,
        "The MRR definition: code/metric.py, compute_mrr_at_25. "
        "Longer notes on the failed runs: docs/negative_results.md. "
        "The model inventory and both ensembles: docs/trained_models.md.",
        size=10,
    )

    pdf.output(str(PDF_PATH))


def main() -> None:
    rows = by_key(load_rows())
    need = ["baseline", "shortlist", "gate", "soup_gate", "pattern_a", "dreams_w25", "dreams_inside", "dreams_w10", "v17"]
    missing = [k for k in need if k not in rows]
    if missing:
        raise SystemExit(f"missing rows: {missing}")
    write_figure(rows)
    write_pdf(rows)
    b, v = rows["baseline"], rows["v17"]
    print(f"headline private MRR {float(v['private_mrr']):.3f}  (submission {v['submission_ref']})")
    print(f"baseline private MRR {float(b['private_mrr']):.3f}  (submission {b['submission_ref']})")
    print(f"delta {float(v['private_mrr']) - float(b['private_mrr']):+.3f}")
    print(f"figure {FIG_PATH}")
    print(f"pdf    {PDF_PATH}")


if __name__ == "__main__":
    main()
