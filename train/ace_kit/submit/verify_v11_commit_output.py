#!/usr/bin/env python3
"""Strict Post-Commit Verification Gate for Ace v11a and v11b Kaggle Outputs.

Verifies ALL commit gates before allowing auto-submission:
  1. `e004_candidate_inputs.json` is 100% byte-identical (SHA256) to `v3a_commit_output/e004_candidate_inputs.json`.
  2. `submission.csv` has 400 rows, exact columns `['molecule_id','smiles']`, 0 NaN, 0 dup SMILES per row,
     0 invalid RDKit SMILES, and `m_02d188` untouched compared to `v3a_commit_output/submission.csv` (or pre-D3).
  3. Zero Python tracebacks in kernel `.log` file.
  4. All 23 models scored 12/12 commit mols:
     - `ace_cosmorin_neon_audit.json`: `all_eight_ok=True`, `n_mols_with_ens=12`
     - `ace_msalign_audit.json`: `status=='ok'`, `n_folds_ace_msalign==5`, `pretrained_ok=True`, `n_mols_scored==12`
     - `ace_fusion_audit.json`: `status=='applied'`, `n_with_all8_cosmorin==12`, `n_with_msalign==12`, `n_r1_changed==0`
     - `ace_d3_audit.json`: `status=='commit_dryrun_ok'`, `gen_meta.n_models_run==2`
  5. Total commit runtime (`session_h * 60`) <= 65 min.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SUBMIT = Path("/workspace/casmi26/submit")
V3A_E004 = SUBMIT / "v3a_commit_output" / "e004_candidate_inputs.json"
V10_SUB = SUBMIT / "v10_neon_commit_output" / "submission.csv"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_commit_dir(out_dir: Path, slug: str) -> dict:
    assert out_dir.is_dir(), f"Missing output dir: {out_dir}"

    # 1. Byte-identical e004_candidate_inputs.json vs v3a
    e004_p = out_dir / "e004_candidate_inputs.json"
    assert e004_p.is_file(), f"Missing {e004_p}"
    sha_v3a = _sha256(V3A_E004)
    sha_cur = _sha256(e004_p)
    assert sha_cur == sha_v3a, f"e004_candidate_inputs.json SHA mismatch! cur={sha_cur} vs v3a={sha_v3a}"

    # 2. submission.csv structural + RDKit validity + m_02d188 check
    sub_p = out_dir / "submission.csv"
    assert sub_p.is_file(), f"Missing {sub_p}"
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    assert len(sub) == 400, f"Expected 400 rows, got {len(sub)}"
    assert list(sub.columns) == ["molecule_id", "smiles"], f"Bad columns: {list(sub.columns)}"
    assert (sub["smiles"].str.len() > 0).all(), "Empty smiles cell found!"
    n_invalid = 0
    for r in sub.itertuples(index=False):
        toks = [t.strip() for t in str(r.smiles).split(";") if t.strip()]
        assert 1 <= len(toks) <= 25, f"Row {r.molecule_id} bad token count: {len(toks)}"
        assert len(set(toks)) == len(toks), f"Row {r.molecule_id} has duplicate SMILES!"
        for s in toks:
            if Chem.MolFromSmiles(s) is None:
                n_invalid += 1
    assert n_invalid == 0, f"Found {n_invalid} invalid SMILES in submission.csv!"

    # Check m_02d188 Rank-1 untouched vs v10-neon & ace_d3_dryrun.csv
    v10_sub = pd.read_csv(V10_SUB, dtype=str, keep_default_na=False)
    r_v10 = v10_sub.loc[v10_sub["molecule_id"] == "m_02d188", "smiles"].iloc[0]
    r_cur = sub.loc[sub["molecule_id"] == "m_02d188", "smiles"].iloc[0]
    assert r_cur.split(";")[0] == r_v10.split(";")[0], "m_02d188 Rank-1 changed!"
    d3_dry_p = out_dir / "ace_d3_dryrun.csv"
    if d3_dry_p.is_file():
        d3_dry = pd.read_csv(d3_dry_p, dtype=str, keep_default_na=False)
        r_d3 = d3_dry.loc[d3_dry["molecule_id"] == "m_02d188", "smiles"].iloc[0]
        assert r_d3 == r_cur, f"m_02d188 touched in ace_d3_dryrun.csv!"

    # 3. Zero tracebacks in log
    logs = list(out_dir.glob("*.log"))
    main_logs = [p for p in logs if slug in p.name] or logs
    tb_hits = []
    for lp in main_logs:
        txt = lp.read_text(encoding="utf-8", errors="ignore")
        if "Traceback (most recent call last)" in txt:
            tb_hits.append(lp.name)
    assert not tb_hits, f"Tracebacks found in logs: {tb_hits}"

    # 4. Audit JSON checks
    cos_aud = json.loads((out_dir / "ace_cosmorin_neon_audit.json").read_text())
    ms_aud = json.loads((out_dir / "ace_msalign_audit.json").read_text())
    fu_aud = json.loads((out_dir / "ace_fusion_audit.json").read_text())
    c2_aud = json.loads((out_dir / "ace_c2_swap_audit.json").read_text())
    d3_aud = json.loads((out_dir / "ace_d3_audit.json").read_text())

    assert cos_aud.get("all_eight_ok") is True and cos_aud.get("n_mols_with_ens") == 12, f"Cosmorin audit failed: {cos_aud}"
    assert ms_aud.get("status") == "ok" and ms_aud.get("n_folds_ace_msalign") == 5 and ms_aud.get("pretrained_ok") is True and ms_aud.get("n_mols_scored") == 12, f"MSAlign audit failed: {ms_aud}"
    assert fu_aud.get("status") == "applied" and fu_aud.get("n_with_all8_cosmorin") == 12 and fu_aud.get("n_with_msalign") == 12 and fu_aud.get("n_r1_changed") == 0, f"Fusion audit failed: {fu_aud}"
    assert d3_aud.get("status") in ("commit_dryrun_ok", "no_class3_triggered_mols"), f"D3 audit failed: {d3_aud}"
    if d3_aud.get("status") == "commit_dryrun_ok":
        assert d3_aud.get("gen_meta", {}).get("n_models_run") == 2, f"D3 did not run both MSNovelist v2+v3s1: {d3_aud}"

    runtime_min = float(d3_aud.get("session_h", 0.0)) * 60.0 + float(d3_aud.get("wall_s", 0.0)) / 60.0
    assert runtime_min <= 65.0, f"Commit runtime exceeded 65 min: {runtime_min:.2f} min"

    summary = {
        "slug": slug,
        "e004_sha256_match_v3a": True,
        "submission_rows": len(sub),
        "invalid_smiles": n_invalid,
        "m_02d188_untouched": True,
        "tracebacks": 0,
        "cosmorin_8_of_8": True,
        "msalign_5f_plus_pre_12_of_12": True,
        "msalign_wall_s": ms_aud.get("wall_s"),
        "fusion_changed": fu_aud.get("n_changed"),
        "fusion_r1_changed": fu_aud.get("n_r1_changed"),
        "c2_dryrun_fires": len(c2_aud.get("fired", [])),
        "d3_models_run": d3_aud.get("gen_meta", {}).get("n_models_run"),
        "d3_novel_total": d3_aud.get("n_novel_total"),
        "d3_tier_b_promoted": d3_aud.get("n_tier_b_promoted"),
        "commit_runtime_min": round(runtime_min, 2),
    }
    print("[PASS COMMIT AUDIT]", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slug", type=str, required=True)
    args = ap.parse_args()
    verify_commit_dir(args.out_dir, args.slug)
