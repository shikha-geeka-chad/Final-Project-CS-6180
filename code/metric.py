"""Official Enveda CASMI 2026 evaluation metric & RDKit 2026.03.3 canonicalization.

Matches `/workspace/casmi26/notebooks/metric_casmi-mean-reciprocal-rank/` 100%
in canonicalization order, heavy-atom gating, validation rules, and MRR@25 scoring.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

EXPECTED_RDKIT_VERSION = "2026.03.3"

assert rdkit.__version__ == EXPECTED_RDKIT_VERSION, (
    f"RDKit version mismatch: expected {EXPECTED_RDKIT_VERSION}, "
    f"got {rdkit.__version__}. Install rdkit==2026.3.3."
)

RDLogger.DisableLog("rdApp.*")
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


class HostVisibleError(Exception):
    """Raised when the ground-truth solution table is malformed."""


class ParticipantVisibleError(Exception):
    """Raised when a submission violates competition format constraints."""


def _init_worker() -> None:
    """Initialize a fresh TautomerEnumerator per forked/spawned worker."""
    global _TAUTOMER_ENUMERATOR
    RDLogger.DisableLog("rdApp.*")
    _TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def canonicalize_smiles_to_ik14(smiles: str) -> tuple[str | None, str | None]:
    """Canonicalize SMILES to (tautomer-canonical InChIKey14, canonical SMILES).

    Matches the official competition metric exactly:
    1. Parse SMILES with RDKit 2026.03.3.
    2. Strip stereochemistry (`Chem.RemoveStereochemistry`) BEFORE tautomer
       canonicalization so stereo centres cannot pin double bonds into a
       different canonical tautomer.
    3. Canonicalize tautomer with `rdMolStandardize.TautomerEnumerator().Canonicalize`.
    4. Extract `Chem.MolToInchiKey(canonical_mol)[:14]` and canonical SMILES.

    Returns `(None, None)` if parsing or canonicalization fails.
    """
    if not isinstance(smiles, str) or not smiles:
        return (None, None)
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return (None, None)
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        if not inchikey or len(inchikey) < 14:
            return (None, None)
        canon_smiles = Chem.MolToSmiles(canonical_mol, canonical=True)
        return (inchikey[:14], canon_smiles)
    except (ValueError, RuntimeError, TypeError):
        return (None, None)


def heavy_atom_composition(smiles: str) -> tuple[tuple[str, int], ...] | None:
    """Heavy-atom element counts (excluding H, ignoring charge) as a hashable key.

    Matches the official metric's cheap pre-canonicalization gate: molecules
    sharing an InChIKey14 always share the same heavy-atom skeleton, while
    protomers / charge variants can differ in H count or formal charge.
    """
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        counts: dict[str, int] = {}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym != "H":
                counts[sym] = counts.get(sym, 0) + 1
        return tuple(sorted(counts.items()))
    except (ValueError, RuntimeError, TypeError):
        return None


def deduplicate_predictions(
    smiles_list: Sequence[str],
    top_k: int = 25,
    canon_cache: dict[str, tuple[str | None, str | None]] | None = None,
) -> list[str]:
    """Deduplicate ranked SMILES predictions by tautomer-canonical InChIKey14.

    Preserves input order, skips invalid/unparseable SMILES, and keeps at most
    `top_k` unique structures.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    seen_ik14: set[str] = set()
    out: list[str] = []
    cache = canon_cache if canon_cache is not None else {}

    for smi in smiles_list:
        if not isinstance(smi, str):
            continue
        smi_clean = smi.strip()
        if not smi_clean:
            continue
        if smi_clean not in cache:
            cache[smi_clean] = canonicalize_smiles_to_ik14(smi_clean)
        ik14, _ = cache[smi_clean]
        if ik14 is None or ik14 in seen_ik14:
            continue
        seen_ik14.add(ik14)
        out.append(smi_clean)
        if len(out) >= top_k:
            break
    return out


def _summarize_ranks(
    rrs: list[float],
    hit_ranks: list[int | None],
    max_rank: int = 25,
) -> dict[str, Any]:
    n = len(rrs)
    if n == 0:
        return {
            "n": 0,
            f"mrr_at_{max_rank}": 0.0,
            "mrr_at_25": 0.0,
            "hit_at_1": 0.0,
            "hit_at_3": 0.0,
            "hit_at_5": 0.0,
            "hit_at_10": 0.0,
            "hit_at_25": 0.0,
        }
    rr_arr = np.asarray(rrs, dtype=np.float64)
    hr_arr = np.asarray([r if r is not None else max_rank + 1000 for r in hit_ranks], dtype=np.int64)
    mrr = float(rr_arr.mean())
    res: dict[str, Any] = {
        "n": int(n),
        "mrr_at_25": mrr if max_rank == 25 else float(np.where(hr_arr <= 25, rr_arr, 0.0).mean()),
        "hit_at_1": float((hr_arr <= 1).mean()),
        "hit_at_3": float((hr_arr <= 3).mean()),
        "hit_at_5": float((hr_arr <= 5).mean()),
        "hit_at_10": float((hr_arr <= 10).mean()),
        "hit_at_25": float((hr_arr <= min(25, max_rank)).mean()),
    }
    if max_rank != 25:
        res[f"mrr_at_{max_rank}"] = mrr
    return res


def _parse_guesses(raw: str | Sequence[str], max_rank: int, strict_max_rank: bool, mol_id: Any) -> list[str]:
    if isinstance(raw, str):
        parsed = [c.strip() for c in raw.split(";")]
        parsed = [c for c in parsed if c]
    else:
        parsed = [str(c).strip() for c in raw if isinstance(c, str) and c.strip()]
    if strict_max_rank and len(parsed) > max_rank:
        raise ParticipantVisibleError(
            f"At most {max_rank} guesses per molecule_id, got {len(parsed)} for {mol_id}"
        )
    return parsed[:max_rank]


def _normalize_acceptable(val: str | Iterable[str]) -> set[str]:
    if isinstance(val, str):
        return {val} if val else set()
    return {v for v in val if isinstance(v, str) and v}


def compute_mrr_at_25(
    pred_dict: Mapping[str, Sequence[str] | str],
    true_ik14_dict: Mapping[str, str | Iterable[str]],
    *,
    strata: Mapping[str, Any] | None = None,
    max_rank: int = 25,
    true_heavy_atom_dict: Mapping[str, tuple[tuple[str, int], ...] | set[tuple[tuple[str, int], ...]]] | None = None,
    preds_are_ik14: bool = False,
    strict_max_rank: bool = False,
    canon_cache: dict[str, tuple[str | None, str | None]] | None = None,
    return_per_molecule: bool = False,
) -> dict[str, Any]:
    """Compute CASMI MRR@25, Hit@{1,3,5,10,25}, and optional per-stratum breakdowns.

    Parameters
    ----------
    pred_dict:
        Mapping `molecule_id -> ranked list of SMILES` (or semicolon-separated string).
        Note: Rank is the raw 1-based position in the submitted list (invalid SMILES
        or duplicate ik14s consume rank slots, matching official scoring).
    true_ik14_dict:
        Mapping `molecule_id -> true canon_ik14` (or iterable/set of acceptable canon_ik14s).
    strata:
        Optional stratification specification, supporting:
        - `dict[mol_id, str]` (one stratum label per molecule),
        - `dict[mol_id, Sequence[str]]` (multiple stratum tags per molecule), or
        - `dict[axis_name, dict[mol_id, str]]` (multiple named axes, e.g. mode & class).
    max_rank:
        Maximum rank cutoff (default 25).
    true_heavy_atom_dict:
        Optional mapping `molecule_id -> heavy_atom_composition` (or set of them) to
        enable the exact official pre-canonicalization heavy-atom gate.
    preds_are_ik14:
        If True, treat prediction entries as already-canonicalized `canon_ik14` strings.
    """
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")

    cache = canon_cache if canon_cache is not None else {}
    gate_cache: dict[str, tuple[tuple[str, int], ...] | None] = {}

    def _get_ik14(smi: str) -> str | None:
        if smi not in cache:
            cache[smi] = canonicalize_smiles_to_ik14(smi)
        return cache[smi][0]

    def _get_gate(smi: str) -> tuple[tuple[str, int], ...] | None:
        if smi not in gate_cache:
            gate_cache[smi] = heavy_atom_composition(smi)
        return gate_cache[smi]

    mol_ids = list(true_ik14_dict.keys())
    all_rrs: list[float] = []
    all_hrs: list[int | None] = []
    per_mol_rr: dict[str, float] = {}
    per_mol_hr: dict[str, int | None] = {}

    for mol_id in mol_ids:
        acceptable = _normalize_acceptable(true_ik14_dict[mol_id])
        raw_preds = pred_dict.get(mol_id, [])
        guesses = _parse_guesses(raw_preds, max_rank=max_rank, strict_max_rank=strict_max_rank, mol_id=mol_id)

        accept_keys = None
        if not preds_are_ik14 and true_heavy_atom_dict is not None and mol_id in true_heavy_atom_dict:
            raw_key = true_heavy_atom_dict[mol_id]
            if isinstance(raw_key, set):
                accept_keys = raw_key
            elif raw_key is not None:
                accept_keys = {raw_key}

        rr = 0.0
        hit_rank: int | None = None
        for rank, guess in enumerate(guesses, 1):
            if preds_are_ik14:
                if guess in acceptable:
                    rr = 1.0 / rank
                    hit_rank = rank
                    break
            else:
                if accept_keys is not None and _get_gate(guess) not in accept_keys:
                    continue
                if _get_ik14(guess) in acceptable:
                    rr = 1.0 / rank
                    hit_rank = rank
                    break

        all_rrs.append(rr)
        all_hrs.append(hit_rank)
        per_mol_rr[mol_id] = rr
        per_mol_hr[mol_id] = hit_rank

    result = _summarize_ranks(all_rrs, all_hrs, max_rank=max_rank)

    if strata is not None and len(strata) > 0:
        sample_val = next(iter(strata.values()))
        # Detect multi-axis mapping: {axis_name: {mol_id: label}}
        if isinstance(sample_val, Mapping):
            strata_out: dict[str, Any] = {}
            for axis_name, axis_map in strata.items():
                buckets_rr: dict[str, list[float]] = defaultdict(list)
                buckets_hr: dict[str, list[int | None]] = defaultdict(list)
                for mol_id in mol_ids:
                    if mol_id not in axis_map:
                        continue
                    lbl = axis_map[mol_id]
                    if isinstance(lbl, (list, tuple, set)):
                        for tag in lbl:
                            buckets_rr[str(tag)].append(per_mol_rr[mol_id])
                            buckets_hr[str(tag)].append(per_mol_hr[mol_id])
                    else:
                        buckets_rr[str(lbl)].append(per_mol_rr[mol_id])
                        buckets_hr[str(lbl)].append(per_mol_hr[mol_id])
                strata_out[str(axis_name)] = {
                    k: _summarize_ranks(buckets_rr[k], buckets_hr[k], max_rank=max_rank)
                    for k in sorted(buckets_rr.keys())
                }
            result["strata"] = strata_out
        else:
            buckets_rr = defaultdict(list)
            buckets_hr = defaultdict(list)
            for mol_id in mol_ids:
                if mol_id not in strata:
                    continue
                lbl = strata[mol_id]
                if isinstance(lbl, (list, tuple, set)):
                    for tag in lbl:
                        buckets_rr[str(tag)].append(per_mol_rr[mol_id])
                        buckets_hr[str(tag)].append(per_mol_hr[mol_id])
                else:
                    buckets_rr[str(lbl)].append(per_mol_rr[mol_id])
                    buckets_hr[str(lbl)].append(per_mol_hr[mol_id])
            result["strata"] = {
                k: _summarize_ranks(buckets_rr[k], buckets_hr[k], max_rank=max_rank)
                for k in sorted(buckets_rr.keys())
            }

    if return_per_molecule:
        result["per_molecule"] = {
            mol_id: {"rr": per_mol_rr[mol_id], "hit_rank": per_mol_hr[mol_id]}
            for mol_id in mol_ids
        }
    return result


def score_official(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = "molecule_id",
    max_rank: int = 25,
) -> float:
    """Exact mirror of the official Kaggle `score()` function."""
    if not isinstance(max_rank, (int, np.integer)) or max_rank < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    required = ["molecule_id", "smiles"]
    if not all(c in submission.columns for c in required):
        raise ParticipantVisibleError(f"Missing columns: {required}")
    if len(submission) == 0:
        raise ParticipantVisibleError("Submission is empty")
    if submission[required].isna().any().any():
        raise ParticipantVisibleError("NaN in required columns")
    if "smiles" not in solution.columns:
        raise ParticipantVisibleError("Solution missing smiles column")
    if submission["molecule_id"].duplicated().any():
        raise ParticipantVisibleError("Each molecule_id must appear exactly once")

    guesses_by_molecule: dict[str, list[str]] = {}
    for molecule_id, raw_guesses in zip(submission["molecule_id"], submission["smiles"]):
        parsed = [candidate.strip() for candidate in str(raw_guesses).split(";")]
        parsed = [candidate for candidate in parsed if candidate]
        if not parsed:
            raise ParticipantVisibleError(f"No guesses for molecule_id {molecule_id}")
        if len(parsed) > max_rank:
            raise ParticipantVisibleError(
                f"At most {max_rank} semicolon-separated guesses per molecule_id, "
                f"got {len(parsed)} for {molecule_id}"
            )
        guesses_by_molecule[molecule_id] = parsed

    gate_keys = {
        s: heavy_atom_composition(s)
        for guesses in guesses_by_molecule.values()
        for s in guesses
    }

    sol_dict: dict[str, tuple[set[str], set[tuple[tuple[str, int], ...]]]] = {}
    for _, row in solution.iterrows():
        molecule_id = row["molecule_id"]
        accept_smiles = row["smiles"] if isinstance(row["smiles"], str) else ""
        candidates = [s for s in accept_smiles.split(",") if s]
        if not candidates:
            raise HostVisibleError(f"Solution has no answer SMILES for molecule_id {molecule_id}")
        accept_ik14s = {k for k in (canonicalize_smiles_to_ik14(c)[0] for c in candidates) if k}
        accept_keys = {k for k in (heavy_atom_composition(c) for c in candidates) if k}
        if not accept_ik14s or not accept_keys:
            raise HostVisibleError(
                f"Solution SMILES for molecule_id {molecule_id} could not be parsed: {accept_smiles!r}"
            )
        sol_dict[molecule_id] = (accept_ik14s, accept_keys)

    canon_cache: dict[str, str | None] = {}

    def canon(smi: str) -> str | None:
        if smi not in canon_cache:
            canon_cache[smi] = canonicalize_smiles_to_ik14(smi)[0]
        return canon_cache[smi]

    scores: list[float] = []
    for mol_id, (acceptable, accept_keys) in sol_dict.items():
        ap = 0.0
        for rank, guess in enumerate(guesses_by_molecule.get(mol_id, []), 1):
            if gate_keys[guess] not in accept_keys:
                continue
            if canon(guess) in acceptable:
                ap = 1.0 / rank
                break
        scores.append(ap)

    return float(np.mean(scores))


def _worker_canon_indexed(items: list[tuple[int, str]]) -> list[tuple[int, tuple[str | None, str | None]]]:
    return [(idx, canonicalize_smiles_to_ik14(s)) for idx, s in items]


def canonicalize_smiles_batch(
    smiles_list: Sequence[str],
    n_workers: int | None = None,
    chunksize: int = 512,
) -> list[tuple[str | None, str | None]]:
    """Fast LPT-scheduled multiprocessing RDKit 2026.03.3 canonicalization for large SMILES arrays."""
    n = len(smiles_list)
    if n == 0:
        return []
    if n_workers is None:
        n_workers = min(96, max(1, (os.cpu_count() or 1) // 2))
    if n_workers <= 1 or n < 2000:
        return [canonicalize_smiles_to_ik14(s) for s in smiles_list]

    # Sort indices descending by SMILES length so complex peptides run first in parallel
    indexed = sorted(enumerate(smiles_list), key=lambda x: len(x[1]) if isinstance(x[1], str) else 0, reverse=True)
    n_slow = min(n, max(256, n_workers * 16))
    chunks: list[list[tuple[int, str]]] = [[item] for item in indexed[:n_slow]]
    rest = indexed[n_slow:]
    chunks.extend(rest[i : i + chunksize] for i in range(0, len(rest), chunksize))

    results: list[tuple[str | None, str | None]] = [(None, None)] * n
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_init_worker) as pool:
        for res_chunk in pool.imap_unordered(_worker_canon_indexed, chunks, chunksize=1):
            for idx, val in res_chunk:
                results[idx] = val
    return results
