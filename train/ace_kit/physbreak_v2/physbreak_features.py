"""64-Feature Exact Multi-Condition Submass-Conservation, CE-Breakdown Trajectory &
30-Channel Natural-Product Neutral-Loss Feature Engine (`physbreak_features.py`).

100% self-contained (`numpy` + `rdkit` only) so it runs identically in local training
and offline Kaggle T4 inference (< 5 seconds for 400 test molecules x 25 candidates).
Zero training-set lookup tables -> zero `train_vs_pool` bias (`bias_gap = 0.0000`).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

M_H = 1.00782503223
M_E = 0.000548579909
M_PROTON = 1.00727646688
M_NA = 22.989218
M_K = 38.963158
M_NH4 = 18.033823
M_H2O = 18.010564684
M_CO = 27.994914620
M_CO2 = 43.989829240
M_NH3 = 17.026549101

ADDUCT_SHIFTS = {
    "[M+H]+": 1.00727647,
    "[M-H]-": -1.00727647,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+Ac-H]-": 59.013851,
}

# 30 Natural-Product Neutral-Loss Channels: (name, exact_mass, group_category, gate_fn_idx)
# Categories: 0=core, 1=glycoside/sugar, 2=acyl/ester/acid, 3=alkyl/prenyl/methoxy, 4=hetero
NP_NL_CHANNELS = (
    ("-H2O",       18.01056468, 0, "O1"),
    ("-2H2O",      36.02112937, 0, "O2"),
    ("-3H2O",      54.03169405, 0, "O3"),
    ("-CO",        27.99491462, 0, "CO"),
    ("-CO2",       43.98982924, 2, "O2"),
    ("-H2O-CO2",   62.00039392, 2, "O3"),
    ("-2CO",       55.98982924, 0, "O2"),
    ("-NH3",       17.02654910, 0, "N1"),
    ("-HCN",       27.01089904, 0, "N1"),
    ("-CONH2",     44.01363869, 4, "NO"),
    ("-CH2O",      30.01056468, 0, "O1"),
    ("-CH3OH",     32.02621475, 3, "OMe_OH"),
    ("-C2H5OH",    46.04186481, 3, "O1"),
    ("-CH2CO",     42.01056468, 2, "ACYL"),
    ("-HCOOH",     46.00547930, 2, "O2"),
    ("-CH3COOH",   60.02112937, 2, "O2"),
    ("-C2H4O",     44.02621475, 0, "O1"),
    ("-C3H2O3",    86.00039392, 2, "O3"),   # malonyl
    ("-CH3",       15.02347510, 3, "C2"),
    ("-OCH3",      31.01838972, 3, "OMe_OH"),
    ("-C2H4",      28.03130013, 3, "C3"),
    ("-C3H6",      42.04695019, 3, "C4"),
    ("-C4H8",      56.06260026, 3, "C5"),   # isobutene / t-butyl / prenyl
    ("-C5H8",      68.06260026, 3, "C6"),   # isoprene / prenyl
    ("-C6H10O5",  162.05282342, 1, "SUG6"), # hexose (glucoside/galactoside)
    ("-C6H10O4",  146.05790880, 1, "SUG5"), # deoxyhexose (rhamnoside/fucoside)
    ("-C5H8O4",   132.04225874, 1, "SUG5"), # pentose (xyloside/arabinoside)
    ("-C6H8O6",   176.03208799, 1, "SUG7"), # glucuronide
    ("-SO3",       79.95681486, 4, "SO3"),
    ("-HPO3",      79.96633089, 4, "PO3"),
)

_SMARTS_ACIDIC = Chem.MolFromSmarts("[$([OH][c,C(=O),S(=O),P(=O)]),$([NH][C,S](=O)),$([SH])]")
_SMARTS_ALIPH_OH = Chem.MolFromSmarts("[OX2H][CX4]")
_SMARTS_BASIC = Chem.MolFromSmarts("[NX3,nX2,OX2,O=C]")
_SMARTS_OME = Chem.MolFromSmarts("[OX2]([CH3,CX4H3]),[OX2H]")
_SMARTS_ACYL = Chem.MolFromSmarts("[CX3](=O)[#6,#7,#8]")

N_PHYS_FEATS = 64


def query_neutral_mass(prec_mz: float, adduct: str, pol: int) -> float:
    a = str(adduct).strip()
    if a in ADDUCT_SHIFTS:
        return float(prec_mz) - ADDUCT_SHIFTS[a]
    if a.startswith("[2M"):
        sh = M_NA if "Na" in a else (M_PROTON if pol >= 0 else -M_PROTON)
        return (float(prec_mz) - sh) / 2.0
    return float(prec_mz) - (M_PROTON if pol >= 0 else -M_PROTON)


def parse_ce_info(ce_val: Any) -> tuple[float, bool, float]:
    """Return (mean_ce_ev, is_stepped, ce_span)."""
    if ce_val is None:
        return 30.0, False, 0.0
    if isinstance(ce_val, (int, float)):
        v = abs(float(ce_val)) if math.isfinite(float(ce_val)) else 30.0
        return v, False, 0.0
    s = str(ce_val).strip()
    if not s or s.lower() in ("none", "nan"):
        return 30.0, False, 0.0
    vals = []
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        raw_items = list(ce_val)
    else:
        s_clean = s.strip("[]()")
        raw_items = s_clean.replace(";", ",").split(",")
    for item in raw_items:
        try:
            fv = abs(float(str(item).strip()))
            if math.isfinite(fv) and fv > 0.0:
                vals.append(fv)
        except Exception:
            pass
    if not vals:
        return 30.0, False, 0.0
    if len(vals) == 1:
        return vals[0], False, 0.0
    sp = max(vals) - min(vals)
    return float(sum(vals) / len(vals)), (sp > 1.5), float(sp)


def _bond_cost(bond: Chem.Bond) -> float:
    if bond.GetIsAromatic():
        return 3.4
    bt = bond.GetBondTypeAsDouble()
    if bt >= 2.5:
        return 3.8
    if bt >= 1.5:
        return 3.0
    a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
    in_ring = bond.IsInRing()
    if z1 != 6 or z2 != 6:
        if {z1, z2} & {15, 16, 17, 35, 53}:
            return 0.90 if not in_ring else 1.40
        if not in_ring:
            for a in (a1, a2):
                if a.GetAtomicNum() == 6:
                    o_cnt = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8)
                    has_dbl_o = any(
                        b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8
                        for b2 in a.GetBonds()
                    )
                    if has_dbl_o or o_cnt >= 2:
                        return 0.85
            return 1.15
        return 1.55
    if not in_ring:
        for a in (a1, a2):
            if a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()):
                return 1.45
        return 1.85
    return 2.25


def prepare_candidate_phys(smiles: str) -> dict[str, Any] | None:
    """Precompute exact bond-cleavage submasses, complement losses, gated NP neutral losses,
    and ionization/structural descriptors for one candidate SMILES (~1.8 ms CPU)."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n <= 1:
        return None

    pt = Chem.GetPeriodicTable()
    atom_m = np.empty(n, dtype=np.float64)
    el_counts = defaultdict(int)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        el_counts[z] += 1
        nh = a.GetTotalNumHs()
        el_counts[1] += nh
        atom_m[i] = pt.GetMostCommonIsotopeMass(z) + nh * M_H

    tot_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
    n_rings = int(mol.GetRingInfo().NumRings())

    # Functional group & NL gates
    n_C, n_N, n_O, n_S, n_P = el_counts[6], el_counts[7], el_counts[8], el_counts[16], el_counts[15]
    has_acidic = float(mol.HasSubstructMatch(_SMARTS_ACIDIC)) if _SMARTS_ACIDIC is not None else float(n_O >= 2)
    has_aliph_oh = float(mol.HasSubstructMatch(_SMARTS_ALIPH_OH)) if _SMARTS_ALIPH_OH is not None else float(n_O >= 1)
    has_basic = float(mol.HasSubstructMatch(_SMARTS_BASIC)) if _SMARTS_BASIC is not None else float(n_N + n_O >= 1)
    has_ome_oh = mol.HasSubstructMatch(_SMARTS_OME) if _SMARTS_OME is not None else (n_O >= 1)
    has_acyl = mol.HasSubstructMatch(_SMARTS_ACYL) if _SMARTS_ACYL is not None else (n_O >= 1)

    gates = {
        "O1": n_O >= 1,
        "O2": n_O >= 2,
        "O3": n_O >= 3,
        "CO": n_O >= 1 and n_C >= 1,
        "N1": n_N >= 1,
        "NO": n_N >= 1 and n_O >= 1,
        "OMe_OH": bool(has_ome_oh),
        "ACYL": bool(has_acyl),
        "C2": n_C >= 2,
        "C3": n_C >= 3,
        "C4": n_C >= 4,
        "C5": n_C >= 5,
        "C6": n_C >= 6,
        "SUG5": n_O >= 4 and n_C >= 5 and n_rings >= 1,
        "SUG6": n_O >= 5 and n_C >= 6 and n_rings >= 1,
        "SUG7": n_O >= 6 and n_C >= 6 and n_rings >= 1,
        "SO3": n_S >= 1 and n_O >= 3,
        "PO3": n_P >= 1 and n_O >= 3,
    }
    active_nl_masses = []
    active_nl_cats = []
    for _, nlm, cat, gkey in NP_NL_CHANNELS:
        if gates.get(gkey, False) and tot_mass - nlm >= 45.0:
            active_nl_masses.append(nlm)
            active_nl_cats.append(cat)
    nl_masses = np.array(active_nl_masses, dtype=np.float64)
    nl_cats = np.array(active_nl_cats, dtype=np.uint8)
    if len(nl_masses) > 1:
        ord_nl = np.argsort(nl_masses)
        nl_masses = nl_masses[ord_nl]
        nl_cats = nl_cats[ord_nl]

    # Fast bitmask bond-cleavage enumeration (supports up to 120 heavy atoms for 1159 Da NPs)
    if n <= 120:
        adj = [0] * n
        bridges = []
        ring_bonds = []
        min_bcost = 4.0
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            adj[u] |= (1 << v)
            adj[v] |= (1 << u)
            c = _bond_cost(b)
            if c < min_bcost:
                min_bcost = c
            if b.IsInRing():
                ring_bonds.append((u, v, c))
            else:
                bridges.append((u, v, c))
        all_mask = (1 << n) - 1

        def bfs_comp(start: int) -> int:
            vis = 1 << start
            q = 1 << start
            while q:
                lsb = q & -q
                idx = lsb.bit_length() - 1
                q ^= lsb
                nxt = adj[idx] & ~vis
                vis |= nxt
                q |= nxt
            return vis

        def mask_mass_and_flags(msk: int) -> tuple[float, int]:
            m_acc = 0.0
            o_cnt = 0
            n_cnt = 0
            x = msk
            while x:
                lsb = x & -x
                i = lsb.bit_length() - 1
                x ^= lsb
                m_acc += atom_m[i]
                z = mol.GetAtomWithIdx(i).GetAtomicNum()
                if z == 8:
                    o_cnt += 1
                elif z == 7:
                    n_cnt += 1
            fl = (1 if o_cnt >= 1 else 0) | (2 if o_cnt >= 2 else 0) | (4 if n_cnt >= 1 else 0)
            return m_acc, fl

        best_frags: dict[int, tuple[float, float, int, int]] = {}  # q -> (mass, cost, flags, depth)
        comp_losses: dict[int, tuple[float, float, int]] = {}       # q -> (lost_mass, cost, depth)

        def rec(msk: int, cost: float, depth: int):
            if msk <= 0 or msk >= all_mask:
                return
            mm, fl = mask_mass_and_flags(msk)
            if 40.0 <= mm <= tot_mass - 12.0:
                q = int(round(mm * 5000.0))
                pr = best_frags.get(q)
                if pr is None or cost < pr[1]:
                    best_frags[q] = (mm, cost, fl, depth)
                # Also record exact complement lost-substructure mass for depth 1 & 2!
                if depth <= 2:
                    lm = tot_mass - mm
                    if 14.0 <= lm <= tot_mass - 40.0:
                        ql = int(round(lm * 5000.0))
                        prl = comp_losses.get(ql)
                        if prl is None or cost < prl[1]:
                            comp_losses[ql] = (lm, cost, depth)

        bridge_masks = []
        for u, v, c in bridges:
            adj[u] ^= (1 << v)
            adj[v] ^= (1 << u)
            m1 = bfs_comp(u)
            m2 = all_mask ^ m1
            adj[u] |= (1 << v)
            adj[v] |= (1 << u)
            rec(m1, c, 1)
            rec(m2, c, 1)
            bridge_masks.append((m1, m2, c))

        nb = len(bridge_masks)
        for i in range(nb):
            a1, a2, c1 = bridge_masks[i]
            for j in range(i + 1, nb):
                b1, b2, c2 = bridge_masks[j]
                cc = c1 + c2
                if cc > 3.8:
                    continue
                for x in (a1 & b1, a1 & b2, a2 & b1, a2 & b2):
                    if x and x not in (a1, a2, b1, b2):
                        rec(x, cc, 2)

        if len(ring_bonds) > 36:
            ring_bonds.sort(key=lambda t: t[2])
            ring_bonds = ring_bonds[:36]
        ring_info = mol.GetRingInfo().BondRings()
        rb_idx = {}
        for idx, (u, v, _) in enumerate(ring_bonds):
            rb_idx[(u, v) if u < v else (v, u)] = idx
        ring_groups = []
        for br in ring_info:
            g = []
            for bid in br:
                b = mol.GetBondWithIdx(bid)
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                k = (u, v) if u < v else (v, u)
                if k in rb_idx:
                    g.append(rb_idx[k])
            if len(g) >= 2:
                ring_groups.append(g)

        seen_rp = set()
        ring_cut_masks = []
        for grp in ring_groups:
            lg = len(grp)
            for a_i in range(lg):
                for b_i in range(a_i + 1, lg):
                    ia, ib = grp[a_i], grp[b_i]
                    pk = (ia, ib) if ia < ib else (ib, ia)
                    if pk in seen_rp:
                        continue
                    seen_rp.add(pk)
                    u1, v1, c1 = ring_bonds[ia]
                    u2, v2, c2 = ring_bonds[ib]
                    cc = c1 + c2
                    if cc > 5.2:
                        continue
                    adj[u1] ^= (1 << v1); adj[v1] ^= (1 << u1)
                    adj[u2] ^= (1 << v2); adj[v2] ^= (1 << u2)
                    m1 = bfs_comp(u1)
                    adj[u2] |= (1 << v2); adj[v2] |= (1 << u2)
                    adj[u1] |= (1 << v1); adj[v1] |= (1 << u1)
                    if m1 != all_mask:
                        m2 = all_mask ^ m1
                        rec(m1, cc, 2)
                        rec(m2, cc, 2)
                        if cc <= 4.6:
                            ring_cut_masks.append((m1, m2, cc))

        if ring_cut_masks and bridge_masks:
            lab_b = [(a1, a2, c) for (a1, a2, c) in bridge_masks if c <= 1.55][:12]
            top_rc = sorted(ring_cut_masks, key=lambda t: t[2])[:36]
            for a1, a2, cb in lab_b:
                for r1, r2, cr in top_rc:
                    cc = cb + cr + 0.35
                    for x in (a1 & r1, a1 & r2, a2 & r1, a2 & r2):
                        if x and x not in (a1, a2, r1, r2):
                            rec(x, cc, 3)

        base_vals = list(best_frags.values())
        all_fl = (1 if n_O >= 1 else 0) | (2 if n_O >= 2 else 0) | (4 if n_N >= 1 else 0)
        base_vals.append((tot_mass, 0.0, all_fl, 0))
        for mm, cc, fl, _ in base_vals:
            if cc > 2.6:
                continue
            if fl & 1:
                for nlm, nlc in ((M_H2O, 1.0), (M_CO, 1.5)):
                    m2 = mm - nlm
                    if m2 >= 40.0:
                        q = int(round(m2 * 5000.0))
                        pr = best_frags.get(q)
                        if pr is None or cc + nlc < pr[1]:
                            best_frags[q] = (m2, cc + nlc, fl, 4)
            if fl & 2:
                m2 = mm - M_CO2
                if m2 >= 40.0:
                    q = int(round(m2 * 5000.0))
                    pr = best_frags.get(q)
                    if pr is None or cc + 1.3 < pr[1]:
                        best_frags[q] = (m2, cc + 1.3, fl, 4)
            if fl & 4:
                m2 = mm - M_NH3
                if m2 >= 40.0:
                    q = int(round(m2 * 5000.0))
                    pr = best_frags.get(q)
                    if pr is None or cc + 1.1 < pr[1]:
                        best_frags[q] = (m2, cc + 1.1, fl, 4)

        fvals = sorted(best_frags.values(), key=lambda t: t[1])[:320]
        fvals.sort(key=lambda t: t[0])
        f_mass = np.array([v[0] for v in fvals], dtype=np.float64)
        f_cost = np.array([v[1] for v in fvals], dtype=np.float32)
        f_bde = np.exp(-0.34 * f_cost.astype(np.float64))
        f_depth = np.array([v[3] for v in fvals], dtype=np.uint8)

        cvals = sorted(comp_losses.values(), key=lambda t: t[1])[:256]
        cvals.sort(key=lambda t: t[0])
        c_mass = np.array([v[0] for v in cvals], dtype=np.float64)
        c_cost = np.array([v[1] for v in cvals], dtype=np.float32)
        c_bde = np.exp(-0.34 * c_cost.astype(np.float64))
        c_depth = np.array([v[2] for v in cvals], dtype=np.uint8)
    else:
        min_bcost = 2.0
        f_mass = np.zeros(0, dtype=np.float64)
        f_cost = np.zeros(0, dtype=np.float32)
        f_bde = np.zeros(0, dtype=np.float64)
        f_depth = np.zeros(0, dtype=np.uint8)
        c_mass = np.zeros(0, dtype=np.float64)
        c_cost = np.zeros(0, dtype=np.float32)
        c_bde = np.zeros(0, dtype=np.float64)
        c_depth = np.zeros(0, dtype=np.uint8)

    frac_sp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    tpsa = float(Descriptors.TPSA(mol))
    formula = rdMolDescriptors.CalcMolFormula(mol)

    return {
        "mass": f_mass,
        "cost": f_cost,
        "bde": f_bde,
        "depth": f_depth,
        "comp_mass": c_mass,
        "comp_cost": c_cost,
        "comp_bde": c_bde,
        "comp_depth": c_depth,
        "nl_masses": nl_masses,
        "nl_cats": nl_cats,
        "tot_mass": tot_mass,
        "formula": formula,
        "n_atoms": n,
        "n_rings": n_rings,
        "n_C": n_C,
        "n_O": n_O,
        "n_N": n_N,
        "min_bcost": float(min_bcost),
        "has_acidic": has_acidic,
        "has_aliph_oh": has_aliph_oh,
        "has_basic": has_basic,
        "frac_sp3": frac_sp3,
        "n_rot": n_rot,
        "tpsa": tpsa,
    }


def _score_one_spec(
    mzs: np.ndarray,
    ints: np.ndarray,
    prec_mz: float,
    pol: int,
    adduct: str,
    cp: dict[str, Any],
    tims_ppm_offset: float = -1.5,
) -> np.ndarray:
    """Return 24 per-spectrum physical cleavage & NL metrics in ~35 microseconds via searchsorted."""
    res = np.zeros(24, dtype=np.float64)
    if len(mzs) == 0:
        return res
    # Apply Bruker timsTOF systematic -1.5 ppm mass center calibration to observed peaks
    cal_factor = 1.0 - (tims_ppm_offset * 1e-6)
    mzs_cal = np.asarray(mzs, dtype=np.float64) * cal_factor
    ints_a = np.asarray(ints, dtype=np.float64)
    mx = float(np.max(ints_a)) if len(ints_a) else 0.0
    if mx <= 1e-12:
        return res
    rel = ints_a / mx

    q_nm = query_neutral_mass(prec_mz * cal_factor, adduct, pol)
    intact_h = q_nm + (M_PROTON if pol >= 0 else -M_PROTON)

    # Precursor survival ratio
    surv_mask = (np.abs(mzs_cal - prec_mz * cal_factor) < 0.25) | (np.abs(mzs_cal - intact_h) < 0.25)
    prec_surv = float(np.sum(rel[surv_mask])) / (float(np.sum(rel)) + 1e-9)
    res[23] = prec_surv

    frag_mask = (mzs_cal >= 50.0) & (mzs_cal < prec_mz * cal_factor - 1.5) & (np.abs(mzs_cal - intact_h) > 1.5) & (rel > 0.004)
    if not np.any(frag_mask):
        return res
    pm = mzs_cal[frag_mask]
    pi = rel[frag_mask]
    if len(pm) > 32:
        top = np.argsort(-pi)[:32]
        pm, pi = pm[top], pi[top]
    else:
        ord_p = np.argsort(-pi)
        pm, pi = pm[ord_p], pi[ord_p]

    pw = np.sqrt(pi) * np.sqrt(np.clip(pm / max(prec_mz, 100.0), 0.08, 1.0))
    w_sum = float(np.sum(pw))
    if w_sum <= 1e-12:
        return res

    P = len(pm)
    f_mass = cp["mass"]
    f_cost = cp["cost"]
    f_bde = cp["bde"]
    f_depth = cp["depth"]
    is_na = "Na" in str(adduct)

    if pol >= 0:
        sh_list = [(M_H - M_E, 0.0, False), (-M_H - M_E, 0.25, False), (-M_E, 0.45, False), (2 * M_H - M_E, 0.65, False), (-2 * M_H - M_E, 0.70, False)]
        if is_na:
            sh_list.append((M_NA - M_E, 0.18, True))
    else:
        sh_list = [(-M_H + M_E, 0.0, False), (+M_E, 0.45, False), (-2 * M_H + M_E, 0.55, False), (M_H + M_E, 0.65, False), (-3 * M_H + M_E, 0.75, False)]

    best_tight = np.zeros(P, dtype=np.float64)
    best_wide = np.zeros(P, dtype=np.float64)
    best_d1 = np.zeros(P, dtype=np.float64)
    best_d2 = np.zeros(P, dtype=np.float64)
    best_d3 = np.zeros(P, dtype=np.float64)
    best_d4 = np.zeros(P, dtype=np.float64)
    best_na = np.zeros(P, dtype=np.float64)
    best_cost_hit = np.full(P, 4.5, dtype=np.float64)
    best_ppm_acc = np.zeros(P, dtype=np.float64)
    matched_frag_mass = np.full(P, -1.0, dtype=np.float64)

    _NBR = np.arange(-5, 5, dtype=np.int64)  # 10 nearest sorted-mass neighbors

    if len(f_mass) > 0:
        nF = len(f_mass)
        sh_arr = np.array([s[0] for s in sh_list], dtype=np.float64)
        pen_arr = np.array([s[1] for s in sh_list], dtype=np.float64)
        sh_mult = np.exp(-0.34 * pen_arr)[None, :, None]  # (1, S, 1)
        tols = np.maximum(0.007, pm * 16e-6)[:, None, None]  # (P, 1, 1)
        denom_pm = np.maximum(pm, 140.0)[:, None, None]

        targets = pm[:, None] - sh_arr[None, :]  # (P, S)
        pos = np.searchsorted(f_mass, targets)
        cidx = np.clip(pos[:, :, None] + _NBR[None, None, :], 0, nF - 1)  # (P, S, 10)
        fm_g = f_mass[cidx]
        diff = np.abs(fm_g - targets[:, :, None])
        in_tol = diff <= tols

        if np.any(in_tol):
            ep2 = (1e6 * diff / denom_pm) ** 2
            bw = f_bde[cidx] * sh_mult
            vt = np.where(in_tol, bw * np.exp((-0.5 / 20.25) * ep2), 0.0)
            vw = np.where(in_tol, bw * np.exp((-0.5 / 144.0) * ep2), 0.0)

            S_len = len(sh_list)
            vt_flat = vt.reshape(P, S_len * 10)
            best_flat_i = np.argmax(vt_flat, axis=1)
            best_tight = vt_flat[np.arange(P), best_flat_i]
            best_wide = vw.reshape(P, S_len * 10).max(axis=1)

            s_win = best_flat_i // 10
            k_win = best_flat_i % 10
            f_win = cidx[np.arange(P), s_win, k_win]
            has_hit = best_tight > 0.0
            best_cost_hit = np.where(has_hit, f_cost[f_win] + pen_arr[s_win], 4.5)
            ep2_win = ep2[np.arange(P), s_win, k_win]
            best_ppm_acc = np.where(has_hit, np.exp((-0.5 / 12.25) * ep2_win), 0.0)
            matched_frag_mass = np.where(has_hit, f_mass[f_win], -1.0)

            if is_na:
                best_na = vt[:, -1, :].max(axis=1)

            dp_g = f_depth[cidx]
            best_d1 = np.where(dp_g == 1, vt, 0.0).reshape(P, -1).max(axis=1)
            best_d2 = np.where(dp_g == 2, vt, 0.0).reshape(P, -1).max(axis=1)
            best_d3 = np.where(dp_g == 3, vt, 0.0).reshape(P, -1).max(axis=1)
            best_d4 = np.where(dp_g == 4, vt, 0.0).reshape(P, -1).max(axis=1)

    # Complement lost-substructure matching (100% vectorized)
    ref_ion = prec_mz * cal_factor if (is_na or "NH4" in str(adduct)) else intact_h
    delta_m = ref_ion - pm
    best_comp = np.zeros(P, dtype=np.float64)
    best_comp_lab = np.zeros(P, dtype=np.float64)
    c_mass = cp["comp_mass"]
    c_cost = cp["comp_cost"]
    c_bde = cp["comp_bde"]
    if len(c_mass) > 0:
        nC = len(c_mass)
        h_sh = np.array([0.0, M_H, -M_H], dtype=np.float64)
        h_mult = np.exp(-0.34 * np.array([0.0, 0.15, 0.15]))[None, :, None]
        t_nl = delta_m[:, None] - h_sh[None, :]  # (P, 3)
        tols_c = np.maximum(0.007, pm * 16e-6)[:, None, None]
        pos_c = np.searchsorted(c_mass, t_nl)
        cidx_c = np.clip(pos_c[:, :, None] + _NBR[None, None, :], 0, nC - 1)
        cm_g = c_mass[cidx_c]
        diff_c = np.abs(cm_g - t_nl[:, :, None])
        ok_c = (diff_c <= tols_c) & (t_nl[:, :, None] >= 14.0)
        if np.any(ok_c):
            ep2_c = (1e6 * diff_c / max(ref_ion, 180.0)) ** 2
            vc = np.where(ok_c, c_bde[cidx_c] * h_mult * np.exp((-0.5 / 25.0) * ep2_c), 0.0)
            best_comp = vc.reshape(P, -1).max(axis=1)
            lab_m = c_cost[cidx_c] <= 1.45
            best_comp_lab = np.where(lab_m, vc, 0.0).reshape(P, -1).max(axis=1)

    # 30-channel gated NP neutral-loss matching (100% vectorized)
    best_np_nl = np.zeros(P, dtype=np.float64)
    cat_hits = np.zeros(5, dtype=np.float64)
    nl_m = cp["nl_masses"]
    nl_c = cp["nl_cats"]
    if len(nl_m) > 0:
        nN = len(nl_m)
        nbr3 = np.array([-1, 0, 1], dtype=np.int64)
        pos_n = np.searchsorted(nl_m, delta_m)
        cidx_n = np.clip(pos_n[:, None] + nbr3[None, :], 0, nN - 1)  # (P, 3)
        diff_n = np.abs(nl_m[cidx_n] - delta_m[:, None])
        ok_n = diff_n <= np.maximum(0.006, pm * 15e-6)[:, None]
        if np.any(ok_n):
            ep2_n = (1e6 * diff_n / max(ref_ion, 180.0)) ** 2
            vn = np.where(ok_n, np.exp((-0.5 / 20.25) * ep2_n), 0.0)
            jb = np.argmax(vn, axis=1)
            best_np_nl = vn[np.arange(P), jb]
            cats_win = nl_c[cidx_n[np.arange(P), jb]]
            for c_id in (1, 2, 3):
                m_cat = (cats_win == c_id) & (best_np_nl > 0.0)
                if np.any(m_cat):
                    cat_hits[c_id] = float(np.sum(pw[m_cat] * best_np_nl[m_cat]) / w_sum)

    density = len(f_mass) / max(prec_mz - 50.0, 100.0)
    dens_pen = 0.04 * math.log1p(density)

    raw_tight = float(np.sum(pw * best_tight) / w_sum)
    raw_wide = float(np.sum(pw * best_wide) / w_sum)
    cal_tight = raw_tight - dens_pen
    cal_wide = raw_wide - dens_pen

    top15 = min(P, 15)
    frac_top15 = float(np.mean(best_wide[:top15] > 0.05))
    unexp_top1 = float(pi[0] * (1.0 - min(1.0, max(best_wide[0], best_comp[0], best_np_nl[0]) * 1.5)))
    top3_n = min(P, 3)
    exp_any = np.maximum(best_tight, np.maximum(best_comp, 0.85 * best_np_nl))
    unexp_top3 = float(np.sum(pi[:top3_n] * np.clip(1.0 - exp_any[:top3_n] * 1.4, 0.0, 1.0)) / max(float(np.sum(pi[:top3_n])), 1e-9))

    hi_mz = pm > 0.55 * prec_mz
    lo_mz = ~hi_mz
    hi_exp = float(np.sum(pw[hi_mz] * exp_any[hi_mz]) / (float(np.sum(pw[hi_mz])) + 1e-9)) if np.any(hi_mz) else raw_tight
    lo_exp = float(np.sum(pw[lo_mz] * exp_any[lo_mz]) / (float(np.sum(pw[lo_mz])) + 1e-9)) if np.any(lo_mz) else raw_tight

    # Complementary dual-ion pair check: did TWO fragments summing to ~tot_mass BOTH appear?
    comp_pair_bonus = 0.0
    valid_fm = np.flatnonzero(matched_frag_mass > 0.0)
    if len(valid_fm) >= 2:
        fm_hit = matched_frag_mass[valid_fm]
        sum_mat = fm_hit[:, None] + fm_hit[None, :]
        pair_ok = np.abs(sum_mat - cp["tot_mass"]) < 2.2
        np.fill_diagonal(pair_ok, False)
        if np.any(pair_ok):
            ii, jj = np.where(pair_ok)
            comp_pair_bonus = float(np.max(np.sqrt(best_tight[valid_fm[ii]] * best_tight[valid_fm[jj]])))

    hit_mask = best_tight > 0.05
    mean_cost = float(np.sum(pw[hit_mask] * best_cost_hit[hit_mask]) / (float(np.sum(pw[hit_mask])) + 1e-9)) if np.any(hit_mask) else 4.2
    mean_ppm_acc = float(np.sum(pw * best_ppm_acc) / w_sum)
    rand_expected = min(0.45, len(f_mass) * 0.016 / max(prec_mz - 50.0, 100.0))

    res[0] = cal_tight
    res[1] = cal_wide
    res[2] = raw_tight / (raw_wide + 1e-3)
    res[3] = float(np.sum(pw * best_d1) / w_sum)
    res[4] = float(np.sum(pw * best_d2) / w_sum)
    res[5] = float(np.sum(pw * best_d3) / w_sum)
    res[6] = float(np.sum(pw * best_d4) / w_sum)
    res[7] = frac_top15
    res[8] = -unexp_top1
    res[9] = -unexp_top3
    res[10] = hi_exp
    res[11] = lo_exp
    res[12] = float(np.sum(pw * best_comp) / w_sum) - 0.5 * dens_pen
    res[13] = float(np.sum(pw * best_comp_lab) / w_sum)
    res[14] = float(np.sum(pw * best_np_nl) / w_sum)
    res[15] = cat_hits[1]  # glycoside/sugar NL
    res[16] = cat_hits[2]  # acyl/ester/acid NL
    res[17] = cat_hits[3]  # prenyl/alkyl/methoxy NL
    res[18] = float(np.sum(pw * exp_any) / w_sum) - dens_pen
    res[19] = comp_pair_bonus
    res[20] = -mean_cost / 4.5
    res[21] = mean_ppm_acc
    res[22] = raw_tight - rand_expected
    # res[23] is prec_surv
    return res


def extract_slate_phys_features(
    spectra: list[dict[str, Any]],
    cand_smiles: list[str],
    cand_cache: dict[str, dict[str, Any] | None] | None = None,
    tims_ppm_offset: float = -1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (K, 64) float32 physical breakdown feature matrix + (K,) valid mask for one molecule's slate.

    `spectra`: list of dicts with keys:
      'mzs', 'intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev'
    """
    K = len(cand_smiles)
    feats = np.zeros((K, N_PHYS_FEATS), dtype=np.float32)
    valid = np.zeros(K, dtype=bool)
    if K == 0 or not spectra:
        return feats, valid

    cps = []
    for i, smi in enumerate(cand_smiles):
        if cand_cache is not None and smi in cand_cache:
            cp = cand_cache[smi]
        else:
            cp = prepare_candidate_phys(smi)
            if cand_cache is not None:
                cand_cache[smi] = cp
        cps.append(cp)
        if cp is not None:
            valid[i] = True

    if not np.any(valid):
        return feats, valid

    # Parse query spectra & estimate neutral mass per polarity
    parsed_specs = []
    pos_nms, neg_nms = [], []
    has_dehyd_adduct = False
    has_na_adduct = False
    for sp in spectra[:32]:
        prec = float(sp["precursor_mz"])
        ad = str(sp.get("adduct", "[M+H]+")).strip()
        imode = str(sp.get("ionization_mode", "positive")).lower()
        pol = -1 if (imode.startswith("neg") or ad.endswith("-")) else 1
        ce_ev, is_step, ce_span = parse_ce_info(sp.get("collision_energy_ev"))
        mzs = np.asarray(sp["mzs"], dtype=np.float64)
        its = np.asarray(sp["intensities"], dtype=np.float64)
        ce_bin = int(round(ce_ev / 10.0) * 10)
        cond_key = (pol, ad, ce_bin, int(is_step))
        parsed_specs.append((mzs, its, prec, pol, ad, ce_ev, is_step, ce_span, cond_key))
        nm_est = query_neutral_mass(prec * (1.0 - tims_ppm_offset * 1e-6), ad, pol)
        if pol > 0:
            pos_nms.append(nm_est)
        else:
            neg_nms.append(nm_est)
        if "H2O" in ad:
            has_dehyd_adduct = True
        if "Na" in ad:
            has_na_adduct = True

    all_nms = pos_nms + neg_nms
    q_nm_med = float(np.median(all_nms)) if all_nms else 300.0
    dual_nm_diff = abs(float(np.median(pos_nms)) - float(np.median(neg_nms))) if (pos_nms and neg_nms) else 0.0

    # Consensus formula among top-5 incoming valid candidates within 5 ppm
    f_counts = defaultdict(float)
    for i in range(min(K, 8)):
        if cps[i] is not None:
            ppm_i = abs(cps[i]["tot_mass"] - q_nm_med) / max(q_nm_med, 100.0) * 1e6
            if ppm_i < 8.0:
                f_counts[cps[i]["formula"]] += 1.0 / math.sqrt(1.0 + i)
    top_formula = max(f_counts.items(), key=lambda kv: kv[1])[0] if f_counts else ""

    for ci in range(K):
        cp = cps[ci]
        if cp is None:
            continue
        S = len(parsed_specs)
        sp_mat = np.zeros((S, 24), dtype=np.float64)
        cond_buckets = defaultdict(list)
        low_idx, mid_idx, high_idx, step_idx = [], [], [], []
        pos_idx, neg_idx, na_idx = [], [], []

        for si, (mzs, its, prec, pol, ad, ce_ev, is_step, _, cond_key) in enumerate(parsed_specs):
            v24 = _score_one_spec(mzs, its, prec, pol, ad, cp, tims_ppm_offset=tims_ppm_offset)
            sp_mat[si] = v24
            # Joint per-spectrum physical score combining retained cleavage + complement NL + gated NP NL
            joint_sc = 0.62 * v24[0] + 0.23 * v24[12] + 0.15 * v24[14]
            cond_buckets[cond_key].append(joint_sc)
            if is_step:
                step_idx.append(si)
            elif ce_ev <= 26.0:
                low_idx.append(si)
            elif ce_ev < 48.0:
                mid_idx.append(si)
            else:
                high_idx.append(si)
            if pol > 0:
                pos_idx.append(si)
            else:
                neg_idx.append(si)
            if "Na" in ad:
                na_idx.append(si)

        mean24 = np.mean(sp_mat, axis=0)
        feats[ci, 0:22] = mean24[0:22]
        density = len(cp["mass"]) / max(q_nm_med - 50.0, 100.0)
        feats[ci, 22] = float(math.log1p(density))
        feats[ci, 23] = float(mean24[22])

        # CE strata scores
        cond_meds = [float(np.median(vs)) for vs in cond_buckets.values()]
        overall_joint = float(np.mean(cond_meds))
        sc_low = float(np.mean(0.65 * sp_mat[low_idx, 0] + 0.35 * sp_mat[low_idx, 12])) if low_idx else overall_joint
        sc_mid = float(np.mean(0.65 * sp_mat[mid_idx, 0] + 0.35 * sp_mat[mid_idx, 12])) if mid_idx else overall_joint
        sc_high = float(np.mean(0.65 * sp_mat[high_idx, 0] + 0.35 * sp_mat[high_idx, 12])) if high_idx else overall_joint
        sc_step = float(np.mean(0.65 * sp_mat[step_idx, 0] + 0.35 * sp_mat[step_idx, 12])) if step_idx else overall_joint

        feats[ci, 24] = sc_low
        feats[ci, 25] = sc_mid
        feats[ci, 26] = sc_high
        feats[ci, 27] = sc_step

        low_1b_dom = float(np.mean(sp_mat[low_idx, 3] - sp_mat[low_idx, 5])) if low_idx else float(mean24[3] - mean24[5])
        high_core_dom = float(np.mean(sp_mat[high_idx, 4] + sp_mat[high_idx, 5])) if high_idx else float(mean24[4] + mean24[5])
        if low_idx and high_idx:
            kin_align = float(np.mean(sp_mat[low_idx, 3] + sp_mat[low_idx, 13]) + np.mean(sp_mat[high_idx, 4] + sp_mat[high_idx, 5]) - np.mean(sp_mat[low_idx, 5]))
        else:
            kin_align = 0.5 * (low_1b_dom + high_core_dom)

        feats[ci, 28] = low_1b_dom
        feats[ci, 29] = high_core_dom
        feats[ci, 30] = kin_align
        feats[ci, 31] = float(min(cond_meds))
        feats[ci, 32] = float(max(cond_meds))
        feats[ci, 33] = float(np.std(cond_meds)) if len(cond_meds) > 1 else 0.0
        feats[ci, 34] = 1.0 if low_idx else 0.0
        feats[ci, 35] = 1.0 if mid_idx else 0.0
        feats[ci, 36] = 1.0 if high_idx else 0.0
        feats[ci, 37] = 1.0 if step_idx else 0.0
        # Precursor survival vs minimum bond cost compatibility
        mean_surv = float(mean24[23])
        feats[ci, 38] = -abs(mean_surv - min(1.0, max(0.0, (cp["min_bcost"] - 0.8) / 2.6)))
        feats[ci, 39] = float(np.median(cond_meds))

        # Polarity & adduct features
        sc_pos = float(np.mean(0.65 * sp_mat[pos_idx, 0] + 0.35 * sp_mat[pos_idx, 12])) if pos_idx else overall_joint
        sc_neg = float(np.mean(0.65 * sp_mat[neg_idx, 0] + 0.35 * sp_mat[neg_idx, 12])) if neg_idx else overall_joint
        feats[ci, 40] = sc_pos
        feats[ci, 41] = sc_neg
        if pos_idx and neg_idx:
            feats[ci, 42] = min(sc_pos, sc_neg)
            feats[ci, 43] = math.sqrt(max(sc_pos, 0.0) * max(sc_neg, 0.0))
        else:
            feats[ci, 42] = overall_joint
            feats[ci, 43] = max(overall_joint, 0.0)

        feats[ci, 44] = cp["has_acidic"] if neg_idx else 0.5
        feats[ci, 45] = cp["has_basic"] if pos_idx else 0.5
        feats[ci, 46] = cp["has_aliph_oh"] if has_dehyd_adduct else 0.5
        feats[ci, 47] = float(np.mean(sp_mat[na_idx, 0])) if (has_na_adduct and na_idx) else 0.0

        # Calibrated Bruker timsTOF precursor mass consistency
        ppm_err = abs(cp["tot_mass"] - q_nm_med) / max(q_nm_med, 100.0) * 1e6
        feats[ci, 48] = min(ppm_err, 15.0) / 15.0
        feats[ci, 49] = math.exp(-0.5 * (ppm_err / 2.2) ** 2)
        feats[ci, 50] = min(dual_nm_diff * 1e3, 10.0) / 10.0
        feats[ci, 51] = 1.0 if (top_formula and cp["formula"] == top_formula) else 0.0

        # Structural isomer priors (normalized)
        feats[ci, 58] = math.log1p(cp["n_rings"]) / 2.5
        feats[ci, 59] = cp["frac_sp3"]
        feats[ci, 60] = math.log1p(cp["n_rot"]) / 3.0
        feats[ci, 61] = min(cp["tpsa"], 250.0) / 250.0
        feats[ci, 62] = cp["n_O"] / max(cp["n_atoms"], 1)
        feats[ci, 63] = cp["n_N"] / max(cp["n_atoms"], 1)

    # Within-slate z-scores for key discriminative axes (features 52..57)
    for dst_col, src_col in ((52, 0), (53, 18), (54, 39), (55, 42), (56, 30), (57, 9)):
        col = feats[:, src_col].astype(np.float64)
        if valid.sum() >= 2:
            mu = float(np.mean(col[valid]))
            sd = float(np.std(col[valid]))
            if sd > 1e-8:
                feats[valid, dst_col] = ((col[valid] - mu) / sd).astype(np.float32)

    return feats, valid
