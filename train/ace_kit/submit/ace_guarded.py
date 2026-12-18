"""A single optional promotion on an existing ranked list. Shared by replay and notebook."""
import numpy as np


def pack_spectra(df):
    spectra = {}
    for r in df.itertuples(index=False):
        ce = np.asarray(r.collision_energy_ev, dtype=float).reshape(-1)
        ce = ce[np.isfinite(ce)]
        spectra.setdefault(str(r.molecule_id), []).append(dict(
            mzs=r.ms2_mzs, ints=r.ms2_normalized_intensities,
            prec_mz=float(r.precursor_mz), adduct=r.adduct, instrument=r.instrument_type,
            polarity=int(str(r.ionization_mode).lower().startswith("pos")),
            ce_ev=float(ce.mean()) if len(ce) else -1.0, ce_merged=int(len(ce) > 1),
        ))
    return spectra


def z(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / max(float(x.std()), 1e-8)


def graph_harvest_order(harvest_scores, graph_scores):
    """Reorder a mass-adjusted PubChem shortlist, without changing membership."""
    raw = np.asarray(harvest_scores, dtype=float)
    graph = np.asarray(graph_scores, dtype=float)
    if raw.ndim != 1 or graph.shape != raw.shape:
        raise ValueError("Misaligned retrieval and graph predictions")
    if len(raw) < 2 or not (np.isfinite(raw).all() and np.isfinite(graph).all()):
        return np.arange(len(raw))
    return np.argsort(-(z(raw) + 0.5 * z(graph)), kind="stable")


def graph_challenge(anchor, candidates, harvest, graph, library_max):
    """Compare incumbent and proposed winner inside the very same scored set."""
    if (not anchor or not all(anchor) or len(candidates) < 2 or anchor[0] not in candidates
            or not np.isfinite(library_max) or library_max >= .8):
        return list(anchor)
    if len(harvest) != len(candidates) or len(graph) != len(candidates):
        raise ValueError("Misaligned graph challenge")
    if not np.isfinite(harvest).all() or not np.isfinite(graph).all():
        return list(anchor)
    order = graph_harvest_order(harvest, graph)
    old = candidates.index(anchor[0])
    j, second = order[:2]
    key = candidates[j]
    scores = z(harvest) + .5 * z(graph)
    if (not key or key == anchor[0] or j != np.argmax(graph)
            or scores[j] - scores[second] < .5 or z(graph)[j] - z(graph)[old] < 1.):
        return list(anchor)
    return [key, *[k for k in anchor if k != key]][:25]


def graph_bridge(anchor, candidates, harvest, graph, library_max, popularity=None):
    """Fuse evidence only in slots where the two rankings can be compared."""
    anchor = list(anchor)
    if (not anchor or not all(anchor) or len(set(anchor)) != len(anchor)
            or not np.isfinite(library_max) or library_max >= .8 or len(candidates) < 3):
        return anchor
    if len(harvest) != len(candidates) or len(graph) != len(candidates):
        raise ValueError("Misaligned graph bridge")
    if not np.isfinite(harvest).all() or not np.isfinite(graph).all():
        return anchor
    h, g = z(harvest), z(graph)
    evidence = .55 * h + g
    # Do not compare multiple tautomer representations as independent votes.
    idx = {}
    for j, key in enumerate(candidates):
        if key:
            idx.setdefault(key, j)
    if popularity is not None:
        if len(popularity) != len(candidates):
            raise ValueError("Misaligned publication priors")
        # Abstain outside the modeled set and when the anchor has strong
        # independent bibliographic support. A fragment match alone can
        # favor a less plausible isomer of a well-documented compound.
        if anchor[0] not in idx:
            return anchor
        prior = popularity[idx[anchor[0]]]
        if not np.isfinite(prior) or prior >= 10.:
            return anchor
    slots = [i for i, key in enumerate(anchor) if key in idx]
    if len(slots) < 2:
        return graph_challenge(anchor, candidates, harvest, graph, library_max)
    scores = [evidence[idx[anchor[i]]] - 1.1 * np.log1p(i) for i in slots]
    order = np.argsort(-np.asarray(scores), kind="stable")
    # Top-one is higher stakes than tail ordering. Require a clear graph
    # preference, with support from the fingerprint channel.
    if slots[0] == 0 and order[0] != 0:
        win = idx[anchor[slots[order[0]]]]
        if (g[win] - g[idx[anchor[0]]] < .8 or h[win] < 0
                or scores[order[0]] - scores[0] < .30):
            order = np.r_[0, order[order != 0]]
    out = anchor.copy()
    for i, j in zip(slots, order):
        out[i] = anchor[slots[j]]
    promoted = graph_challenge(anchor, candidates, harvest, graph, library_max)
    if promoted[0] != anchor[0] and promoted[0] not in anchor:
        return [promoted[0], *out[:24]]
    return out


def rescue_second(anchor_keys, challenger, scores, library_max):
    """Risk-limited novel candidate insertion. Never displace an existing winner."""
    if (not anchor_keys or not challenger or challenger in anchor_keys
            or not all(anchor_keys) or len(scores) < 2
            or not np.isfinite([library_max, *scores[:2]]).all()
            or library_max >= .80 or scores[0] - scores[1] < .5):
        return list(anchor_keys)
    return [anchor_keys[0], challenger, *anchor_keys[1:24]]


def fp_votes(raw, mass):
    """Use identical candidate normalization at validation and deployment."""
    out = []
    for family, weight in (("spec2fp", .65), ("ultrams", .50), ("dreams", .65)):
        b = z(raw[family + "_bz"])
        c = z(raw[family + "_cos"])
        out.append(b if mass > 550 else weight * b + (1 - weight) * c)
    return np.stack(out)


def guarded_order(formulas, raw, mass, library_max, lock_first=False):
    """Require agreement on the same structure, not just a vote against rank 1."""
    order = list(range(len(formulas)))
    if (len(order) < 3 or not np.isfinite([mass, library_max]).all()
            or library_max >= .80 or mass <= 0):
        return order
    fp = fp_votes(raw, mass)
    graph = np.asarray(raw["fc2"], dtype=float)
    if fp.shape != (3, len(order)) or graph.shape != (len(order),):
        raise ValueError("Misaligned candidate features")
    if not np.isfinite(fp).all() or not np.isfinite(graph).all():
        return order
    i = int(lock_first)
    j = int(graph.argmax())
    if (j <= i or j >= 5 or not isinstance(formulas[i], str) or not formulas[i]
            or not isinstance(formulas[j], str) or formulas[j] != formulas[i]):
        return order
    gaps = fp[:, j] - fp[:, i]
    if (np.count_nonzero(fp.argmax(axis=1) == j) < 2 or gaps.min() <= 0
            or gaps.mean() < .50 or graph[j] - np.partition(graph, -2)[-2] < 1.0):
        return order
    order.insert(i, order.pop(j))
    return order
