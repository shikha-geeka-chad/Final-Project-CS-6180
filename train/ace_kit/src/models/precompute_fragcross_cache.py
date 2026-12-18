#!/usr/bin/env python3
"""Precompute compact pure-2D molecular graph CSR + top-64 intensity-sorted peak cache for Ace-FragCross-GNN.

Reuses canonical `/workspace/casmi26/data/msalign_cache/` (`mol_index.parquet`, `spec_meta.npz`, `decoy_index.npz`)
and raw packed spectra (`/workspace/casmi26/data/packed_spectra/` + `extlib_mega_10226_all/`).

Outputs (~1.4 GB total, mmap-shared across all 5 fold workers):
  `/workspace/casmi26/data/fragcross_cache/`:
    - `node_offsets.npy`, `edge_offsets.npy`, `node_cat.npy`, `node_cont.npy`,
      `edge_src.npy`, `edge_dst.npy`, `edge_cat.npy`  (849,064 unique molecules, ZERO fingerprints!)
    - `spec_peak_mz64.npy`, `spec_peak_int64.npy`     (1,753,787 diverse all-polarity spectra, top-64 intense peaks)
    - `cache_meta.json`
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/workspace/casmi26")
MSALIGN_CACHE = ROOT / "data" / "msalign_cache"
PACKED_DIR = ROOT / "data" / "packed_spectra"
EXTLIB_DIR = PACKED_DIR / "extlib_mega_10226_all"
OUT_DIR = ROOT / "data" / "fragcross_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "submit"))
from ace_fragcross_ext import MAX_PEAKS, _featurize_chunk_worker


def stage1_build_mol_graph_csr(n_workers: int = 64) -> dict[str, int]:
    done_files = [
        "node_offsets.npy", "edge_offsets.npy", "node_cat.npy",
        "node_cont.npy", "edge_src.npy", "edge_dst.npy", "edge_cat.npy",
    ]
    if all((OUT_DIR / f).exists() for f in done_files):
        no = np.load(OUT_DIR / "node_offsets.npy", mmap_mode="r")
        eo = np.load(OUT_DIR / "edge_offsets.npy", mmap_mode="r")
        print(f"[stage1] Graph CSR already exists: {len(no)-1:,} mols, {int(no[-1]):,} nodes, {int(eo[-1]):,} dir edges.", flush=True)
        return {"n_mols": int(len(no) - 1), "n_nodes": int(no[-1]), "n_edges": int(eo[-1])}

    t0 = time.time()
    mol_df = pl.read_parquet(MSALIGN_CACHE / "mol_index.parquet", columns=["uid", "canon_smiles"])
    smis = mol_df["canon_smiles"].to_list()
    n = len(smis)
    print(f"[stage1] Featurizing {n:,} unique 2D molecular graphs (ZERO fingerprints, BRICS+Gasteiger) on {n_workers} CPUs...", flush=True)

    n_chunks = n_workers * 8
    bounds = [int(round(i * n / n_chunks)) for i in range(n_chunks + 1)]
    chunks = [smis[bounds[i] : bounds[i + 1]] for i in range(n_chunks) if bounds[i] < bounds[i + 1]]

    n_cnt_l, e_cnt_l = [], []
    nc_l, nx_l, es_l, ed_l, ec_l = [], [], [], [], []
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(_featurize_chunk_worker, chunks, chunksize=1):
            n_cnt, e_cnt, nc, nx, es, ed, ec = res
            n_cnt_l.append(n_cnt)
            e_cnt_l.append(e_cnt)
            nc_l.append(nc)
            nx_l.append(nx)
            es_l.append(es)
            ed_l.append(ed)
            ec_l.append(ec)
            done += len(n_cnt)
            if done % 100000 < len(n_cnt) or done == n:
                print(f"  [graphs] {done:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)

    n_cnt_all = np.concatenate(n_cnt_l, axis=0)
    e_cnt_all = np.concatenate(e_cnt_l, axis=0)
    node_offsets = np.zeros(n + 1, dtype=np.int32)
    edge_offsets = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(n_cnt_all, out=node_offsets[1:])
    np.cumsum(e_cnt_all, out=edge_offsets[1:])

    node_cat = np.concatenate(nc_l, axis=0)
    node_cont = np.concatenate(nx_l, axis=0)
    edge_src = np.concatenate(es_l, axis=0)
    edge_dst = np.concatenate(ed_l, axis=0)
    edge_cat = np.concatenate(ec_l, axis=0)

    assert len(node_offsets) == n + 1
    assert int(node_offsets[-1]) == len(node_cat) == len(node_cont)
    assert int(edge_offsets[-1]) == len(edge_src) == len(edge_dst) == len(edge_cat)

    np.save(OUT_DIR / "node_offsets.npy", node_offsets)
    np.save(OUT_DIR / "edge_offsets.npy", edge_offsets)
    np.save(OUT_DIR / "node_cat.npy", node_cat)
    np.save(OUT_DIR / "node_cont.npy", node_cont)
    np.save(OUT_DIR / "edge_src.npy", edge_src)
    np.save(OUT_DIR / "edge_dst.npy", edge_dst)
    np.save(OUT_DIR / "edge_cat.npy", edge_cat)

    tot_mb = sum((OUT_DIR / f).stat().st_size for f in done_files) / (1024.0 * 1024.0)
    print(
        f"[stage1] Saved graph CSR ({tot_mb:.1f} MB): {n:,} mols, {len(node_cat):,} nodes "
        f"(mean={len(node_cat)/n:.1f}), {len(edge_src):,} dir edges ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {"n_mols": n, "n_nodes": int(len(node_cat)), "n_edges": int(len(edge_src))}


def _pack_peak_chunk(args: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    mz_raw, it_raw, pmz = args
    bs, seq_l = mz_raw.shape
    out_mz = np.zeros((bs, MAX_PEAKS), dtype=np.float32)
    out_it = np.zeros((bs, MAX_PEAKS), dtype=np.float16)
    for i in range(bs):
        mz = mz_raw[i]
        it = it_raw[i]
        hi = float(pmz[i]) + 2.5 if (np.isfinite(pmz[i]) and pmz[i] > 0.0) else 3000.0
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (mz <= hi) & (it > 0.0)
        vmz = mz[ok]
        vit = it[ok]
        nv = len(vmz)
        if nv == 0:
            continue
        if nv > MAX_PEAKS:
            sel = np.argpartition(-vit, MAX_PEAKS)[:MAX_PEAKS]
            vmz = vmz[sel]
            vit = vit[sel]
        o = np.argsort(-vit, kind="mergesort")
        vmz = vmz[o]
        vit = vit[o]
        mx = float(vit[0])
        if mx > 0.0:
            vit = vit / mx
        k = min(len(vmz), MAX_PEAKS)
        out_mz[i, :k] = np.clip(vmz[:k], 0.0, 65000.0).astype(np.float32)
        out_it[i, :k] = np.clip(vit[:k], 0.0, 1.0).astype(np.float16)
    return out_mz, out_it


def stage2_build_top64_peaks(n_workers: int = 32) -> dict[str, int]:
    mz_p = OUT_DIR / "spec_peak_mz64.npy"
    it_p = OUT_DIR / "spec_peak_int64.npy"
    if mz_p.exists() and it_p.exists():
        m = np.load(mz_p, mmap_mode="r")
        print(f"[stage2] Top-64 peak cache already exists: {m.shape}", flush=True)
        return {"n_spectra": int(m.shape[0])}

    t0 = time.time()
    meta = np.load(MSALIGN_CACHE / "spec_meta.npz")
    src_flags = meta["src_flags"]
    orig_rows = meta["orig_rows"]
    prec_mz = meta["prec_mz"].astype(np.float32)
    n_spec = len(orig_rows)
    print(f"[stage2] Packing top-{MAX_PEAKS} intensity-sorted peaks for {n_spec:,} all-polarity spectra...", flush=True)

    tr_mz = np.load(PACKED_DIR / "peak_mz.npy", mmap_mode="r")
    tr_it = np.load(PACKED_DIR / "peak_int.npy", mmap_mode="r")
    ex_mz = np.load(EXTLIB_DIR / "peak_mz.npy", mmap_mode="r")
    ex_it = np.load(EXTLIB_DIR / "peak_int.npy", mmap_mode="r")

    out_mz = np.zeros((n_spec, MAX_PEAKS), dtype=np.float32)
    out_it = np.zeros((n_spec, MAX_PEAKS), dtype=np.float16)

    # Process in large slabs across workers to keep RAM low & CPU saturated
    slab = 100000
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        for s0 in range(0, n_spec, slab):
            s1 = min(n_spec, s0 + slab)
            sf = src_flags[s0:s1]
            rw = orig_rows[s0:s1]
            pm = prec_mz[s0:s1]

            # Build dense (s1-s0, 128) float32 slab
            b = s1 - s0
            bmz = np.zeros((b, 128), dtype=np.float32)
            bit = np.zeros((b, 128), dtype=np.float32)
            m0 = sf == 0
            if m0.any():
                bmz[m0] = tr_mz[rw[m0]]
                bit[m0] = tr_it[rw[m0]]
            m1 = sf == 1
            if m1.any():
                bmz[m1, :64] = ex_mz[rw[m1]]
                bit[m1, :64] = ex_it[rw[m1]]

            sub_n = n_workers * 2
            bounds = [int(round(i * b / sub_n)) for i in range(sub_n + 1)]
            tasks = [
                (bmz[bounds[i] : bounds[i + 1]], bit[bounds[i] : bounds[i + 1]], pm[bounds[i] : bounds[i + 1]])
                for i in range(sub_n)
                if bounds[i] < bounds[i + 1]
            ]
            res = list(ex.map(_pack_peak_chunk, tasks))
            out_mz[s0:s1] = np.concatenate([r[0] for r in res], axis=0)
            out_it[s0:s1] = np.concatenate([r[1] for r in res], axis=0)
            print(f"  [peaks] {s1:,}/{n_spec:,} ({time.time()-t0:.1f}s)", flush=True)

    np.save(mz_p, out_mz)
    np.save(it_p, out_it)
    tot_mb = (mz_p.stat().st_size + it_p.stat().st_size) / (1024.0 * 1024.0)
    print(f"[stage2] Saved top-64 peak cache ({tot_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return {"n_spectra": n_spec}


def main() -> None:
    t0 = time.time()
    g_info = stage1_build_mol_graph_csr(n_workers=64)
    p_info = stage2_build_top64_peaks(n_workers=32)
    meta = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "graphs": g_info,
        "peaks": p_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "cache_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] Precomputation complete in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
