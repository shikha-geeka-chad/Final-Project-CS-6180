"""Freeze NP-balanced rows and synthetic same-formula PubChem negatives."""
from __future__ import annotations
import hashlib, json, pickle
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "experiments/class2_spectrum_structure_multitask_v1"
DATA = ROOT / "data/train.parquet"
V3DATA = ROOT / "experiments/spectrum_smiles_group_supervision_v3"
V2 = ROOT / "experiments/class2_dual_encoder_pubchem_v2"
V3 = ROOT / "experiments/class2_dual_encoder_pubchem_v3"
OLD = ROOT / "experiments/class2_spectrum_structure_hard_negative_pubchem_v1"
SEED = 20261109
NP_LIBS = {"riken", "gnps", "msdial", "massbank", "enveda-np-examples"}

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def main():
    HERE.mkdir(parents=True, exist_ok=True)
    labels=np.load(BASE/"structure_labels.npz",allow_pickle=False)
    keys=labels["metric_key"].astype("U14")
    row_sid=np.load(BASE/"row_structure_index.npy",mmap_mode="r")
    train_rows=np.load(V3DATA/"train_indices.npy",mmap_mode="r").astype(np.int64)
    train_mask=np.zeros(len(row_sid),dtype=bool); train_mask[train_rows]=True
    fit_sids=np.unique(np.asarray(row_sid[train_rows],dtype=np.int32))
    fit_key_set=set(keys[fit_sids].tolist())
    reserved=set(np.load(OLD/"reserved_identity_keys.npy").astype("U14").tolist())
    if fit_key_set & reserved: raise ValueError("reserved identities appear in fitting split")
    coco=pickle.load(open(ROOT/"data/catalogs/coconut-casmi26-candidates/coco_meta.pkl","rb"))
    coco_keys=set(map(str,coco["keys"]))

    # Source labels are read in bounded Arrow batches in the same row order as
    # the frozen preprocessing arrays; no full training Parquet is materialized.
    lib_by_sid=[set() for _ in keys]
    parquet=pq.ParquetFile(DATA); offset=0
    for batch in parquet.iter_batches(columns=["ingest_lib"],batch_size=200_000):
        libs=batch.column(0).to_pylist()
        sid=np.asarray(row_sid[offset:offset+len(libs)],dtype=np.int32)
        for s,lib in zip(sid,libs):
            if lib: lib_by_sid[int(s)].add(str(lib).strip().lower())
        offset += len(libs)
    if offset != len(row_sid): raise ValueError(f"Parquet/array row mismatch: {offset} != {len(row_sid)}")

    fit_np_sids=[]
    for s in fit_sids:
        k=str(keys[int(s)])
        if k in reserved: continue
        if (lib_by_sid[int(s)] & NP_LIBS) or k in coco_keys:
            fit_np_sids.append(int(s))
    fit_np_sids=np.asarray(fit_np_sids,dtype=np.int32)
    np_sid_mask=np.zeros(len(keys),dtype=bool); np_sid_mask[fit_np_sids]=True

    np_rows=[]; anchor_candidates=[]; row_lib_counts={}
    offset=0
    for batch in parquet.iter_batches(columns=["ingest_lib"],batch_size=200_000):
        libs=batch.column(0).to_pylist(); end=offset+len(libs)
        keep=train_mask[offset:end]
        sid=np.asarray(row_sid[offset:end],dtype=np.int32)
        ids=np.arange(offset,end,dtype=np.int64)
        take_np=keep & np_sid_mask[sid]
        np_rows.extend(ids[take_np].tolist())
        take_anchor=keep & ~np_sid_mask[sid]
        for j,lib in enumerate(libs):
            if lib:
                name=str(lib).strip().lower()
                row_lib_counts[name]=row_lib_counts.get(name,0)+int(keep[j])
                if name=="enveda-180" and take_anchor[j]: anchor_candidates.append(int(ids[j]))
        offset=end
    np_rows=np.asarray(np_rows,dtype=np.int64)
    anchor_candidates=np.asarray(anchor_candidates,dtype=np.int64)
    if not len(np_rows): raise ValueError("NP fitting row set is empty")
    # Anchor rows are sampled without replacement to make them exactly 20% of
    # the final schedule by row count. Every selected row is visited once.
    anchor_n=min(len(anchor_candidates),int(round(len(np_rows)*0.25)))
    rng=np.random.default_rng(SEED)
    anchor_rows=np.sort(rng.choice(anchor_candidates,size=anchor_n,replace=False)) if anchor_n else np.empty(0,np.int64)
    schedule=np.concatenate([np_rows,anchor_rows])
    if len(np.unique(schedule)) != len(schedule): raise ValueError("duplicate row in frozen schedule")

    # Keep only the V3 top same-formula negatives that are outside COCONUT.
    # V3's source-1 slots were verified against RDKit formulae/mass windows.
    neg_keys=np.load(V3/"v3_hard_negative_metric_keys.npy",mmap_mode="r")
    neg_source=np.load(V3/"v3_hard_negative_source.npy",mmap_mode="r")
    graph_keys=np.load(V2/"v2_training_graph_metric_keys.npy",mmap_mode="r")
    graph_ids=np.full((len(keys),6),-1,dtype=np.int32)
    valid=np.zeros((len(keys),6),dtype=bool)
    support_hist=np.zeros(7,dtype=np.int64)
    key_to_sid={str(k):i for i,k in enumerate(keys)}
    for s in fit_np_sids:
        candidates=[]
        for j in range(neg_keys.shape[1]):
            raw=neg_keys[s,j]
            if neg_source[s,j] != 1 or not raw: continue
            k=raw.decode("ascii") if isinstance(raw,bytes) else str(raw)
            if k in coco_keys or k == str(keys[s]) or k in reserved: continue
            candidates.append(k)
        candidates=list(dict.fromkeys(candidates))[:6]
        support_hist[min(len(candidates),6)] += 1
        for j,k in enumerate(candidates):
            ix=int(np.searchsorted(graph_keys,np.asarray(k,dtype="S14")))
            if ix >= len(graph_keys) or graph_keys[ix] != np.asarray(k,dtype="S14"):
                raise ValueError(f"negative graph cache entry missing: {k}")
            graph_ids[s,j]=ix; valid[s,j]=True

    np.save(HERE/"np_fit_structure_indices.npy",fit_np_sids)
    np.save(HERE/"np_balanced_training_rows.npy",schedule)
    np.save(HERE/"synthetic_non_coconut_negative_graph_ids.npy",graph_ids)
    np.save(HERE/"synthetic_negative_valid_mask.npy",valid)
    np.save(HERE/"fit_np_identity_keys.npy",keys[fit_np_sids])
    # Exact row membership makes the training selection auditable.
    pd = __import__("pandas")
    pd.DataFrame({"row_index":np_rows,"role":"np"}).to_parquet(HERE/"np_rows.parquet",index=False)
    pd.DataFrame({"row_index":anchor_rows,"role":"enveda180_anchor"}).to_parquet(HERE/"anchor_rows.parquet",index=False)
    report={
        "experiment":"class2_dual_encoder_v4_np_balanced",
        "data_sha256":sha(DATA),"v3_checkpoint_sha256":sha(V3/"selected.pt"),
        "v3_negative_manifest_sha256":sha(V3/"negative_mining_manifest.json"),
        "split_sha256":sha(V3DATA/"split_freeze.json"),
        "reserved_keys_sha256":sha(OLD/"reserved_identity_keys.npy"),
        "reserved_key_count":len(reserved),"reserved_identity_fit_overlap":0,
        "fit_identity_count":len(fit_np_sids),
        "np_identity_definition":"fit identities with a row from riken, gnps, msdial, massbank, or enveda-np-examples, or present in the attached COCONUT catalog; all 8,040 reserved keys excluded",
        "np_library_identity_counts":{lib:int(sum(lib in lib_by_sid[int(s)] for s in fit_np_sids)) for lib in sorted(NP_LIBS)},
        "coconut_fit_identity_count":int(sum(str(keys[s]) in coco_keys for s in fit_np_sids)),
        "np_spectrum_rows":len(np_rows),"enveda180_anchor_candidate_rows":len(anchor_candidates),
        "enveda180_anchor_selected_rows":len(anchor_rows),"schedule_rows":len(schedule),
        "schedule_np_fraction":len(np_rows)/len(schedule),"schedule_anchor_fraction":len(anchor_rows)/len(schedule),
        "schedule_duplicate_rows":0,"anchor_sample_seed":SEED,
        "negative_pool":"V3 source-1 same-formula candidates from cache-supported PubChem pool; remove any candidate whose official key occurs in COCONUT; no reserved keys or truth keys",
        "negative_slots_per_identity":6,"identities_by_synthetic_negative_count":support_hist.tolist(),
        "identities_with_at_least_one_synthetic_negative":int((valid.any(axis=1)&np.isin(np.arange(len(keys)),fit_np_sids)).sum()),
        "all_negatives_outside_coconut":True,
        "outputs":{"np_rows":"np_rows.parquet","anchor_rows":"anchor_rows.parquet","row_schedule":"np_balanced_training_rows.npy","negative_graph_ids":"synthetic_non_coconut_negative_graph_ids.npy","negative_mask":"synthetic_negative_valid_mask.npy"},
    }
    (HERE/"data_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
