"""Run frozen-V3 Class 3 analog-generation benchmarks on four reported rows.

This is inference only. It uses reserved query identities, excludes every one of
the 8,040 reserved keys from the seed bank, and never reads test.parquet.
"""
from __future__ import annotations
import hashlib, importlib.util, json, pickle, sys, time
import re
import multiprocessing as multiprocessing
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolDescriptors

ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1'
V2=ROOT/'experiments/class2_dual_encoder_pubchem_v2'
V3=ROOT/'experiments/class2_dual_encoder_pubchem_v3'
BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1'
DATA=ROOT/'data/train.parquet'
sys.path.insert(0,str(ROOT/'experiments/spectrum_smiles_group_supervision_v3'))
from data import Corpus
sys.path.insert(0,str(V1))
from graph_features import featurize_mol, canonicalize_smiles
from analog_mutator import BIOCHEMICAL_SHIFTS, apply_shift_operation, canonicalize_to_ik14

def load_module(name,path):
    sp=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(sp)
    sys.modules[name]=mod;sp.loader.exec_module(mod);return mod

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def get_truth(smiles):
    m=Chem.MolFromSmiles(str(smiles))
    if m is None: return None
    Chem.RemoveStereochemistry(m)
    from rdkit.Chem.MolStandardize import rdMolStandardize
    m=rdMolStandardize.TautomerEnumerator().Canonicalize(m)
    return Chem.MolToInchiKey(m)[:14],float(Descriptors.ExactMolWt(m)),formula_counts(m)

def formula_counts(mol):
    formula=rdMolDescriptors.CalcMolFormula(mol)
    out=defaultdict(int)
    for el,n in re.findall(r'([A-Z][a-z]?)(\d*)',formula):out[el]+=int(n or 1)
    return dict(out)

FORMULA_DELTA={
 'add_CH2':{'C':1,'H':2},'add_O':{'O':1},'add_H2':{'H':2},
 'add_CH2O':{'C':1,'H':2,'O':1},'add_acetyl':{'C':2,'H':2,'O':1},
 'add_H2O':{'H':2,'O':1},'add_formyl':{'C':1,'O':1},'add_carboxyl':{'C':1,'O':2},
 'add_C2H4':{'C':2,'H':4},'add_prenyl':{'C':5,'H':8},
 'add_hexose':{'C':6,'H':10,'O':5},'add_deoxyhexose':{'C':6,'H':10,'O':4},
 'add_pentose':{'C':5,'H':8,'O':4},'del_CH2':{'C':-1,'H':-2},
 'del_O':{'O':-1},'del_H2':{'H':-2},'del_CH2O':{'C':-1,'H':-2,'O':-1},
 'del_acetyl':{'C':-2,'H':-2,'O':-1},'del_H2O':{'H':-2,'O':-1},
 'del_CO2':{'C':-1,'O':-2},'ox_CH2_to_CO':{'O':1,'H':-2},
 'add_F':{'F':1,'H':-1},'add_Cl':{'Cl':1,'H':-1},
 'swap_NH2_to_OH':{'N':-1,'O':1,'H':-1},
}

def formula_after(counts,op_type):
    out=dict(counts)
    for e,n in FORMULA_DELTA[op_type].items():out[e]=out.get(e,0)+n
    return {e:n for e,n in out.items() if n}

def oracle_worker(task):
    smiles,op_type,target_key,target_mass=task
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:return False
    for product in apply_shift_operation(mol,op_type):
        mass=float(Descriptors.ExactMolWt(product))
        if abs(mass-target_mass)>target_mass*10e-6:continue
        res=canonicalize_to_ik14(product)
        if res is not None and res[0]==target_key:return True
    return False

def collate_graphs(graphs,device):
    xs=[];es=[];eas=[];ng=[];off=0
    for j,(x,e,ea,fp) in enumerate(graphs):
        x=np.asarray(x,np.float32);e=np.asarray(e,np.int64);ea=np.asarray(ea,np.float32)
        xs.append(x)
        if e.size: es.append(e+off)
        eas.append(ea);ng.append(np.full(len(x),j,np.int64));off+=len(x)
    x=np.concatenate(xs,axis=0);e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64)
    ea=np.concatenate(eas,axis=0);node_graph=np.concatenate(ng)
    fp=np.stack([np.asarray(g[3],np.float32) for g in graphs])
    return (torch.as_tensor(fp,device=device),torch.as_tensor(x,device=device),
            torch.as_tensor(e,device=device),torch.as_tensor(ea,device=device),
            torch.as_tensor(node_graph,device=device),len(graphs))

def batch_cached_graph(ids,cache,device):
    ids=np.asarray(ids,np.int64);xs=[];es=[];eas=[];ng=[];off=0
    for j,g in enumerate(ids):
        a,b=int(cache['np'][g]),int(cache['np'][g+1]);c,d=int(cache['ep'][g]),int(cache['ep'][g+1])
        xs.append(np.asarray(cache['x'][a:b],np.float32));e=np.asarray(cache['ei'][:,c:d],np.int64)-a+off
        if e.size:es.append(e)
        eas.append(np.asarray(cache['ea'][c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
    x=np.concatenate(xs);e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64)
    ea=np.concatenate(eas);node_graph=np.concatenate(ng)
    fp=np.asarray(cache['fp'][ids],np.float32)
    return (torch.as_tensor(fp,device=device),torch.as_tensor(x,device=device),torch.as_tensor(e,device=device),torch.as_tensor(ea,device=device),torch.as_tensor(node_graph,device=device),len(ids))

def metrics(ranks,n):
    r=np.asarray(ranks,float);return {'structures':int(n),'rank1':int(np.sum(r==1)),'top5':int(np.sum(r<=5)),'top25':int(np.sum(r<=25)),'mrr25':float(np.where(r<=25,1/np.maximum(r,1),0).sum()/n)}

def make_cohorts():
    reserved_audit=pd.read_csv(HERE/'reserved_candidates_audit.csv').fillna('')
    np13=set(reserved_audit.loc[reserved_audit.verified_np_catalog_member,'metric_key'].astype(str))
    spec295=set(reserved_audit.loc[reserved_audit.source_libraries.str.contains('spectraverse'),'metric_key'].astype(str))
    qnp=pd.read_parquet(ROOT/'experiments/class2_np_holdout_audit_v1/np_holdout_query_spectra.parquet')
    qA=qnp[(qnp.slice=='A')].copy(); a93=set(qA.metric_key.astype(str))
    c200=pd.read_csv(V3/'confirm_per_molecule_ranks_v3.csv');confirm=set(c200.metric_key.astype(str))
    # Reconstruct all query-visible source rows for untouched reserved identities
    # with a streaming scan; Spectraverse rows remain source-pure.
    priority={'enveda-np-examples','riken','gnps','msdial','massbank','mona','spectraverse'}
    target=np13|spec295; rows=[];off=0;pf=pq.ParquetFile(DATA)
    cols=['inchikey14','ingest_lib','normalized_smiles']
    for batch in pf.iter_batches(batch_size=150_000,columns=cols):
        keys=batch.column(0).to_pylist();libs=batch.column(1).to_pylist();smiles=batch.column(2).to_pylist()
        for j,(k,lib,smi) in enumerate(zip(keys,libs,smiles)):
            k=str(k)
            if k in target and ((k in spec295 and lib=='spectraverse') or (k in np13 and lib in priority)):
                rows.append((k,off+j,str(lib),str(smi)))
        off+=batch.num_rows
    allr=pd.DataFrame(rows,columns=['metric_key','train_row_index','ingest_lib','smiles'])
    corpus=Corpus();
    if len(allr): allr['neutral_mass_da']=[float(corpus.meta_x[int(i),0])*500 for i in allr.train_row_index]
    nprows=allr[allr.metric_key.isin(np13)].copy();sprows=allr[(allr.metric_key.isin(spec295))&(allr.ingest_lib=='spectraverse')].copy()
    arows=qA[['metric_key','train_row_index','ingest_lib','normalized_smiles','neutral_mass_estimate_da']].rename(columns={'normalized_smiles':'smiles','neutral_mass_estimate_da':'neutral_mass_da'}).copy()
    csel=pd.read_parquet(ROOT/'experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet',columns=['partition','metric_key','train_row_index','neutral_mass_da','smiles'])
    crows=csel[(csel.partition=='confirm')&csel.metric_key.astype(str).isin(confirm)].copy()
    cohorts={
      'Untouched Reserved — Conservative NP':(nprows,np13,'conservative NP = remaining reserved key present in COCONUT or LOTUS'),
      'Untouched Reserved — Spectraverse':(sprows,spec295,'remaining reserved key with an ingest_lib=spectraverse query row'),
      'Slice A — Enveda Bruker timsTOF NP':(arows,a93,'prior Class 2 audit; retrospective, identity-disjoint from fitting'),
      'Confirmation 200 — Synthetic':(crows,confirm,'prior Class 2 development cohort; retrospective, identity-disjoint from fitting'),
    }
    for name,(frame,keys,_) in cohorts.items():
        frame['metric_key']=frame.metric_key.astype(str);frame['train_row_index']=frame.train_row_index.astype(np.int64)
        frame=frame.drop_duplicates(['metric_key','train_row_index']).sort_values(['metric_key','train_row_index']).reset_index(drop=True)
        cohorts[name]=(frame,set(keys),cohorts[name][2])
        present=set(frame.metric_key)
        missing=set(keys)-present
        if missing: print(f'WARNING {name}: {len(missing)} identities have no permitted query rows: {sorted(missing)[:5]}',flush=True)
    return cohorts,corpus,np13,spec295

def main():
    if not torch.cuda.is_available():raise RuntimeError('Frozen V3 inference requires CUDA')
    torch.set_num_threads(8);torch.set_float32_matmul_precision('high');torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    reserved=set(np.load(ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1/reserved_identity_keys.npy').astype('U14').tolist())
    cohorts,corpus,np13,spec295=make_cohorts();
    # Official V3-fitting structure IDs and structures. Every reserved identity is forbidden.
    labels=np.load(BASE/'structure_labels.npz');label_keys=labels['metric_key'].astype('U14')
    row_sid=np.load(BASE/'row_structure_index.npy',mmap_mode='r')
    fit_sids=np.unique(np.asarray(row_sid[corpus.train_indices],dtype=np.int32))
    fit_keys=set(label_keys[fit_sids].tolist());labels.close()
    if len(fit_keys)!=266155:raise ValueError(f'Unexpected fitting key count {len(fit_keys)}')
    if fit_keys & reserved:raise ValueError('Reserved-key leakage into fitting identities')
    structs=pd.read_parquet(V2/'v2_training_graph_structures.parquet')
    structs['metric_key']=structs.metric_key.astype(str)
    fit_structs=structs[structs.metric_key.isin(fit_keys)].drop_duplicates('metric_key')
    if set(fit_structs.metric_key)!=fit_keys:raise ValueError('Not every fitting structure exists in graph cache')
    # The cached node mass feature is exact monoisotopic atom mass including attached
    # hydrogens. Sum it per graph instead of reparsing/canonicalizing 266k train SMILES.
    ccache={n:np.load(V2/f'v2_train_{n}.npy',mmap_mode='r') for n in ('node_x','edge_index','edge_attr','node_ptr','edge_ptr','fp512')}
    cache={'x':ccache['node_x'],'ei':ccache['edge_index'],'ea':ccache['edge_attr'],'np':ccache['node_ptr'],'ep':ccache['edge_ptr'],'fp':ccache['fp512']}
    # Build a compact union seed table. Both mass sources are exact monoisotopic
    # masses; training masses come from cached atom-mass features, COCONUT from its
    # mass cache and are verified by RDKit when a seed enters a query window.
    seed={}
    for r in fit_structs.itertuples(index=False):
        k=str(r.metric_key);gid=int(r.graph_id)
        if k in reserved:continue
        a,b=int(cache['np'][gid]),int(cache['np'][gid+1])
        mass=float(np.asarray(cache['x'][a:b,-1],np.float64).sum()*100.0)
        seed[k]={'key':k,'smiles':str(r.canonical_smiles),'mass':mass,'source':'fit_train','graph_id':gid}
    coco=pickle.load(open(ROOT/'data/catalogs/coconut-casmi26-candidates/coco_meta.pkl','rb'))
    coco_mass=np.load(ROOT/'data/catalogs/coconut-casmi26-candidates/coco_mass.npy',mmap_mode='r')
    coco_new=0
    for k,smi,mass in zip(coco['keys'],coco['smiles'],coco_mass):
        k=str(k)
        if not k or k in reserved or k in seed:continue
        # Catalog key/mass are already aligned and sorted; verify official identity and
        # exact mass lazily only when a query mass window selects this seed.
        seed[k]={'key':k,'smiles':str(smi),'mass':float(mass),'source':'coconut','graph_id':None};coco_new+=1
    seed_rows=sorted(seed.values(),key=lambda x:(x['mass'],x['key']))
    seed_masses=np.asarray([x['mass'] for x in seed_rows],np.float64)
    seed_keys=[x['key'] for x in seed_rows];seed_smiles=[x['smiles'] for x in seed_rows]
    key_to_seed={k:i for i,k in enumerate(seed_keys)}
    print(f'Seed bank: fit={len(fit_structs):,}; COCONUT added={coco_new:,}; unique allowed={len(seed_rows):,}; forbidden reserved={len(reserved):,}',flush=True)

    # Frozen model, V3 parameterization and V3-selected weights.
    specmodel=load_module('s3_spectrum_model',BASE/'model.py').SpectrumStructureModel
    settings=json.loads((ROOT/'experiments/spectrum_smiles_group_supervision_v3/dataset_settings.json').read_text())
    modelclass=load_module('s3_dual_model',V3/'model.py').DualEncoderV3
    model=modelclass(specmodel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)).cuda().eval()
    state=torch.load(V3/'selected.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    # The container has >100 CPU cores available; RDKit edits are CPU-bound.
    # Keep enough workers to parallelize dense formula-compatible windows.
    oracle_pool=ProcessPoolExecutor(max_workers=32,mp_context=multiprocessing.get_context('spawn'))
    # Frozen V2/V3 graph cache for fitting seeds.
    gkeys=np.load(V2/'v2_training_graph_metric_keys.npy',mmap_mode='r').astype('U14')
    # Graph IDs are from this cache and are unique, aligned with graph structure parquet.
    train_seed_gids=np.asarray([seed[k]['graph_id'] for k in seed_keys if seed[k]['source']=='fit_train'],np.int64)

    # Per-spectrum inputs and masses, no hidden target features in model inputs.
    all_frames=[]
    for name,(fr,keys,prov) in cohorts.items():
        tmp=fr[['metric_key','train_row_index','neutral_mass_da']].copy();tmp['cohort']=name;all_frames.append(tmp)
    queries=pd.concat(all_frames,ignore_index=True).drop_duplicates(['cohort','metric_key','train_row_index'])
    row_emb={};
    with torch.inference_mode():
      for st in range(0,len(queries),64):
        g=queries.iloc[st:st+64];rows=g.train_row_index.to_numpy(np.int64);inputs=corpus.inputs(rows,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):z,_,_=model.encode_spectrum_v3(inputs)
        for key,row,emb,mass in zip(g.metric_key,g.train_row_index,z.float().cpu().numpy(),g.neutral_mass_da):
            row_emb[(str(key),int(row))]=(emb.astype(np.float32),float(mass))
    print(f'Encoded {len(row_emb):,} query spectra across {len(queries.metric_key.unique()):,} identities',flush=True)

    # Only seed structures in the 24 shifted mass windows are encoded. A cache keeps
    # their V3 embeddings reusable across spectra and the three cohorts.
    seed_z={};seed_graph={};mut_cache={};canonical_mut_cache={}
    def graph_for_seed(i):
        k=seed_keys[i]
        if k in seed_graph:return seed_graph[k]
        rec=seed[k]
        if rec['graph_id'] is not None:
            g=int(rec['graph_id']);seed_graph[k]=('cached',g);return seed_graph[k]
        # COCONUT's aligned metadata already stores the official key and exact mass;
        # parse its prepared SMILES directly to avoid re-running a tautomer search on
        # every mass-window candidate. Generated structures still use full key canonicalization.
        mol=Chem.MolFromSmiles(rec['smiles'])
        if mol is None:return None
        x,e,ea,fp=featurize_mol(mol)
        seed_graph[k]=('inline',(x,e,ea,fp));return seed_graph[k]
    def embed_seed_indices(indices):
        todo=[i for i in sorted(set(indices)) if seed_keys[i] not in seed_z]
        pos=0
        while pos<len(todo):
            # Keep modest batches because another unrelated training process is using the GPU.
            group=todo[pos:pos+512];cached=[];inline=[];owners=[]
            for i in group:
                gr=graph_for_seed(i)
                if gr is None:continue
                if gr[0]=='cached':cached.append((i,gr[1]))
                else:inline.append((i,gr[1]))
            if cached:
                gids=np.asarray([g for _,g in cached],np.int64);batch=batch_cached_graph(gids,cache,'cuda')
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):zz=model.structure(*batch)
                for (i,_),v in zip(cached,zz.float().cpu().numpy()):seed_z[seed_keys[i]]=v
            if inline:
                for j in range(0,len(inline),128):
                    chunk=inline[j:j+128];batch=collate_graphs([g for _,g in chunk],'cuda')
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):zz=model.structure(*batch)
                    for (i,_),v in zip(chunk,zz.float().cpu().numpy()):seed_z[seed_keys[i]]=v
            pos+=len(group)

    # Durable molecule-level checkpoints let a long inference run resume after
    # scoring/output failures without repeating oracle enumeration.
    checkpoint_dir=HERE/'molecule_checkpoints';checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_manifest={'train_sha256':sha(DATA),'checkpoint_sha256':sha(V3/'selected.pt'),
        'reserved_sha256':sha(ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1/reserved_identity_keys.npy'),
        'seed_pool_count':len(seed_rows),'mass_rule_count':len(BIOCHEMICAL_SHIFTS)}
    manifest_path=checkpoint_dir/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=checkpoint_manifest:
        raise ValueError('Molecule checkpoint manifest differs from current data/model/split; refusing unsafe resume')
    manifest_path.write_text(json.dumps(checkpoint_manifest,indent=2)+'\n')
    # Molecule-level candidate/seed pools aggregate all spectrum-specific proposals.
    cohort_outputs={};all_candidate_smiles={}
    for cname,(frame,truth_keys,provenance) in cohorts.items():
        per_mol={k:None for k in truth_keys};grouped={k:g for k,g in frame.groupby('metric_key')}
        for molecule_i,key in enumerate(sorted(truth_keys),1):
            ckpt=checkpoint_dir/(hashlib.sha1((cname+'|'+key).encode()).hexdigest()+'.pkl')
            if ckpt.exists():
                with open(ckpt,'rb') as f:d=pickle.load(f)
                per_mol[key]=d
                for gen_key,cand in d.get('generated',{}).items():all_candidate_smiles.setdefault(gen_key,cand['smiles'])
                continue
            g=grouped.get(key)
            if g is None or len(g)==0:
                d={'truth':key,'truth_mass':None,'queries':[],'oracle':False,'oracle_seeds':0,
                   'oracle_pairs':0,'retrieved_seed_count':0,'top30_reconstruction':False,'generated':{}}
                per_mol[key]=d
                with open(ckpt,'wb') as f:pickle.dump(d,f,protocol=pickle.HIGHEST_PROTOCOL)
                continue
            truthsmi=None
            if 'smiles' in g:truthsmi=str(g.iloc[0].smiles)
            else:
                # Truth SMILES is only used for evaluation and oracle diagnostics.
                hit=structs[structs.metric_key==key]
                if len(hit):truthsmi=str(hit.iloc[0].canonical_smiles)
            # The cohort's official key is already stored with the labeled row.
            # For the oracle, mass and formula are invariant to tautomer choice;
            # do not run tautomer enumeration on a potentially highly tautomeric NP.
            truth_mol=Chem.MolFromSmiles(truthsmi) if truthsmi else None
            if truth_mol is None:raise ValueError(f'Cannot parse truth SMILES for {key}')
            truth_mass=float(Descriptors.ExactMolWt(truth_mol));truth_formula=formula_counts(truth_mol);qitems=[]
            for row in g.itertuples(index=False):
                emb,mass=row_emb[(str(key),int(row.train_row_index))]
                qitems.append({'row':int(row.train_row_index),'emb':emb,'mass':float(mass)})
            if molecule_i<=3:print(f'DEBUG {cname} {molecule_i}/{len(truth_keys)} key={key} scans={len(qitems)} exact_mass={truth_mass:.6f} query_mass_median={np.median([q["mass"] for q in qitems]):.6f}',flush=True)
            # Exact oracle ceiling uses the ground-truth neutral mass solely for this
            # diagnostic, as requested. It checks every matching seed/rule once per
            # molecule rather than repeating the same structural oracle for each scan.
            oracle_match_by_key=defaultdict(list)
            for rule in BIOCHEMICAL_SHIFTS:
                expected=truth_mass-rule.delta_mass
                if expected<=50:continue
                tol=expected*15e-6;lo=np.searchsorted(seed_masses,expected-tol,'left');hi=np.searchsorted(seed_masses,expected+tol,'right')
                for si in range(int(lo),int(hi)):
                    sk=seed_keys[si]
                    if sk in reserved or sk==key:continue
                    seed_mol=Chem.MolFromSmiles(seed_smiles[si])
                    if seed_mol is None or formula_after(formula_counts(seed_mol),rule.op_type)!=truth_formula:continue
                    oracle_match_by_key[sk].append((si,rule))
            oracle_seeds=set(oracle_match_by_key);oracle_pairs=sum(map(len,oracle_match_by_key.values()))
            tasks=[(seed_smiles[si],rule.op_type,key,truth_mass) for hyp in oracle_match_by_key.values() for si,rule in hyp]
            if molecule_i<=3:print(f'DEBUG oracle mass candidates: seeds={len(oracle_seeds)} pairs={oracle_pairs}; parallel tasks={len(tasks)}',flush=True)
            # Bound outstanding work: a positive oracle result needs no later tasks.
            # Mapping thousands at once leaves the worker pool busy long after `any`
            # short-circuits and starves the V3 seed and candidate stages.
            oracle_truth=False
            for start in range(0,len(tasks),512):
                # Small chunks keep the positive short-circuit responsive.
                if any(oracle_pool.map(oracle_worker,tasks[start:start+512],chunksize=1)):
                    oracle_truth=True;break
            if molecule_i<=3:print(f'DEBUG oracle finished: truth={oracle_truth}',flush=True)
            # Query-visible mass windows for V3 retrieval use each spectrum's metadata.
            mass_candidates_by_q=[]
            for q in qitems:
                match_by_key=defaultdict(list)
                for rule in BIOCHEMICAL_SHIFTS:
                    expected=q['mass']-rule.delta_mass
                    if expected<=50:continue
                    tol=expected*15e-6;lo=np.searchsorted(seed_masses,expected-tol,'left');hi=np.searchsorted(seed_masses,expected+tol,'right')
                    for si in range(int(lo),int(hi)):
                        sk=seed_keys[si]
                        if sk in reserved or sk==key:continue
                        match_by_key[sk].append((si,rule))
                mass_candidates_by_q.append(match_by_key)
            if molecule_i<=3:print(f'DEBUG query mass candidates: total={sum(len(v) for v in mass_candidates_by_q)} per_scan={[len(v) for v in mass_candidates_by_q]}',flush=True)
            # V3 seed retrieval per spectrum (top 30 distinct seeds across all shifts).
            retrieved=set();generated={};top30_recon=False
            for qi,(q,match_by_key) in enumerate(zip(qitems,mass_candidates_by_q),1):
                candidate_idxs=sorted({si for hyp in match_by_key.values() for si,_ in hyp})
                embed_seed_indices(candidate_idxs)
                if molecule_i<=3:print(f'DEBUG seed embeddings ready {qi}/{len(qitems)}: {len(candidate_idxs)}',flush=True)
                scored=[]
                for sk,hyp in match_by_key.items():
                    si=hyp[0][0];z=seed_z.get(sk)
                    if z is None:continue
                    score=float(np.dot(q['emb'],z));scored.append((score,sk,si,hyp))
                scored.sort(key=lambda a:(-a[0],a[1]))
                chosen=scored[:30]
                if molecule_i<=3:print(f'DEBUG top30 selected {qi}/{len(qitems)}: {len(chosen)}',flush=True)
                for score,sk,si,hyp in chosen:
                    retrieved.add(sk)
                    for _,rule in hyp:
                        ck=(sk,rule.op_type)
                        if ck not in mut_cache:
                            mol=Chem.MolFromSmiles(seed_smiles[si]);arr=[]
                            if mol is not None:
                                for pm in apply_shift_operation(mol,rule.op_type):
                                    mass=float(Descriptors.ExactMolWt(pm))
                                    raw=Chem.MolToSmiles(pm,canonical=True)
                                    arr.append({'raw_smiles':raw,'mass':mass})
                            mut_cache[ck]=arr
                        qck=(sk,rule.op_type,float(q['mass']))
                        if qck not in canonical_mut_cache:
                            canon=[]
                            for p in mut_cache[ck]:
                                if abs(p['mass']-q['mass'])>q['mass']*10e-6:continue
                                res=canonicalize_to_ik14(Chem.MolFromSmiles(p['raw_smiles']))
                                if res is not None:canon.append({'key':res[0],'smiles':res[1],'mass':res[2]})
                            canonical_mut_cache[qck]=canon
                        for p in canonical_mut_cache[qck]:
                            if p['key']==key:top30_recon=True
                            rec=generated.get(p['key'])
                            if rec is None or score>rec['seed_score']:
                                generated[p['key']]={**p,'seed_score':score,'seed_key':sk,'rule':rule.name}
                if molecule_i<=3:print(f'DEBUG mutations pooled {qi}/{len(qitems)}: {len(generated)} unique',flush=True)
            # The true key must never have been a seed; a true prediction is generated by edits only.
            generated.pop(key,None) if key in reserved and key in seed else None
            for k,v in generated.items():all_candidate_smiles.setdefault(k,v['smiles'])
            per_mol[key]={'truth':key,'truth_mass':truth_mass,'queries':qitems,'oracle':oracle_truth,'oracle_seeds':len(oracle_seeds),'oracle_pairs':oracle_pairs,'retrieved_seed_count':len(retrieved),'top30_reconstruction':top30_recon,'generated':generated}
            with open(ckpt,'wb') as f:pickle.dump(per_mol[key],f,protocol=pickle.HIGHEST_PROTOCOL)
            if molecule_i==1 or molecule_i%10==0 or molecule_i==len(truth_keys):
                print(f'{cname}: oracle/retrieval/mutation processed {molecule_i:,}/{len(truth_keys):,}',flush=True)
        cohort_outputs[cname]=per_mol
        print(f'{cname}: prepared {sum(isinstance(v,dict) and bool(v.get("queries")) for v in per_mol.values()):,}/{len(truth_keys):,} queryable structures; unique generated keys {len(set(k for x in per_mol.values() if isinstance(x,dict) for k in x["generated"])):,}',flush=True)

    oracle_pool.shutdown(wait=True)
    # Encode all unique generated candidates once, then score against every query spectrum.
    print(f'Encoding {len(all_candidate_smiles):,} distinct generated structures with frozen V3 tower',flush=True)
    from rdkit.Chem import rdFingerprintGenerator
    generated_graphs={};gen_keys=list(all_candidate_smiles)
    for n,k in enumerate(gen_keys):
        mol=Chem.MolFromSmiles(all_candidate_smiles[k]);
        # The mutator already applied the official tautomer canonicalizer and
        # verified that the stored candidate's key is `k`; repeating tautomer
        # enumeration here is redundant and can be very expensive.
        if mol is None:continue
        try:generated_graphs[k]=featurize_mol(mol)
        except Exception:continue
        if (n+1)%20000==0:print(f'Featurized {n+1:,}/{len(gen_keys):,}',flush=True)
    gen_z={};items=list(generated_graphs.items())
    for st in range(0,len(items),128):
        ch=items[st:st+128];batch=collate_graphs([v for _,v in ch],'cuda')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):z=model.structure(*batch)
        for (k,_),v in zip(ch,z.float().cpu().numpy()):gen_z[k]=v
        if st and st%12800==0:print(f'Encoded {min(st+128,len(items)):,}/{len(items):,}',flush=True)
    # Produce molecule-level score lists and separate cohort metrics.
    summary_rows=[];rank_rows=[];top_rows=[]
    for cname,mp in cohort_outputs.items():
        ranks=[];oracle_n=top30_n=gen_n=0
        for key,d in mp.items():
            if not isinstance(d,dict) or not d.get('queries'):
                rank_rows.append({'cohort':cname,'metric_key':key,'query_spectra':0,'oracle_seed_mutation_ceiling':False,'oracle_seed_count':0,'oracle_seed_rule_pairs':0,'truth_reconstructed_from_top30_seeds':False,'retrieved_unique_seed_count':0,'generated_candidate_count':0,'truth_rank':None,'status':'no local query spectrum'})
                continue
            oracle_n+=int(d['oracle']);top30_n+=int(d['top30_reconstruction'])
            scored=[]
            for ck,cand in d['generated'].items():
                cz=gen_z.get(ck)
                if cz is None:continue
                score=float(np.mean([np.dot(q['emb'],cz) for q in d['queries']]))
                scored.append((score,ck,cand))
            scored.sort(key=lambda x:(-x[0],x[1]))
            truth_rank=next((i+1 for i,x in enumerate(scored) if x[1]==key),None)
            if truth_rank is not None:gen_n+=1;ranks.append(truth_rank)
            else:ranks.append(np.inf)
            rank_rows.append({'cohort':cname,'metric_key':key,'query_spectra':len(d['queries']),'oracle_seed_mutation_ceiling':bool(d['oracle']),'oracle_seed_count':d['oracle_seeds'],'oracle_seed_rule_pairs':d['oracle_pairs'],'truth_reconstructed_from_top30_seeds':bool(d['top30_reconstruction']),'retrieved_unique_seed_count':d['retrieved_seed_count'],'generated_candidate_count':len(d['generated']),'truth_rank':truth_rank,'status':'scored'})
            for rank,(score,ck,cand) in enumerate(scored[:25],1):
                top_rows.append({'cohort':cname,'metric_key':key,'rank':rank,'candidate_ik14':ck,'smiles':cand['smiles'],'v3_cosine_mean':score,'seed_ik14':cand['seed_key'],'shift_rule':cand['rule'],'is_truth':ck==key})
        n=len(mp);queryable=sum(bool(d.get('queries')) for d in mp.values() if isinstance(d,dict));mm=metrics(ranks,n) if ranks else metrics([],n)
        summary_rows.append({'cohort':cname,'structures':n,'queryable_structures':queryable,'provenance':cohorts[cname][2],'oracle_ceiling_seed_exists_and_mutates_to_truth':oracle_n,'top30_v3_seed_reconstructed_truth':top30_n,'truth_generated_anywhere':gen_n,**mm})
    summary=pd.DataFrame(summary_rows);summary.to_csv(HERE/'cohort_metrics.csv',index=False)
    pd.DataFrame(rank_rows).to_parquet(HERE/'per_molecule_results.parquet',index=False,compression='zstd')
    pd.DataFrame(top_rows).to_parquet(HERE/'ranked_generated_predictions_top25.parquet',index=False,compression='zstd')
    # Save per-cohort molecule counts/query coverage and the overlap caveat.
    overlap={'np13':len(np13),'spectraverse295':len(spec295),'overlap':len(np13&spec295),'unique_combined':len(np13|spec295),'sliceA93':len(cohorts['Slice A — Enveda Bruker timsTOF NP'][1]),'confirm200':len(cohorts['Confirmation 200 — Synthetic'][1])}
    report={'experiment':'class3_analog_enum_v1','inference_only':True,'checkpoint_sha256':sha(V3/'selected.pt'),'train_sha256':sha(DATA),'reserved_key_sha256':sha(ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1/reserved_identity_keys.npy'),'fitting_key_count':len(fit_keys),'reserved_keys_forbidden_as_seeds':len(reserved),'seed_pool':{'fit_training_structures':len(fit_structs),'coconut_structures_added':coco_new,'unique_after_union':len(seed_rows)},'cohort_identity_counts':overlap,'mass_rule_counts':len(BIOCHEMICAL_SHIFTS),'seed_window_ppm':15,'generated_mass_window_ppm':10,'top_seed_limit_per_spectrum':30,'official_matching':'RDKit 2026.03.3: remove stereochemistry, canonicalize tautomers, InChIKey14','retrieval_only_baseline_mrr25':0.0,'cohorts':summary.to_dict(orient='records'),'runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),'visible_test_used':False,'training_performed':False,'final_holdout_used':False,'notes':['Cohort memberships overlap: 9 of 13 conservative NP identities are also in the 295-identity Spectraverse source cohort. Their rows are reported separately; the deduplicated untouched union is 299 identities, not 308.','Slice A and Synthetic Confirmation are retrospective Class 2 development evaluations, not untouched validation.','The structural oracle ceiling uses exact allowed seed-bank mass windows and all 24 implemented mutation rules; V3 Top-30 recall is measured separately.','A prediction is counted only if an edited candidate has the truth InChIKey14; no exact truth seed is permitted.']}
    (HERE/'benchmark_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(summary.to_string(index=False),flush=True);print(json.dumps({'runtime_seconds':report['runtime_seconds'],'peak_gpu_memory_bytes':report['peak_gpu_memory_bytes'],'generated_candidates':len(gen_z),'report':str(HERE/'benchmark_results.json')},indent=2),flush=True)

if __name__=='__main__':main()
