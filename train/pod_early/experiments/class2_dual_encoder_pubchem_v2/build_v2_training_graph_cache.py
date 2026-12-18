"""Build compact graph/formula tensors for fitting positives and V2 negatives."""
from __future__ import annotations
import json,os,sqlite3,time,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq,torch
from rdkit import Chem,RDLogger
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1';BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3'
sys.path.insert(0,str(HERE))
from graph_features_v2 import featurize_mol,NODE_DIM,EDGE_DIM
from formula_features import features_from_mol
WORKERS=min(48,os.cpu_count() or 1);CHUNK=2048
def init_worker():RDLogger.DisableLog('rdApp.*')
def graph_worker(task):
 start,ids,keys,smiles=task;xs=[];es=[];eas=[];fps=[];formulas=[];ptr=[0];eptr=[0];nn=ee=0
 for smi in smiles:
  mol=Chem.MolFromSmiles(smi)
  if mol is None:raise ValueError(f'Invalid training candidate SMILES at graph id {ids[len(ptr)-1]}')
  x,e,ea,fp=featurize_mol(mol);xs.append(x);es.append(e+nn);eas.append(ea);fps.append(fp);formulas.append(features_from_mol(mol));nn+=len(x);ee+=e.shape[1];ptr.append(nn);eptr.append(ee)
 return start,np.asarray(ids,dtype=np.int64),np.asarray(keys,dtype='S14'),np.concatenate(xs),np.concatenate(es,axis=1),np.concatenate(eas),np.asarray(ptr,dtype=np.int64),np.asarray(eptr,dtype=np.int64),np.stack(fps).astype(np.uint8),np.stack(formulas)
def main():
 started=time.monotonic();npz=np.load(BASE/'structure_labels.npz');label_keys=npz['metric_key'];label_smi=npz['canonical_smiles'];npz.close();row_sid=np.load(BASE/'row_structure_index.npy',mmap_mode='r')
 sys.path.insert(0,str(V3));from data import Corpus
 corpus=Corpus();train_rows=np.asarray(corpus.train_indices,dtype=np.int64);train_sids=np.unique(np.asarray(row_sid[train_rows],dtype=np.int32));assert len(train_sids)==266155
 neg=np.load(HERE/'dual_v2_hard_negative_metric_keys.npy',mmap_mode='r');src=np.load(HERE/'dual_v2_hard_negative_source.npy',mmap_mode='r');needed=set(label_keys[train_sids].astype('U14').tolist())|set(neg[src>0].astype('U14').tolist());needed.discard('')
 records={str(label_keys[sid]):str(label_smi[sid]) for sid in train_sids}
 db=sqlite3.connect(HERE/'sampled_candidate_structures.sqlite');new_keys=sorted(k for k in needed if k not in records)
 for st in range(0,len(new_keys),500):
  chunk=new_keys[st:st+500];q=','.join('?' for _ in chunk);records.update({k:s for k,s in db.execute(f'SELECT metric_key,canonical_smiles FROM molecules WHERE metric_key IN ({q})',chunk).fetchall()})
 db.close()
 missing=set(needed)-set(records)
 if missing:
  replay=set(neg[src==2].astype('U14').tolist())&missing
  ref=pd.read_parquet(V1/'unique_structures.parquet',columns=['metric_key','canonical_smiles'])
  found=ref[ref.metric_key.isin(replay)]
  records.update(dict(zip(found.metric_key.astype(str),found.canonical_smiles.astype(str))))
  missing=set(needed)-set(records)
 if missing:raise ValueError(f'{len(missing)} selected positive/negative keys lack canonical SMILES; e.g. {next(iter(missing))}')
 keys=sorted(needed);structure_path=HERE/'v2_training_graph_structures.parquet';pd.DataFrame({'graph_id':np.arange(len(keys),dtype=np.int64),'metric_key':keys,'canonical_smiles':[records[k] for k in keys]}).to_parquet(structure_path,index=False,compression='zstd')
 del records
 # A validated deterministic sorted key table supports binary-search lookup in training.
 np.save(HERE/'v2_training_graph_metric_keys.npy',np.asarray(keys,dtype='S14'))
 parts_dir=HERE/'v2_graph_parts';parts_dir.mkdir(exist_ok=True);part_meta=[];pf=pq.ParquetFile(structure_path);tasks=[]
 for batch in pf.iter_batches(batch_size=CHUNK,columns=['graph_id','metric_key','canonical_smiles']):
  ids=batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64);ks=batch.column(1).to_pylist();smis=batch.column(2).to_pylist();tasks.append((int(ids[0]),ids,np.asarray(ks,dtype='S14'),smis))
 print(f'Featurizing {len(keys):,} training and hard-negative structures',flush=True)
 with ProcessPoolExecutor(max_workers=WORKERS,initializer=init_worker) as pool:
  for base in range(0,len(tasks),WORKERS*2):
   fs=[pool.submit(graph_worker,t) for t in tasks[base:base+WORKERS*2]]
   for fu in as_completed(fs):
    start,ids,ks,x,e,ea,ptr,eptr,fp,formula=fu.result();path=parts_dir/f'part_{start:09d}.npz';np.savez(path,ids=ids,keys=ks,x=x,e=e,ea=ea,ptr=ptr,eptr=eptr,fp=fp,formula=formula);part_meta.append({'start':start,'path':path.name,'graphs':len(ids),'nodes':len(x),'edges':e.shape[1]})
   if len(part_meta)%100<WORKERS*2:print(f'Featurized {sum(x["graphs"] for x in part_meta):,}/{len(keys):,}',flush=True)
 part_meta.sort(key=lambda x:x['start']);nnode=sum(x['nodes'] for x in part_meta);nedge=sum(x['edges'] for x in part_meta);ngraph=len(keys)
 node_x=np.lib.format.open_memmap(HERE/'v2_train_node_x.npy',mode='w+',dtype=np.float16,shape=(nnode,NODE_DIM));edge_index=np.lib.format.open_memmap(HERE/'v2_train_edge_index.npy',mode='w+',dtype=np.int32,shape=(2,nedge));edge_attr=np.lib.format.open_memmap(HERE/'v2_train_edge_attr.npy',mode='w+',dtype=np.float16,shape=(nedge,EDGE_DIM));node_ptr=np.lib.format.open_memmap(HERE/'v2_train_node_ptr.npy',mode='w+',dtype=np.int64,shape=(ngraph+1,));edge_ptr=np.lib.format.open_memmap(HERE/'v2_train_edge_ptr.npy',mode='w+',dtype=np.int64,shape=(ngraph+1,));fp=np.lib.format.open_memmap(HERE/'v2_train_fp512.npy',mode='w+',dtype=np.uint8,shape=(ngraph,512));formula=np.lib.format.open_memmap(HERE/'v2_train_formula12.npy',mode='w+',dtype=np.float32,shape=(ngraph,12));node_ptr[0]=edge_ptr[0]=0
 gc=nc=ec=0
 for info in part_meta:
  a=np.load(parts_dir/info['path']);ng=len(a['ids']);nn=info['nodes'];ne=info['edges'];node_x[nc:nc+nn]=a['x'];edge_index[:,ec:ec+ne]=a['e']+nc;edge_attr[ec:ec+ne]=a['ea'];node_ptr[gc+1:gc+ng+1]=a['ptr'][1:]+nc;edge_ptr[gc+1:gc+ng+1]=a['eptr'][1:]+ec;fp[gc:gc+ng]=a['fp'];formula[gc:gc+ng]=a['formula'];gc+=ng;nc+=nn;ec+=ne;a.close()
 for a in (node_x,edge_index,edge_attr,node_ptr,edge_ptr,fp,formula):a.flush()
 assert (gc,nc,ec)==(ngraph,nnode,nedge)
 import hashlib
 def sha(path):
  h=hashlib.sha256()
  with open(path,'rb') as f:
   for b in iter(lambda:f.read(1<<20),b''):h.update(b)
  return h.hexdigest()
 manifest={'fitting_structures':len(train_sids),'training_spectrum_rows':len(train_rows),'training_graph_structures':ngraph,'graph_nodes':nnode,'directed_edges':nedge,'node_feature_dim':NODE_DIM,'edge_feature_dim':EDGE_DIM,'formula_target_dim':12,'formula_target':'log1p element counts and total/aromatic ring counts normalized by fixed log scales','seconds':time.monotonic()-started,'workers':WORKERS,'selected_negative_keys_sha256':sha(HERE/'dual_v2_hard_negative_metric_keys.npy'),'outputs':{}}
 for name in ('v2_training_graph_metric_keys.npy','v2_train_node_x.npy','v2_train_edge_index.npy','v2_train_edge_attr.npy','v2_train_node_ptr.npy','v2_train_edge_ptr.npy','v2_train_fp512.npy','v2_train_formula12.npy','v2_training_graph_structures.parquet'):manifest['outputs'][name]={'bytes':(HERE/name).stat().st_size,'sha256':sha(HERE/name)}
 (HERE/'training_graph_cache_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':main()
