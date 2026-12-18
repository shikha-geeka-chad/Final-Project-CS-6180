"""Same-window comparison of frozen V3 and NP-balanced V4 on confirm-200."""
from __future__ import annotations
import hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1';V3=ROOT/'experiments/class2_dual_encoder_pubchem_v3';BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3DATA=ROOT/'experiments/spectrum_smiles_group_supervision_v3'
sys.path.insert(0,str(V3DATA));from data import Corpus
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def graph_batch(ids,gx,ge,gea,gp,gep,gfp):
 xs=[];es=[];eas=[];ng=[];off=0
 for j,g in enumerate(ids):
  a,b=int(gp[g]),int(gp[g+1]);c,d=int(gep[g]),int(gep[g+1]);xs.append(np.asarray(gx[a:b],np.float32));ei=np.asarray(ge[:,c:d],np.int64)-a+off
  if ei.size:es.append(ei)
  eas.append(np.asarray(gea[c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
 x=np.concatenate(xs);e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64);ea=np.concatenate(eas);node_graph=np.concatenate(ng)
 return (torch.as_tensor(np.asarray(gfp[ids],np.float32),device='cuda'),torch.as_tensor(x,device='cuda'),torch.as_tensor(e,device='cuda'),torch.as_tensor(ea,device='cuda'),torch.as_tensor(node_graph,device='cuda'),len(ids))
def metrics(ranks):
 x=np.asarray(ranks,float);return {'structures':len(x),'rank1':int((x==1).sum()),'top5':int((x<=5).sum()),'top25':int((x<=25).sum()),'mrr25':float(np.where(x<=25,1/np.maximum(x,1),0).mean())}
def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.set_num_threads(8);torch.set_float32_matmul_precision('high');torch.cuda.reset_peak_memory_stats();started=time.monotonic()
 settings=json.loads((V3DATA/'dataset_settings.json').read_text());Spec=load('v4_eval_spec',BASE/'model.py').SpectrumStructureModel
 D3=load('v4_eval_v3',V3/'model.py').DualEncoderV3
 def make(cls,path):
  m=cls(Spec(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)).cuda().eval();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True);return m
 models={'v3':make(D3,V3/'selected.pt'),'v4':make(D3,HERE/'selected.pt')}
 corpus=Corpus();gx=np.load(V1/'graph_node_x.npy',mmap_mode='r');ge=np.load(V1/'graph_edge_index.npy',mmap_mode='r');gea=np.load(V1/'graph_edge_attr.npy',mmap_mode='r');gp=np.load(V1/'graph_node_ptr.npy',mmap_mode='r');gep=np.load(V1/'graph_edge_ptr.npy',mmap_mode='r');gfp=np.load(V1/'unique_fp512.npy',mmap_mode='r');cand_ids=np.load(V1/'confirm_candidate_graph_ids.npy',mmap_mode='r')
 embeddings={n:np.empty((len(cand_ids),256),np.float16) for n in models}
 with torch.inference_mode():
  for st in range(0,len(cand_ids),512):
   ids=np.asarray(cand_ids[st:st+512],np.int64);batch=graph_batch(ids,gx,ge,gea,gp,gep,gfp)
   for n,m in models.items():
    with torch.autocast('cuda',dtype=torch.bfloat16):z=m.structure(*batch)
    embeddings[n][st:st+len(ids)]=z.float().cpu().numpy().astype(np.float16)
   if st and st%100000<512:print(f'Candidate graph embeddings {st:,}/{len(cand_ids):,}',flush=True)
 selected=pd.read_parquet(ROOT/'experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet');selected=selected[selected.partition.eq('confirm')].sort_values('train_row_index');rows=selected.train_row_index.to_numpy(np.int64);qkeys=selected.metric_key.astype(str).to_numpy();q_by_key={k:np.flatnonzero(qkeys==k) for k in sorted(set(qkeys))};qemb={n:np.zeros((len(rows),256),np.float32) for n in models}
 with torch.inference_mode():
  for st in range(0,len(rows),128):
   ix=rows[st:st+128];inp=corpus.inputs(ix,device='cuda')
   for n,m in models.items():
    with torch.autocast('cuda',dtype=torch.bfloat16):z,_,_=m.encode_spectrum_v3(inp)
    qemb[n][st:st+len(ix)]=z.float().cpu().numpy()
 frame=pd.read_parquet(V1/'confirm_candidate_windows.parquet');out=[]
 for key,g in frame.groupby('query_metric_key',sort=True):
  gids=g.graph_id.to_numpy(np.int64);loc=np.searchsorted(cand_ids,gids)
  if np.any(loc>=len(cand_ids)) or not np.array_equal(cand_ids[loc],gids):raise ValueError('candidate graph ID absent from frozen full mass-window cache')
  qix=q_by_key.get(str(key),np.empty(0,np.int64));
  if not len(qix):raise ValueError(f'no validation spectra found for {key}')
  rec={'query_metric_key':str(key),'candidate_metric_key':g.candidate_metric_key.astype(str).to_numpy(),'graph_id':gids}
  for n in models:
   cz=np.asarray(embeddings[n][loc],np.float32);rec[f'{n}_score']=np.mean([cz@qemb[n][qi] for qi in qix],axis=0)
  out.append(pd.DataFrame(rec))
 scores=pd.concat(out,ignore_index=True);scores.to_parquet(HERE/'confirm_candidate_scores_v4.parquet',index=False,compression='zstd')
 rankmaps={};per=[]
 for name in models:
  mp={}
  for key,g in scores.groupby('query_metric_key',sort=True):
   ordered=g.sort_values([f'{name}_score','candidate_metric_key'],ascending=[False,True]).candidate_metric_key.astype(str).tolist();rank=ordered.index(str(key))+1 if str(key) in ordered else None;mp[str(key)]=rank;per.append({'metric_key':str(key),'model':name,'rank':rank,'candidates':len(ordered)})
  rankmaps[name]=mp
 pd.DataFrame(per).to_csv(HERE/'confirm_per_molecule_v4.csv',index=False)
 summaries={n:metrics([r if r is not None else np.inf for r in mp.values()]) for n,mp in rankmaps.items()}
 paired={}
 keys=sorted(rankmaps['v3'])
 for k in (1,5,25):
  a=np.array([rankmaps['v3'][x] is not None and rankmaps['v3'][x]<=k for x in keys]);b=np.array([rankmaps['v4'][x] is not None and rankmaps['v4'][x]<=k for x in keys]);paired[str(k)]={'gains':int((b&~a).sum()),'losses':int((a&~b).sum()),'both':int((a&b).sum())}
 tops=scores.sort_values(['query_metric_key','v4_score','candidate_metric_key'],ascending=[True,False,True]).groupby('query_metric_key').head(25).copy();tops['rank']=tops.groupby('query_metric_key').cumcount()+1;tops.to_parquet(HERE/'confirm_top25_v4.parquet',index=False,compression='zstd')
 report={'experiment':'class2_dual_encoder_v4_np_balanced','cohort':'previously inspected synthetic Confirmation 200; comparative development only','candidate_list':'exact same full neutral-mass-window candidate rows for V3 and V4; fixed from V1 confirmation_candidate_windows.parquet','query_spectra':len(rows),'structures':len(rankmaps['v3']),'mass_window_truth_coverage':json.loads((V3/'confirmation_results_v3.json').read_text())['mass_window_truth_coverage'],'metrics':summaries,'paired_v4_vs_v3':paired,'runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),'visible_test_used':False,'final_holdout_used':False}
 (HERE/'confirmation_results_v4.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
