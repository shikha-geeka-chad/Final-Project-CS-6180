"""Compare V3 raw and fixed-gamma top-10-centered scores on V2's confirmation windows."""
from __future__ import annotations
import importlib.util,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1';V2=ROOT/'experiments/class2_dual_encoder_pubchem_v2'
BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3DATA=ROOT/'experiments/spectrum_smiles_group_supervision_v3'
CLASS2=ROOT/'experiments/class2_pubchem_fingerprint_v1';GAMMA=.1
sys.path.insert(0,str(V3DATA));from data import Corpus

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def graph_batch(ids,node_x,edge_index,edge_attr,node_ptr,edge_ptr,fp):
 xs=[];es=[];eas=[];ng=[];off=0
 for j,g in enumerate(ids):
  a,b=int(node_ptr[g]),int(node_ptr[g+1]);c,d=int(edge_ptr[g]),int(edge_ptr[g+1])
  xs.append(np.asarray(node_x[a:b],np.float32));ei=np.asarray(edge_index[:,c:d],np.int64)-a+off
  if ei.size:es.append(ei)
  eas.append(np.asarray(edge_attr[c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
 x=np.concatenate(xs);e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64);ea=np.concatenate(eas);node_graph=np.concatenate(ng)
 return (torch.as_tensor(np.asarray(fp[ids],np.float32),device='cuda'),torch.as_tensor(x,device='cuda'),torch.as_tensor(e,device='cuda'),torch.as_tensor(ea,device='cuda'),torch.as_tensor(node_graph,device='cuda'),len(ids))

def rank_metrics(ranks):
 a=np.asarray(ranks,float);return {'structures':len(a),'rank1':int((a==1).sum()),'top5':int((a<=5).sum()),'top25':int((a<=25).sum()),'top100':int((a<=100).sum()),'top1000':int((a<=1000).sum()),'mrr25':float(np.where(a<=25,1/np.maximum(a,1),0).mean())}

def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.set_num_threads(8);torch.set_float32_matmul_precision('high');started=time.monotonic()
 settings=json.loads((V3DATA/'dataset_settings.json').read_text());
 DualEncoderV3=load('class2_dual_encoder_v3_eval_model',HERE/'model.py').DualEncoderV3
 SpectrumStructureModel=load('v3_spectrum_model_eval',BASE/'model.py').SpectrumStructureModel
 model=DualEncoderV3(SpectrumStructureModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)).cuda().eval()
 state=torch.load(HERE/'selected.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
 corpus=Corpus();gx=np.load(V1/'graph_node_x.npy',mmap_mode='r');ge=np.load(V1/'graph_edge_index.npy',mmap_mode='r');gea=np.load(V1/'graph_edge_attr.npy',mmap_mode='r');gp=np.load(V1/'graph_node_ptr.npy',mmap_mode='r');gep=np.load(V1/'graph_edge_ptr.npy',mmap_mode='r');gfp=np.load(V1/'unique_fp512.npy',mmap_mode='r');cand_ids=np.load(V1/'confirm_candidate_graph_ids.npy');
 emb_path=HERE/'confirm_candidate_embeddings_v3.fp16.npy'
 if emb_path.exists() and np.load(emb_path,mmap_mode='r').shape==(len(cand_ids),256):emb=np.load(emb_path,mmap_mode='r');print('Using cached V3 confirmation embeddings',flush=True)
 else:
  emb=np.lib.format.open_memmap(emb_path,mode='w+',dtype=np.float16,shape=(len(cand_ids),256))
  with torch.inference_mode():
   for st in range(0,len(cand_ids),512):
    ids=cand_ids[st:st+512];batch=graph_batch(ids,gx,ge,gea,gp,gep,gfp)
    with torch.autocast('cuda',dtype=torch.bfloat16):z=model.structure(*batch)
    emb[st:st+len(ids)]=z.float().cpu().numpy().astype(np.float16)
    if st%100000<512:print(f'Encoded confirmation candidate structures {min(st+len(ids),len(cand_ids)):,}/{len(cand_ids):,}',flush=True)
  emb.flush()
 selected=pd.read_parquet(CLASS2/'selected_spectra.parquet');selected=selected[selected.partition.eq('confirm')].sort_values('train_row_index').copy();rows=selected.train_row_index.to_numpy(np.int64);qkeys=selected.metric_key.astype(str).to_numpy();q_by_key={k:np.flatnonzero(qkeys==k) for k in sorted(set(qkeys))}
 zq=np.zeros((len(rows),256),np.float32)
 with torch.inference_mode():
  for st in range(0,len(rows),64):
   ix=rows[st:st+64];inputs=corpus.inputs(ix,device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):z,_,_=model.encode_spectrum_v3(inputs)
   zq[st:st+len(ix)]=z.float().cpu().numpy()
 frame=pd.read_parquet(V1/'confirm_candidate_windows.parquet');emb_ro=np.load(emb_path,mmap_mode='r');out=[]
 for key,g in frame.groupby('query_metric_key',sort=True):
  ck=g.candidate_metric_key.astype(str).to_numpy();gids=g.graph_id.to_numpy(np.int64);loc=np.searchsorted(cand_ids,gids);assert np.all(cand_ids[loc]==gids);cz=np.asarray(emb_ro[loc],np.float32);qidx=q_by_key.get(str(key),np.empty(0,np.int64));assert len(qidx)>0
  raw_parts=[];center_parts=[]
  for qi in qidx:
   q=zq[qi];raw=cz@q;take=min(10,len(raw));top=np.argpartition(-raw,take-1)[:take];centroid=cz[top].mean(0);res=cz[top]-centroid;norm=np.linalg.norm(res,axis=1,keepdims=True);res=np.divide(res,norm,out=np.zeros_like(res),where=norm>1e-12);adjusted=raw.copy();adjusted[top]=raw[top]+GAMMA*(res@q);raw_parts.append(raw);center_parts.append(adjusted)
  out.append(pd.DataFrame({'query_metric_key':str(key),'candidate_metric_key':ck,'graph_id':gids,'dual_v3_raw':np.mean(raw_parts,axis=0),'dual_v3_centered':np.mean(center_parts,axis=0)}))
 scores=pd.concat(out,ignore_index=True);v2=pd.read_parquet(V2/'confirm_candidate_scores_v2.parquet',columns=['query_metric_key','candidate_metric_key','dual_v2_score']);scores=scores.merge(v2,on=['query_metric_key','candidate_metric_key'],validate='one_to_one')
 summaries={};per=[]
 for col in ('dual_v2_score','dual_v3_raw','dual_v3_centered'):
  ranks=[]
  for key,g in scores.groupby('query_metric_key',sort=True):
   ordered=g.sort_values([col,'candidate_metric_key'],ascending=[False,True]).candidate_metric_key.astype(str).tolist();r=ordered.index(str(key))+1 if str(key) in ordered else np.inf;ranks.append(r)
  summaries[col]=rank_metrics(ranks)
 rankmaps={}
 for col,name in [('dual_v2_score','v2'),('dual_v3_raw','v3_raw'),('dual_v3_centered','v3_centered')]:
  mp={}
  for key,g in scores.groupby('query_metric_key',sort=True):
   ordered=g.sort_values([col,'candidate_metric_key'],ascending=[False,True]).candidate_metric_key.astype(str).tolist();mp[str(key)]=ordered.index(str(key))+1 if str(key) in ordered else None
  rankmaps[name]=mp
 keys=sorted(rankmaps['v2']);paired={}
 for name in ('v3_raw','v3_centered'):
  paired[name]={}
  for k in (1,5,25,100):
   a=np.array([rankmaps['v2'][x] is not None and rankmaps['v2'][x]<=k for x in keys]);b=np.array([rankmaps[name][x] is not None and rankmaps[name][x]<=k for x in keys]);paired[name][str(k)]={'gains':int((b&~a).sum()),'losses':int((a&~b).sum()),'both':int((a&b).sum())}
 pred=scores.sort_values(['query_metric_key','dual_v3_raw','candidate_metric_key'],ascending=[True,False,True]).groupby('query_metric_key').head(100).copy();pred['rank']=pred.groupby('query_metric_key').cumcount()+1;pred.to_parquet(HERE/'confirm_ranked_predictions_top100_v3.parquet',index=False,compression='zstd')
 scores.to_parquet(HERE/'confirm_candidate_scores_v3.parquet',index=False,compression='zstd');pd.DataFrame([{'metric_key':k,**{n:rankmaps[n][k] for n in rankmaps}} for k in keys]).to_csv(HERE/'confirm_per_molecule_ranks_v3.csv',index=False)
 mass=int(json.loads((V1/'confirmation_results.json').read_text())['mass_window_truth_coverage']);report={'experiment':'class2_dual_encoder_pubchem_v3','evaluation':'previously inspected 200-molecule confirmation cohort; comparative development only','query_spectra':len(rows),'structures':len(keys),'mass_window_truth_coverage':mass,'candidate_entries':len(scores),'candidate_unique_structures':int(len(cand_ids)),'metrics':summaries,'paired_vs_v2':paired,'top10_centering':{'gamma':GAMMA,'method':'for each query spectrum, rank candidate embeddings by raw V3 cosine; center that spectrum’s top 10 embeddings; add gamma times cosine to normalized centered embeddings to those top 10 only; average candidate scores over query spectra for the molecule','gamma_not_tuned_on_confirmation':True},'same_formula_rank2_5_subset':'See same_formula_v3_error_analysis.json; cohort labels inherited from V2 ranks, descriptive comparative analysis only.','runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),'visible_test_used':False,'final_holdout_used':False}
 (HERE/'confirmation_results_v3.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
 sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'experiments/class2_dual_encoder_pubchem_v2'))
 main()
