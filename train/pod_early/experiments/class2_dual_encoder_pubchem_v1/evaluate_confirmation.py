"""Cache full-window molecule embeddings and evaluate dual/fused ranking."""
from __future__ import annotations
import importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1'; V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3'
CLASS2=ROOT/'experiments/class2_pubchem_fingerprint_v1'; SOURCE=ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1'
sys.path.insert(0,str(V3))
from data import Corpus
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
SpectrumStructureModel=load_module('spectrum_structure_model_eval',BASE/'model.py').SpectrumStructureModel
DualEncoder=load_module('dual_encoder_model_eval',HERE/'model.py').DualEncoder
def sha(path):
 import hashlib
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def collate(ids,node_x,edge_index,edge_attr,node_ptr,edge_ptr,fp,device):
 nxs=[]; eis=[]; eas=[]; ng=[];off=0
 for j,g in enumerate(ids):
  a,b=int(node_ptr[g]),int(node_ptr[g+1]);c,d=int(edge_ptr[g]),int(edge_ptr[g+1])
  nxs.append(np.asarray(node_x[a:b],np.float32));ng.append(np.full(b-a,j,np.int64))
  ei=np.asarray(edge_index[:,c:d],np.int64)-a+off
  if ei.size:eis.append(ei)
  eas.append(np.asarray(edge_attr[c:d],np.float32));off+=b-a
 x=np.concatenate(nxs);e=np.concatenate(eis,axis=1) if eis else np.empty((2,0),np.int64);ea=np.concatenate(eas)
 return (torch.as_tensor(np.asarray(fp[ids],np.float32),device=device),torch.as_tensor(x,device=device),torch.as_tensor(e,device=device),torch.as_tensor(ea,device=device),torch.as_tensor(np.concatenate(ng),device=device),len(ids))
def score_fp(prob, bits):
 overlap=bits@prob; return overlap/np.maximum(float(prob.sum())+bits.sum(axis=1)-overlap,1e-12)
def summarize(frame,score_col):
 ranks=[]
 for _,g in frame.groupby('query_metric_key',sort=True):
  order=g.sort_values([score_col,'candidate_metric_key'],ascending=[False,True]); truth=order.candidate_metric_key.astype(str).tolist(); key=str(g.query_metric_key.iloc[0]);r=(truth.index(key)+1) if key in truth else np.inf;ranks.append(r)
 a=np.asarray(ranks,float)
 return {'structures':len(a),'rank1':int((a==1).sum()),'top5':int((a<=5).sum()),'top25':int((a<=25).sum()),'top1000':int((a<=1000).sum()),'mrr25':float(np.where(a<=25,1/np.maximum(a,1),0).mean())}
def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.set_num_threads(8);torch.set_float32_matmul_precision('high')
 settings=json.loads((V3/'dataset_settings.json').read_text());corpus=Corpus()
 spec=SpectrumStructureModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)
 model=DualEncoder(spec).cuda().eval(); state=torch.load(HERE/'selected.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
 graph_keys=np.load(HERE/'unique_metric_keys.npy',mmap_mode='r'); node_x=np.load(HERE/'graph_node_x.npy',mmap_mode='r'); edge_index=np.load(HERE/'graph_edge_index.npy',mmap_mode='r');edge_attr=np.load(HERE/'graph_edge_attr.npy',mmap_mode='r');node_ptr=np.load(HERE/'graph_node_ptr.npy',mmap_mode='r');edge_ptr=np.load(HERE/'graph_edge_ptr.npy',mmap_mode='r');fp=np.load(HERE/'unique_fp512.npy',mmap_mode='r')
 cand_ids=np.load(HERE/'confirm_candidate_graph_ids.npy'); cand_keys=np.load(HERE/'confirm_candidate_metric_keys.npy');assert len(cand_ids)==len(cand_keys)
 embeddings_path=HERE/'confirm_candidate_embeddings.fp16.npy'
 emb=np.lib.format.open_memmap(embeddings_path,mode='w+',dtype=np.float16,shape=(len(cand_ids),256))
 started=time.monotonic()
 with torch.inference_mode():
  for st in range(0,len(cand_ids),1024):
   ids=cand_ids[st:st+1024]
   batch=collate(ids,node_x,edge_index,edge_attr,node_ptr,edge_ptr,fp,'cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):z=model.structure(*batch[:5],batch[5])
   emb[st:st+len(ids)]=z.cpu().numpy().astype(np.float16)
   if (st//1024)%100==0: print(f'candidate graph embeddings {min(st+len(ids),len(cand_ids)):,}/{len(cand_ids):,}',flush=True)
 emb.flush()
 # Encode all query spectra twice: the unchanged source checkpoint gives the
 # exact 0.05848 FP comparator; the trained tower supplies current auxiliary FP
 # and spectrum embeddings. All spectra are independently scored then averaged.
 selected=pd.read_parquet(CLASS2/'selected_spectra.parquet'); selected=selected[selected.partition.eq('confirm')].sort_values('train_row_index').copy()
 rows=selected.train_row_index.to_numpy(np.int64); row_keys=selected.metric_key.astype(str).to_numpy(); groups={k:np.flatnonzero(row_keys==k) for k in sorted(set(row_keys))}
 source_model=SpectrumStructureModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16).cuda().eval()
 source_state=torch.load(SOURCE/'selected.pt',map_location='cpu',weights_only=False); source_model.load_state_dict(source_state['model'])
 pretrained_fp=np.zeros((len(rows),512),np.float32); current_fp=np.zeros_like(pretrained_fp); query_z=np.zeros((len(rows),256),np.float32)
 with torch.inference_mode():
  for st in range(0,len(rows),64):
   ix=rows[st:st+64];inputs=corpus.inputs(ix,device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):
    source_out=source_model(*inputs); z,logits=model.encode_spectrum(inputs)
   pretrained_fp[st:st+len(ix)]=source_out['fingerprint_logits'].float().sigmoid().cpu().numpy()
   current_fp[st:st+len(ix)]=logits.float().sigmoid().cpu().numpy();query_z[st:st+len(ix)]=z.float().cpu().numpy()
 candidate_df=pd.read_parquet(HERE/'confirm_candidate_windows.parquet')
 out=[];emb_ro=np.load(embeddings_path,mmap_mode='r')
 graph_id_by_key={k.decode('ascii'):int(g) for k,g in zip(cand_keys,cand_ids)}
 for key,g in candidate_df.groupby('query_metric_key',sort=True):
  ckeys=g.candidate_metric_key.astype(str).to_numpy(); gids=g.graph_id.to_numpy(np.int64)
  idx=np.searchsorted(cand_ids,gids);assert np.all(cand_ids[idx]==gids)
  cz=np.asarray(emb_ro[idx],np.float32); cbits=np.asarray(fp[gids],np.float32)
  qix=groups[str(key)]; pf=pretrained_fp[qix].mean(axis=0); cf=current_fp[qix].mean(axis=0)
  score_pre=score_fp(pf,cbits);score_aux=score_fp(cf,cbits)
  dual=np.mean(query_z[qix]@cz.T,axis=0)
  def zscore(s): return (s-s.mean())/max(float(s.std()),1e-8)
  pz=zscore(score_aux);dz=zscore(dual)
  rec=pd.DataFrame({'query_metric_key':str(key),'candidate_metric_key':ckeys,'graph_id':gids,'fp_baseline_score':score_pre,'fp_aux_score':score_aux,'dual_score':dual})
  for beta in (.25,.50,.75):rec[f'fused_beta_{beta:.2f}']=(1-beta)*pz+beta*dz
  out.append(rec)
  if len(out)%20==0:print(f'scored {len(out)}/200 windows',flush=True)
 all_scores=pd.concat(out,ignore_index=True)
 # Add canonical output SMILES only for the 25 returned structures per mode.
 structures=pd.read_parquet(HERE/'unique_structures.parquet',columns=['metric_key','canonical_smiles']).drop_duplicates('metric_key').set_index('metric_key').canonical_smiles
 result={};ranks=[]
 for name in ['fp_baseline_score','fp_aux_score','dual_score','fused_beta_0.25','fused_beta_0.50','fused_beta_0.75']:
  result[name]=summarize(all_scores,name)
  top=all_scores.sort_values(['query_metric_key',name,'candidate_metric_key'],ascending=[True,False,True]).groupby('query_metric_key',sort=True).head(25).copy()
  top['rank']=top.groupby('query_metric_key').cumcount()+1;top['smiles']=top.candidate_metric_key.map(structures)
  top.to_parquet(HERE/f'confirm_top25_{name}.parquet',index=False,compression='zstd')
  ranks.append(top.assign(method=name))
 pd.concat(ranks,ignore_index=True).to_parquet(HERE/'confirm_ranked_predictions_top25.parquet',index=False,compression='zstd')
 per=[]
 for key,g in all_scores.groupby('query_metric_key',sort=True):
  truth=str(key); rec={'metric_key':truth}
  for name in result:
   order=g.sort_values([name,'candidate_metric_key'],ascending=[False,True]).candidate_metric_key.astype(str).tolist()
   rank=order.index(truth)+1 if truth in order else None;rec[f'{name}_rank']=rank
  per.append(rec)
 pd.DataFrame(per).to_csv(HERE/'confirm_per_molecule_ranks.csv',index=False)
 all_scores.to_parquet(HERE/'confirm_candidate_scores.parquet',index=False,compression='zstd')
 mass_cov=int(pd.read_csv(SOURCE/'rankings/selected_confirm/candidate_rank_metadata.csv').truth_in_window.sum())
 report={'experiment':'class2_dual_encoder_pubchem_v1','evaluation':'previously inspected 200-molecule confirmation cohort; comparative development result, not untouched validation','checkpoint_epoch':state['epoch'],'structures':len(per),'mass_window_truth_coverage':mass_cov,'candidate_structures_total':int(len(all_scores)),'candidate_embedding_cache':embeddings_path.name,'candidate_embeddings_unique':int(len(cand_ids)),'candidate_embedding_dtype':'float16','fp_baseline_comparator':'unchanged clean hard-negative V1 selected checkpoint; expected to reproduce MRR 0.0584844286','metrics':result,'runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'gpu':torch.cuda.get_device_name(0),'outputs':['confirm_per_molecule_ranks.csv','confirm_ranked_predictions_top25.parquet','confirm_candidate_scores.parquet']}
 (HERE/'confirmation_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
