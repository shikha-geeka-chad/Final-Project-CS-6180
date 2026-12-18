"""Evaluate V2 on identical full mass-window candidates; save top 100 for stage 2."""
from __future__ import annotations
import importlib.util,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1';BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3';CLASS2=ROOT/'experiments/class2_pubchem_fingerprint_v1'
sys.path.insert(0,str(V3));from data import Corpus
from formula_features import features_from_smiles
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
DualEncoderV2=load('class2_dual_encoder_v2_eval_model',HERE/'model.py').DualEncoderV2
Spec=load('v2_eval_spectrum',BASE/'model.py').SpectrumStructureModel
def graph_batch(ids,node_x,edge_index,edge_attr,node_ptr,edge_ptr,fp):
 xs=[];es=[];eas=[];ng=[];off=0
 for j,g in enumerate(ids):
  a,b=int(node_ptr[g]),int(node_ptr[g+1]);c,d=int(edge_ptr[g]),int(edge_ptr[g+1]);xs.append(np.asarray(node_x[a:b],np.float32));ei=np.asarray(edge_index[:,c:d],np.int64)-a+off
  if ei.size:es.append(ei)
  eas.append(np.asarray(edge_attr[c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
 x=np.concatenate(xs);e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64);ea=np.concatenate(eas);node_graph=np.concatenate(ng)
 return torch.as_tensor(np.asarray(fp[ids],np.float32),device='cuda'),torch.as_tensor(x,device='cuda'),torch.as_tensor(e,device='cuda'),torch.as_tensor(ea,device='cuda'),torch.as_tensor(node_graph,device='cuda'),len(ids)
def summarize(frame,col):
 ranks=[]
 for key,g in frame.groupby('query_metric_key',sort=True):
  order=g.sort_values([col,'candidate_metric_key'],ascending=[False,True]).candidate_metric_key.astype(str).tolist();key=str(key);r=order.index(key)+1 if key in order else np.inf;ranks.append(r)
 a=np.asarray(ranks,float);return {'rank1':int((a==1).sum()),'top5':int((a<=5).sum()),'top25':int((a<=25).sum()),'top100':int((a<=100).sum()),'top1000':int((a<=1000).sum()),'mrr25':float(np.where(a<=25,1/np.maximum(a,1),0).mean())}
def score_fp(prob,bits):
 overlap=bits@prob
 return overlap/np.maximum(float(prob.sum())+bits.sum(axis=1)-overlap,1e-12)
def zscore(values):
 return (values-values.mean())/max(float(values.std()),1e-8)
def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.set_num_threads(8);torch.set_float32_matmul_precision('high');settings=json.loads((V3/'dataset_settings.json').read_text());corpus=Corpus();model=DualEncoderV2(Spec(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)).cuda().eval();state=torch.load(HERE/'selected.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
 gx=np.load(V1/'graph_node_x.npy',mmap_mode='r');ge=np.load(V1/'graph_edge_index.npy',mmap_mode='r');gea=np.load(V1/'graph_edge_attr.npy',mmap_mode='r');gp=np.load(V1/'graph_node_ptr.npy',mmap_mode='r');gep=np.load(V1/'graph_edge_ptr.npy',mmap_mode='r');gfp=np.load(V1/'unique_fp512.npy',mmap_mode='r');cand_ids=np.load(V1/'confirm_candidate_graph_ids.npy');cand_keys=np.load(V1/'confirm_candidate_metric_keys.npy')
 emb_path=HERE/'confirm_candidate_embeddings_v2.fp16.npy';started=time.monotonic()
 if emb_path.exists() and np.load(emb_path,mmap_mode='r').shape==(len(cand_ids),256):
  emb=np.load(emb_path,mmap_mode='r');print('Reusing complete V2 confirmation candidate embedding cache',flush=True)
 else:
  emb=np.lib.format.open_memmap(emb_path,mode='w+',dtype=np.float16,shape=(len(cand_ids),256))
  with torch.inference_mode():
   for st in range(0,len(cand_ids),1024):
    ids=cand_ids[st:st+1024];batch=graph_batch(ids,gx,ge,gea,gp,gep,gfp)
    with torch.autocast('cuda',dtype=torch.bfloat16):z=model.structure(*batch)
    emb[st:st+len(ids)]=z.float().cpu().numpy().astype(np.float16)
    if (st//1024)%200==0:print(f'V2 confirm structure embeddings {min(st+len(ids),len(cand_ids)):,}/{len(cand_ids):,}',flush=True)
  emb.flush()
 selected=pd.read_parquet(CLASS2/'selected_spectra.parquet');selected=selected[selected.partition.eq('confirm')].sort_values('train_row_index').copy();rows=selected.train_row_index.to_numpy(np.int64);qkeys=selected.metric_key.astype(str).to_numpy();bykey={k:np.flatnonzero(qkeys==k) for k in sorted(set(qkeys))}
 zq=np.zeros((len(rows),256),np.float32);fpq=np.zeros((len(rows),512),np.float32);fq=np.zeros((len(rows),12),np.float32)
 with torch.inference_mode():
  for st in range(0,len(rows),64):
   ix=rows[st:st+64];inputs=corpus.inputs(ix,device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):z,fp_logits,f=model.encode_spectrum_v2(inputs)
   zq[st:st+len(ix)]=z.float().cpu().numpy();fpq[st:st+len(ix)]=fp_logits.float().sigmoid().cpu().numpy();fq[st:st+len(ix)]=f.float().cpu().numpy()
 truths=selected.groupby('metric_key',sort=True).size().index.astype(str).tolist();labels=np.load(BASE/'structure_labels.npz');allkeys=labels['metric_key'];smiles=labels['canonical_smiles'];keyidx={str(k):i for i,k in enumerate(allkeys.astype('U14'))}
 formula_target={k:features_from_smiles(str(smiles[keyidx[k]])) for k in truths};formula_pred={k:fq[bykey[k]].mean(axis=0) for k in truths};formula_errors=np.stack([np.abs(formula_pred[k]-formula_target[k]) for k in truths]);scales=np.asarray([np.log1p(100.)]*10+[np.log1p(20.)]*2,dtype=np.float32);pred_count=np.rint(np.expm1(np.maximum(np.stack([formula_pred[k] for k in truths]),0)*scales));true_count=np.rint(np.expm1(np.stack([formula_target[k] for k in truths])*scales));formula_diag={'normalized_descriptor_mae':float(formula_errors.mean()),'element_count_mae_by_symbol':{e:float(formula_errors[:,i].mean()) for i,e in enumerate(('C','H','N','O','P','S','F','Cl','Br','I'))},'ring_count_mae':float(formula_errors[:,10].mean()),'aromatic_ring_count_mae':float(formula_errors[:,11].mean()),'exact_elemental_formula_fraction':float(np.all(pred_count[:,:10]==true_count[:,:10],axis=1).mean()),'exact_all_12_descriptors_fraction':float(np.all(pred_count==true_count,axis=1).mean()),'validation_inputs':'spectra and allowed metadata only; formula labels used only for reported diagnostics'}
 frame=pd.read_parquet(V1/'confirm_candidate_windows.parquet');emb_ro=np.load(emb_path,mmap_mode='r');v1scores=pd.read_parquet(V1/'confirm_candidate_scores.parquet',columns=['query_metric_key','candidate_metric_key','dual_score']);v1scores=v1scores.rename(columns={'dual_score':'dual_v1_score'});out=[]
 for key,g in frame.groupby('query_metric_key',sort=True):
  ck=g.candidate_metric_key.astype(str).to_numpy();gids=g.graph_id.to_numpy(np.int64);ii=np.searchsorted(cand_ids,gids);assert np.all(cand_ids[ii]==gids);cz=np.asarray(emb_ro[ii],np.float32);qidx=bykey[str(key)];dual=np.mean(zq[qidx]@cz.T,axis=0);bits=np.asarray(gfp[gids],np.float32);fp_score=score_fp(fpq[qidx].mean(axis=0),bits);rec=pd.DataFrame({'query_metric_key':str(key),'candidate_metric_key':ck,'graph_id':gids,'dual_v2_score':dual,'fp_aux_v2_score':fp_score})
  for beta in (.25,.50,.75):rec[f'fused_beta_{beta:.2f}']=(1-beta)*zscore(fp_score)+beta*zscore(dual)
  out.append(rec)
 scores=pd.concat(out,ignore_index=True).merge(v1scores,on=['query_metric_key','candidate_metric_key'],validate='one_to_one');metrics={'dual_v1':summarize(scores,'dual_v1_score'),'dual_v2':summarize(scores,'dual_v2_score'),'fp_aux_v2':summarize(scores,'fp_aux_v2_score'),'fused_beta_0.25':summarize(scores,'fused_beta_0.25'),'fused_beta_0.50':summarize(scores,'fused_beta_0.50'),'fused_beta_0.75':summarize(scores,'fused_beta_0.75')}
 # Paired gains/losses at fixed top-k thresholds; do not use confirmation to alter model settings.
 per=[]
 for key,g in scores.groupby('query_metric_key',sort=True):
  r={'metric_key':str(key)}
  for col,name in [('dual_v1_score','v1'),('dual_v2_score','v2')]:
   ordered=g.sort_values([col,'candidate_metric_key'],ascending=[False,True]).candidate_metric_key.astype(str).tolist();r[f'{name}_rank']=ordered.index(str(key))+1 if str(key) in ordered else None
  per.append(r)
 perdf=pd.DataFrame(per);paired={}
 for k in (1,5,25,100):
  a=perdf.v1_rank.le(k);b=perdf.v2_rank.le(k);paired[str(k)]={'gains':int((b&~a).sum()),'losses':int((a&~b).sum()),'both':int((a&b).sum())}
 scores.to_parquet(HERE/'confirm_candidate_scores_v2.parquet',index=False,compression='zstd');perdf.to_csv(HERE/'confirm_per_molecule_ranks_v2.csv',index=False)
 structures=pd.read_parquet(V1/'unique_structures.parquet',columns=['metric_key','canonical_smiles']).drop_duplicates('metric_key').set_index('metric_key').canonical_smiles;top=scores.sort_values(['query_metric_key','dual_v2_score','candidate_metric_key'],ascending=[True,False,True]).groupby('query_metric_key',sort=True).head(100).copy();top['rank']=top.groupby('query_metric_key').cumcount()+1;top['smiles']=top.candidate_metric_key.map(structures);top.to_parquet(HERE/'confirm_ranked_predictions_top100.parquet',index=False,compression='zstd')
 top25=top[top['rank']<=25];top25.to_parquet(HERE/'confirm_ranked_predictions_top25_v2.parquet',index=False,compression='zstd')
 for beta in (.25,.50,.75):
  col=f'fused_beta_{beta:.2f}';fused=scores.sort_values(['query_metric_key',col,'candidate_metric_key'],ascending=[True,False,True]).groupby('query_metric_key',sort=True).head(25).copy();fused['rank']=fused.groupby('query_metric_key').cumcount()+1;fused['smiles']=fused.candidate_metric_key.map(structures);fused.to_parquet(HERE/f'confirm_ranked_predictions_{col}.parquet',index=False,compression='zstd')
 mass_coverage=int(json.loads((V1/'confirmation_results.json').read_text())['mass_window_truth_coverage']);report={'experiment':'class2_dual_encoder_pubchem_v2','evaluation':'previously inspected 200-molecule confirmation cohort; comparative development only','checkpoint_epoch':int(state['epoch']),'query_spectra':len(rows),'structures':len(truths),'mass_window_truth_coverage':mass_coverage,'distinct_candidate_pool_entries':int(len(scores)),'candidate_embedding_unique_structures':int(len(cand_ids)),'metrics':metrics,'paired_v2_vs_v1_dual':paired,'formula_head_diagnostics':formula_diag,'evaluation_runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),'fusion_weights_fixed_without_confirmation_tuning':[0.25,0.50,0.75],'outputs':['confirm_ranked_predictions_top100.parquet','confirm_ranked_predictions_top25_v2.parquet','confirm_ranked_predictions_fused_beta_0.25.parquet','confirm_ranked_predictions_fused_beta_0.50.parquet','confirm_ranked_predictions_fused_beta_0.75.parquet','confirm_candidate_scores_v2.parquet','confirm_per_molecule_ranks_v2.csv']}
 (HERE/'confirmation_results_v2.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
