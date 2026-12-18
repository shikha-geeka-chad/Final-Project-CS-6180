"""Mine same-formula negatives from the V2 cached PubChem candidate universe.

Important: this is a cache-supported lower bound, not an exhaustive 105.9M-row
PubChem scan. See same_formula_candidate_support_audit.json.
"""
from __future__ import annotations
import hashlib,importlib.util,json,sys,time,os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1';V2=ROOT/'experiments/class2_dual_encoder_pubchem_v2';BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3';OLD=ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1'
sys.path.insert(0,str(V3));from data import Corpus

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def graph_batch(ids,nx,ei,ea,np_,ep,fp):
 xs=[];es=[];eas=[];ng=[];off=0
 for j,g in enumerate(ids):
  a,b=int(np_[g]),int(np_[g+1]);c,d=int(ep[g]),int(ep[g+1]);xs.append(np.asarray(nx[a:b],np.float32));e=np.asarray(ei[:,c:d],np.int64)-a+off
  if e.size:es.append(e)
  eas.append(np.asarray(ea[c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
 x=np.concatenate(xs);e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64);eattr=np.concatenate(eas);node_graph=np.concatenate(ng)
 return (torch.as_tensor(np.asarray(fp[ids],np.float32),device='cuda'),torch.as_tensor(x,device='cuda'),torch.as_tensor(e,device='cuda'),torch.as_tensor(eattr,device='cuda'),torch.as_tensor(node_graph,device='cuda'),len(ids))

def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 started=time.monotonic();torch.set_num_threads(8);torch.set_float32_matmul_precision('high');torch.cuda.reset_peak_memory_stats()
 settings=json.loads((V3/'dataset_settings.json').read_text());CorpusModel=load('v3_v2_spectrum_base',BASE/'model.py').SpectrumStructureModel;Dual=load('v3_v2_dual_model',V2/'model.py').DualEncoderV2
 model=Dual(CorpusModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)).cuda().eval();state=torch.load(V2/'selected.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
 corpus=Corpus();labels=np.load(BASE/'structure_labels.npz',allow_pickle=True);label_keys=labels['metric_key'].astype('U14');labels.close();row_sid=np.load(BASE/'row_structure_index.npy',mmap_mode='r');train_rows=np.asarray(corpus.train_indices,dtype=np.int64);fit_sids=np.unique(np.asarray(row_sid[train_rows],np.int32));assert len(fit_sids)==266155
 reserved=set(np.load(OLD/'reserved_identity_keys.npy',mmap_mode='r').astype('U14').tolist());blocked_arr=np.asarray(sorted(reserved),dtype='U14');assert not set(label_keys[fit_sids])&reserved
 graph_keys=np.load(V2/'v2_training_graph_metric_keys.npy',mmap_mode='r').astype('U14');graph_form=np.load(HERE/'v2_graph_exact_formulas.npy',mmap_mode='r');graph_mass=np.load(HERE/'v2_graph_exact_masses.npy',mmap_mode='r');assert len(graph_keys)==len(graph_form)==len(graph_mass)
 assert np.all(graph_keys[:-1]<=graph_keys[1:])
 sample_keys=np.load(V2/'sampled_candidate_metric_keys.npy',mmap_mode='r').astype('U14');pos=np.searchsorted(sample_keys,graph_keys);pub=(pos<len(sample_keys));pub[pub]&=(sample_keys[pos[pub]]==graph_keys[pub]);pub&=~np.isin(graph_keys,blocked_arr)
 pub_gids=np.flatnonzero(pub);assert len(pub_gids)==1761522
 # Embed the full available cached candidate universe with frozen V2 structure tower.
 nx=np.load(V2/'v2_train_node_x.npy',mmap_mode='r');ei=np.load(V2/'v2_train_edge_index.npy',mmap_mode='r');ea=np.load(V2/'v2_train_edge_attr.npy',mmap_mode='r');np_=np.load(V2/'v2_train_node_ptr.npy',mmap_mode='r');ep=np.load(V2/'v2_train_edge_ptr.npy',mmap_mode='r');fp=np.load(V2/'v2_train_fp512.npy',mmap_mode='r')
 emb_path=HERE/'v2_cached_candidate_embeddings.fp16.npy'
 if emb_path.exists() and np.load(emb_path,mmap_mode='r').shape==(len(graph_keys),256):
  emb=np.load(emb_path,mmap_mode='r');print('Reusing cached V2 structure embeddings',flush=True)
 else:
  emb=np.lib.format.open_memmap(emb_path,mode='w+',dtype=np.float16,shape=(len(graph_keys),256))
  with torch.inference_mode():
   for st in range(0,len(graph_keys),512):
    ids=np.arange(st,min(st+512,len(graph_keys)),dtype=np.int64);batch=graph_batch(ids,nx,ei,ea,np_,ep,fp)
    with torch.autocast('cuda',dtype=torch.bfloat16):z=model.structure(*batch)
    emb[st:st+len(ids)]=z.float().cpu().numpy().astype(np.float16)
    if (st//512)%500==0:print(f'V2 cached structure embeddings {min(st+len(ids),len(graph_keys)):,}/{len(graph_keys):,}',flush=True)
 emb.flush()
 # Mean V2 query embedding over every fitting spectrum row of an identity.
 qpath=HERE/'v2_fit_query_mean_embeddings.fp32.npy'
 if qpath.exists() and np.load(qpath,mmap_mode='r').shape==(len(label_keys),256):
  qavg=np.load(qpath,mmap_mode='r');print('Reusing cached V2 mean query embeddings',flush=True)
 else:
  qsum=np.zeros((len(label_keys),256),np.float32);qcount=np.zeros(len(label_keys),np.int32)
  with torch.inference_mode():
   for st in range(0,len(train_rows),192):
    rows=train_rows[st:st+192];sid=np.asarray(row_sid[rows],np.int64);inputs=corpus.inputs(rows,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):z,_,_=model.encode_spectrum_v2(inputs)
    z=z.float().cpu().numpy();np.add.at(qsum,sid,z);np.add.at(qcount,sid,1)
    if (st//192)%3000==0:print(f'V2 query embeddings {min(st+len(rows),len(train_rows)):,}/{len(train_rows):,}',flush=True)
  qavg=qsum/np.maximum(qcount[:,None],1);qnorm=np.linalg.norm(qavg,axis=1,keepdims=True);qavg/=np.maximum(qnorm,1e-12);np.save(qpath,qavg.astype(np.float32))
 # Exact RDKit formulas from neutralized candidate SMILES; one formula group index.
 forms=np.asarray([bytes(x).decode('ascii') for x in graph_form],dtype=object)
 uniq,inv,cnts=np.unique(forms[pub_gids],return_inverse=True,return_counts=True);order=np.argsort(inv,kind='stable');offset=np.concatenate(([0],np.cumsum(cnts)));form_lut={s:i for i,s in enumerate(uniq)}
 target_mass=np.load(OLD/'training_query_neutral_masses.npy',mmap_mode='r');old_neg=np.load(V2/'dual_v2_hard_negative_metric_keys.npy',mmap_mode='r').astype('U14');old_neg_reserved=np.isin(old_neg,blocked_arr)
 negkeys=np.full((len(label_keys),8),b'',dtype='S14');sources=np.zeros((len(label_keys),8),dtype=np.uint8);negscores=np.full((len(label_keys),8),-np.inf,dtype=np.float32);same_counts=np.zeros(len(label_keys),np.uint8);bucket_counts=np.zeros(len(label_keys),np.uint16)
 graph_lookup=lambda keys: np.searchsorted(graph_keys,np.asarray(keys,dtype='U14'))
 fit_keys=label_keys[fit_sids];truth_gid=graph_lookup(fit_keys);assert np.all(graph_keys[truth_gid]==fit_keys)
 mass_order=np.argsort(np.asarray(graph_mass[pub_gids],np.float64));mass_sorted=pub_gids[mass_order];mass_values=np.asarray(graph_mass[mass_sorted],np.float64)
 for num,sid in enumerate(fit_sids):
  truth=str(label_keys[sid]);truth_formula=forms[truth_gid[num]];query_mass=float(target_mass[sid]);tol=query_mass*10e-6
  # Truth and all same-formula candidates share the exact neutral mass after uncharging.
  same=[]
  if abs(float(graph_mass[truth_gid[num]])-query_mass)<=tol:
   gi=form_lut.get(truth_formula)
   if gi is not None:
    cand=pub_gids[order[offset[gi]:offset[gi+1]]];cand=cand[(graph_keys[cand]!=truth)]
    # key-in-sampled-universe is the locally available PubChem presence test; all candidates are globally cached.
    same=cand
  def rank_gids(candidates,formula_mismatch=None,top_n=16):
   if not len(candidates):return np.empty(0,np.int64),np.empty(0,np.float32)
   cand=np.asarray(candidates,np.int64);ok=(graph_keys[cand]!=truth)
   if formula_mismatch is not None:ok &= np.asarray([forms[g]!=truth_formula for g in cand],bool)
   cand=cand[ok]
   if not len(cand):return np.empty(0,np.int64),np.empty(0,np.float32)
   score=np.asarray(emb[cand],np.float32)@qavg[sid]
   take=min(int(top_n),len(cand));part=np.argpartition(-score,take-1)[:take];ix=part[np.lexsort((graph_keys[cand[part]],-score[part]))];return cand[ix],score[ix]
  same_order,same_score=rank_gids(same,top_n=6)
  same=same_order[:6];ss=same_score[:6];same_counts[sid]=len(same)
  lo=np.searchsorted(mass_values,query_mass-tol,'left');hi=np.searchsorted(mass_values,query_mass+tol,'right');bpool=mass_sorted[lo:hi];bucket_counts[sid]=min(len(bpool),65535)
  b_order,b_score=rank_gids(bpool,formula_mismatch=True,top_n=16)
  chosen=[];slot=0
  for g,s in zip(same,ss):
   if int(g) not in chosen:negkeys[sid,slot]=graph_keys[g].encode();sources[sid,slot]=1;negscores[sid,slot]=s;chosen.append(int(g));slot+=1
  # Backfill the first six slots with formula-different in-window candidates.
  b_cursor=0
  while slot<6 and b_cursor<len(b_order):
   g=int(b_order[b_cursor]);s=float(b_score[b_cursor]);b_cursor+=1
   if g in chosen:continue
   negkeys[sid,slot]=graph_keys[g].encode();sources[sid,slot]=2;negscores[sid,slot]=s;chosen.append(g);slot+=1
  # Slot 7: next best different-formula in-window negative.
  while slot<7 and b_cursor<len(b_order):
   g=int(b_order[b_cursor]);s=float(b_score[b_cursor]);b_cursor+=1
   if g in chosen:continue
   negkeys[sid,slot]=graph_keys[g].encode();sources[sid,slot]=3;negscores[sid,slot]=s;chosen.append(g);slot+=1
  # Slot 8: best distinct different-formula negative from the V2 table; if unavailable, continue Bucket B.
  old=old_neg[sid];oi=graph_lookup(old);valid=(old!='')&(oi<len(graph_keys));valid[valid]&=(graph_keys[oi[valid]]==old[valid]);valid &= np.asarray([forms[g]!=truth_formula for g in np.where(valid,oi,0)],bool);valid &= ~old_neg_reserved[sid]
  candidates=oi[valid]
  if len(candidates):
   ordered,sc=rank_gids(candidates,formula_mismatch=True,top_n=8)
  else:ordered=sc=np.empty(0)
  replay_found=False
  for g,s in zip(ordered,sc):
   if int(g) in chosen:continue
   negkeys[sid,slot]=graph_keys[int(g)].encode();sources[sid,slot]=4;negscores[sid,slot]=float(s);chosen.append(int(g));slot+=1;replay_found=True;break
  if not replay_found:
   while slot<8 and b_cursor<len(b_order):
    g=int(b_order[b_cursor]);s=float(b_score[b_cursor]);b_cursor+=1
    if g in chosen:continue
    negkeys[sid,slot]=graph_keys[g].encode();sources[sid,slot]=4;negscores[sid,slot]=s;chosen.append(g);slot+=1
  if (num+1)%10000==0:print(f'Mined {num+1:,}/{len(fit_sids):,}',flush=True)
 np.save(HERE/'v3_hard_negative_metric_keys.npy',negkeys);np.save(HERE/'v3_hard_negative_source.npy',sources);np.save(HERE/'v3_hard_negative_v2_scores.npy',negscores);np.save(HERE/'v3_same_formula_negative_counts.npy',same_counts);np.save(HERE/'v3_mass_window_cache_counts.npy',bucket_counts)
 fit_src=sources[fit_sids];fit_neg=negkeys[fit_sids];fit_same=(fit_src==1).sum(axis=1);nslots=(fit_src>0).sum(axis=1)
 report={'experiment':'class2_dual_encoder_pubchem_v3','mining':'Same-formula top negatives ranked using frozen V2 embeddings; all 266,155 fitting identities considered.','candidate_pool_limit':'Not exhaustive over full PubChem ±10 ppm. Formula filtering/scoring was limited to the 1,761,522 official-key candidates that are both in the existing 128-row V2 sampled PubChem universe and have a cached V2 graph. Exact formulas/masses were calculated from neutralized RDKit structures. Bucket B mass windows use the same cache-supported pool.','fit_identities':len(fit_sids),'fit_spectrum_rows':len(train_rows),'reserved_keys':len(reserved),'fit_identities_with_truth_mass_within_10ppm':int(np.sum(np.abs(np.asarray(graph_mass[truth_gid],np.float64)-np.asarray(target_mass[fit_sids],np.float64))/np.asarray(target_mass[fit_sids],np.float64)*1e6<=10)),'same_formula_negative_counts':{'at_least_1':int((fit_same>=1).sum()),'at_least_6':int((fit_same>=6).sum()),'median':float(np.median(fit_same)),'mean':float(fit_same.mean())},'selected_negative_slots':int((fit_src>0).sum()),'identities_with_8_slots':int((nslots==8).sum()),'identities_with_under_8_slots':int((nslots<8).sum()),'slot_source_counts':{'same_formula_top6':int((fit_src==1).sum()),'bucketB_backfill':int((fit_src==2).sum()),'bucketB_anchor':int((fit_src==3).sum()),'v2_replay_or_bucketB_fallback':int((fit_src==4).sum())},'reserved_negative_collision_count':int(np.isin(fit_neg, np.asarray(sorted(reserved),dtype='S14')).sum()),'positive_collision_count':int(np.any(fit_neg==np.broadcast_to(fit_keys[:,None].astype('S14'),fit_neg.shape),axis=1).sum()),'same_formula_count_per_identity_quantiles':{'p50':float(np.quantile(fit_same,.5)),'p90':int(np.quantile(fit_same,.9)),'p99':int(np.quantile(fit_same,.99))},'elapsed_seconds':time.monotonic()-started,'gpu':torch.cuda.get_device_name(0),'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'inputs':{'v2_checkpoint_sha256':sha(V2/'selected.pt'),'train_sha256':sha(ROOT/'data/train.parquet'),'reserved_sha256':sha(OLD/'reserved_identity_keys.npy'),'graph_cache_sha256':sha(V2/'training_graph_cache_manifest.json') if (V2/'training_graph_cache_manifest.json').exists() else sha(V2/'v2_training_graph_structures.parquet'),'exact_formula_cache_sha256':sha(HERE/'formula_cache_manifest.json')},'outputs':{f:sha(HERE/f) for f in ['v3_hard_negative_metric_keys.npy','v3_hard_negative_source.npy','v3_hard_negative_v2_scores.npy','v3_same_formula_negative_counts.npy','v3_mass_window_cache_counts.npy','v2_cached_candidate_embeddings.fp16.npy','v2_fit_query_mean_embeddings.fp32.npy']}}
 (HERE/'negative_mining_manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
