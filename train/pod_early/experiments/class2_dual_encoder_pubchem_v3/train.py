"""Warm-start V2 and train on same-formula hard negatives with a residual loss."""
from __future__ import annotations
import hashlib,importlib.util,json,math,random,sys,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;V2=ROOT/'experiments/class2_dual_encoder_pubchem_v2';BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3';OLD=ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1'
sys.path.insert(0,str(V3));from data import Corpus

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
Dual=load('class2_dual_encoder_v3',HERE/'model.py').DualEncoderV3
Spec=load('v3_spectrum_model',BASE/'model.py').SpectrumStructureModel
SEED=20261108;EPOCHS=3;BATCH=192;K=8;MARGIN=.02;LAMBDA_RES=.5;LAMBDA_BATCH=.1;LAMBDA_FP=.05;TAU_RES=.07;SAVE_EVERY=500

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def collate(ids,cache,device='cuda'):
 ids=np.asarray(ids,dtype=np.int64);unique,inverse=np.unique(ids,return_inverse=True);xs=[];es=[];eas=[];ng=[];off=0
 for j,g in enumerate(unique):
  a,b=int(cache['node_ptr'][g]),int(cache['node_ptr'][g+1]);c,d=int(cache['edge_ptr'][g]),int(cache['edge_ptr'][g+1]);xs.append(np.asarray(cache['node_x'][a:b],np.float32));edge=np.asarray(cache['edge_index'][:,c:d],np.int64)-a+off
  if edge.size:es.append(edge)
  eas.append(np.asarray(cache['edge_attr'][c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
 x=np.concatenate(xs);edge=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64);eattr=np.concatenate(eas);node_graph=np.concatenate(ng)
 return (torch.as_tensor(np.asarray(cache['fp'][unique],np.float32),device=device),torch.as_tensor(x,device=device),torch.as_tensor(edge,device=device),torch.as_tensor(eattr,device=device),torch.as_tensor(node_graph,device=device),len(unique),torch.as_tensor(inverse,device=device))

def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 torch.set_num_threads(8);torch.set_float32_matmul_precision('high');random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.cuda.reset_peak_memory_stats()
 corpus=Corpus();lab=np.load(BASE/'structure_labels.npz',allow_pickle=True);label_keys=lab['metric_key'].astype('U14');label_fp=lab['fingerprint'];lab.close();row_sid=np.load(BASE/'row_structure_index.npy',mmap_mode='r');train_rows=np.asarray(corpus.train_indices,dtype=np.int64);train_sids=np.unique(np.asarray(row_sid[train_rows],np.int32));assert (len(train_rows),len(train_sids))==(2_337_266,266_155)
 neg_keys=np.load(HERE/'v3_hard_negative_metric_keys.npy',mmap_mode='r');neg_source=np.load(HERE/'v3_hard_negative_source.npy',mmap_mode='r');reserved=set(np.load(OLD/'reserved_identity_keys.npy',mmap_mode='r').astype('U14').tolist());fit=set(label_keys[train_sids].tolist());assert not fit&reserved
 valid=(neg_source>0)&(neg_keys!=b'');assert neg_keys.shape==(len(label_keys),K) and neg_source.shape==neg_keys.shape
 assert not (set(neg_keys[valid].astype('U14').tolist())&reserved)
 assert not np.any(neg_keys[valid]==np.broadcast_to(label_keys[:,None].astype('S14'),neg_keys.shape)[valid])
 # Verify formula-only first six slots; later slots are distinct formula-different anchors.
 assert not np.any((neg_source==1)&(neg_keys==b''))
 graph_keys=np.load(V2/'v2_training_graph_metric_keys.npy',mmap_mode='r');cache={n:np.load(V2/f'v2_train_{n}.npy',mmap_mode='r') for n in ('node_x','edge_index','edge_attr','node_ptr','edge_ptr','fp512')};cache['fp']=cache.pop('fp512')
 def lookup(keys):
  keys=np.asarray(keys,dtype='S14');ix=np.searchsorted(graph_keys,keys)
  if np.any(ix>=len(graph_keys)) or not np.array_equal(graph_keys[ix],keys):raise ValueError('Selected training structure lacks a graph cache row')
  return ix
 pos_gid=lookup(label_keys[train_sids]);neg_gid=np.zeros((len(label_keys),K),np.int64)
 for j in range(K):
  ok=valid[:,j]
  if ok.any():neg_gid[ok,j]=lookup(neg_keys[ok,j])
 settings=json.loads((V3/'dataset_settings.json').read_text());model=Dual(Spec(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)).cuda()
 state=torch.load(V2/'selected.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'],strict=True)
 config={'experiment':'class2_dual_encoder_pubchem_v3','initialized_from':str(V2/'selected.pt'),'source_checkpoint_sha256':sha(V2/'selected.pt'),'train_sha256':sha(ROOT/'data/train.parquet'),'split_sha256':sha(V3/'split_freeze.json'),'reserved_keys_sha256':sha(OLD/'reserved_identity_keys.npy'),'negative_mining_manifest_sha256':sha(HERE/'negative_mining_manifest.json'),'training_graph_manifest_sha256':sha(V2/'training_graph_cache_manifest.json') if (V2/'training_graph_cache_manifest.json').exists() else sha(V2/'v2_training_graph_structures.parquet'),'fit_structures':len(train_sids),'fit_spectra_each_epoch':len(train_rows),'eligible_rows_per_epoch':'all rows in Corpus.train_indices, shuffled once; assert no duplicate/missing row indices','reserved_fit_identity_intersection':0,'negative_pool_scope':'1,761,522 cache-supported PubChem official-key candidates in the existing V2 128-sample union, not full 105.9M PubChem; see negative_mining_manifest.json','negative_slots':int(valid.sum()),'negative_source_codes':{'1':'same-formula V2 top impostor','2':'different-formula Bucket B backfill into first six positions','3':'different-formula Bucket B anchor','4':'different-formula V2 replay anchor or Bucket B fallback'},'architecture':'V2 SpectrumStructureModel and GINE structure tower, warm-started without architecture changes','epochs':EPOCHS,'batch_size':BATCH,'optimizer':'AdamW','learning_rate_start':1.5e-4,'learning_rate_end':1e-5,'schedule':'single cosine decay across all three epochs','margin':MARGIN,'loss':'margin InfoNCE + 0.5 mean-centered same-formula residual InfoNCE + 0.1 in-batch InfoNCE + 0.05 fingerprint BCE','residual_center':'positive plus only actual source-1 same-formula negative embeddings for each training instance; residual vectors L2-normalized after subtracting mean','residual_temperature':TAU_RES,'inbatch_duplicate_policy':'mask other rows with the same official key','formula_head':'V2 formula head is retained from checkpoint but receives no V3 loss; V3 follows specified fingerprint auxiliary only','visible_test_used':False,'confirmation_used_for_fit_or_checkpoint_selection':False,'final_holdout_used':False,'seed':SEED}
 cfgp=HERE/'train_config.json';cfgp.write_text(json.dumps(config,indent=2)+'\n')
 optimizer=torch.optim.AdamW(model.parameters(),lr=1.5e-4,weight_decay=.01,fused=True);steps=math.ceil(len(train_rows)/BATCH);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps*EPOCHS,eta_min=1e-5)
 latest=HERE/'latest.pt';history=[];start_epoch=1;cursor=0;step=0
 if latest.exists():
  s=torch.load(latest,map_location='cpu',weights_only=False);assert s['config_sha256']==sha(cfgp);model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler']);history=s['history'];start_epoch=s['epoch'];cursor=s['cursor'];step=s['step'];torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng']);np.random.set_state(s['numpy_rng']);random.setstate(s['python_rng']);print(f'Resuming epoch {start_epoch}, batch {cursor}',flush=True)
 started=time.monotonic();print(f'V3 training all {len(train_sids):,} fitting identities / {len(train_rows):,} spectra per epoch; valid negative slots={int(valid.sum()):,}; same-formula weight=0.5, batch={BATCH}',flush=True)
 for epoch in range(start_epoch,EPOCHS+1):
  rng=np.random.default_rng(SEED+epoch);order=rng.permutation(train_rows);assert len(order)==len(train_rows) and len(np.unique(order))==len(order) and np.array_equal(np.sort(order),np.sort(train_rows));model.train();sums=np.zeros(5,np.float64);seen=0
  for bi,st in enumerate(range(0,len(order),BATCH)):
   if epoch==start_epoch and bi<cursor:continue
   ix=order[st:st+BATCH];sid=np.asarray(row_sid[ix],np.int64);v=valid[sid];same_np=neg_source[sid]==1;p_gid=pos_gid[np.searchsorted(train_sids,sid)];n_gid=neg_gid[sid]
   flat=np.concatenate((p_gid,n_gid.reshape(-1)));fpbits,nx,ei,ea,node_graph,ng,inverse=collate(flat,cache);nm=len(ix);inputs=corpus.inputs(ix,device='cuda')
   optimizer.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):z,fp_logits,_=model.encode_spectrum_v3(inputs);zm=model.structure(fpbits,nx,ei,ea,node_graph,ng)
   pos_z=zm[inverse[:nm]];neg_z=zm[inverse[nm:]].reshape(nm,K,-1)
   with torch.autocast('cuda',enabled=False):
    temp=model.temperature();pos_cos=(z.float()*pos_z.float()).sum(-1);pos_logit=(pos_cos-MARGIN)/temp;neg_logits=(z.float()[:,None,:]*neg_z.float()).sum(-1)/temp;valid_t=torch.as_tensor(v,device='cuda');neg_logits=neg_logits.masked_fill(~valid_t,-torch.inf);lhard=F.cross_entropy(torch.cat((pos_logit[:,None],neg_logits),dim=1),torch.zeros(nm,dtype=torch.long,device='cuda'))
    smask=torch.as_tensor(same_np,device='cuda');scount=smask.sum(-1);center=(pos_z.float()+(neg_z.float()*smask[...,None]).sum(1))/(1+scount[:,None]).float();rpos=F.normalize(pos_z.float()-center,dim=-1);rneg=F.normalize(neg_z.float()-center[:,None,:],dim=-1);rpos_logit=(z.float()*rpos).sum(-1)/TAU_RES;rneg_logit=(z.float()[:,None,:]*rneg).sum(-1)/TAU_RES;rneg_logit=rneg_logit.masked_fill(~smask,-torch.inf);rlogits=torch.cat((rpos_logit[:,None],rneg_logit),dim=1);rper=F.cross_entropy(rlogits,torch.zeros(nm,dtype=torch.long,device='cuda'),reduction='none');active=scount>0;lres=rper[active].mean() if active.any() else rper.mean()*0.0
    bl=(z.float()@pos_z.float().T)/temp;keys=label_keys[sid];dup=torch.as_tensor(keys[:,None]==keys[None,:],device='cuda');dup.fill_diagonal_(False);bl=bl.masked_fill(dup,-torch.inf);lbatch=F.cross_entropy(bl,torch.arange(nm,device='cuda'))
    yfp=torch.as_tensor(np.asarray(label_fp[sid],np.float32),device='cuda');lfp=F.binary_cross_entropy_with_logits(fp_logits.float(),yfp);loss=lhard+LAMBDA_RES*lres+LAMBDA_BATCH*lbatch+LAMBDA_FP*lfp
   if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite V3 loss at epoch={epoch} batch={bi}')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step();step+=1;cursor=bi+1;seen+=nm;sums+=np.array([float(lhard.detach()),float(lres.detach()),float(lbatch.detach()),float(lfp.detach()),float(loss.detach())])*nm
   if step%SAVE_EVERY==0:
    history.append({'epoch':epoch,'batch':bi+1,'seen':seen,'hard':sums[0]/seen,'residual':sums[1]/seen,'batch_loss':sums[2]/seen,'fp':sums[3]/seen,'total':sums[4]/seen,'temperature':float(temp.detach()),'residual_active_fraction':float(active.float().mean())})
    tmp=latest.with_suffix('.pt.tmp');torch.save({'config_sha256':sha(cfgp),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'cursor':bi+1,'step':step,'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},tmp);tmp.replace(latest)
    print(f'epoch={epoch} step={step} seen={seen:,}/{len(train_rows):,} loss={sums[4]/seen:.4f} hard={sums[0]/seen:.4f} residual={sums[1]/seen:.4f} batch={sums[2]/seen:.4f} fp={sums[3]/seen:.4f} tau={float(temp.detach()):.4f}',flush=True)
  summary={'epoch':epoch,'seen':seen,'hard':sums[0]/seen,'residual':sums[1]/seen,'batch_loss':sums[2]/seen,'fp':sums[3]/seen,'total':sums[4]/seen,'temperature':float(model.temperature().detach()),'selected':epoch==EPOCHS};history.append(summary);torch.save({'model':model.state_dict(),'epoch':epoch,'history':history},HERE/f'epoch_{epoch}.pt');cursor=0
  next_epoch=epoch+1;tmp=latest.with_suffix('.pt.tmp');torch.save({'config_sha256':sha(cfgp),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':next_epoch,'cursor':0,'step':step,'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},tmp);tmp.replace(latest);print(f'Completed V3 epoch {epoch}: {summary}',flush=True)
 (HERE/'training_history.json').write_text(json.dumps(history,indent=2)+'\n');torch.save({'model':model.state_dict(),'epoch':EPOCHS,'history':history},HERE/'selected.pt');(HERE/'training_runtime.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'device':torch.cuda.get_device_name(0)},indent=2)+'\n')
if __name__=='__main__':main()
