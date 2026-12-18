"""Warm-start Dual Encoder V1 and train margin-hard V2 with formula labels."""
from __future__ import annotations
import hashlib,json,math,random,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1';BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3';OLD=ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1'
sys.path.insert(0,str(V3));from data import Corpus
import importlib.util
_v2_spec=importlib.util.spec_from_file_location('class2_dual_encoder_v2_model',HERE/'model.py');_v2_module=importlib.util.module_from_spec(_v2_spec);sys.modules[_v2_spec.name]=_v2_module;_v2_spec.loader.exec_module(_v2_module);DualEncoderV2=_v2_module.DualEncoderV2
_spec=importlib.util.spec_from_file_location('v2_base_spectrum_model',BASE/'model.py');_bm=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=_bm;_spec.loader.exec_module(_bm);SpectrumStructureModel=_bm.SpectrumStructureModel
SEED=20261106;EPOCHS=3;BATCH=192;K=8;MARGIN=.03;LAMBDA_BATCH=.2;LAMBDA_FP=.05;LAMBDA_FORMULA=1.0;SAVE_EVERY=500
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def collate(ids,cache,device):
 ids=np.asarray(ids,dtype=np.int64);unique,inverse=np.unique(ids,return_inverse=True);xs=[];es=[];eas=[];ng=[];off=0
 for j,g in enumerate(unique):
  a,b=int(cache['node_ptr'][g]),int(cache['node_ptr'][g+1]);c,d=int(cache['edge_ptr'][g]),int(cache['edge_ptr'][g+1]);xs.append(np.asarray(cache['node_x'][a:b],np.float32));ei=np.asarray(cache['edge_index'][:,c:d],np.int64)-a+off
  if ei.size:es.append(ei)
  eas.append(np.asarray(cache['edge_attr'][c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
 x=np.concatenate(xs);e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64);ea=np.concatenate(eas);node_graph=np.concatenate(ng)
 return (torch.as_tensor(np.asarray(cache['fp'][unique],np.float32),device=device),torch.as_tensor(x,device=device),torch.as_tensor(e,device=device),torch.as_tensor(ea,device=device),torch.as_tensor(node_graph,device=device),len(unique),torch.as_tensor(inverse,device=device),torch.as_tensor(np.asarray(cache['formula'][unique],np.float32),device=device))
def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 torch.set_num_threads(8);torch.set_float32_matmul_precision('high');random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.cuda.reset_peak_memory_stats()
 corpus=Corpus();lab=np.load(BASE/'structure_labels.npz');label_keys=lab['metric_key'];label_fp=lab['fingerprint'];lab.close();row_sid=np.load(BASE/'row_structure_index.npy',mmap_mode='r');train_rows=np.asarray(corpus.train_indices,dtype=np.int64);train_sids=np.unique(np.asarray(row_sid[train_rows],dtype=np.int32));assert (len(train_rows),len(train_sids))==(2_337_266,266_155)
 neg_keys=np.load(HERE/'dual_v2_hard_negative_metric_keys.npy',mmap_mode='r');neg_source=np.load(HERE/'dual_v2_hard_negative_source.npy',mmap_mode='r');reserved=set(np.load(OLD/'reserved_identity_keys.npy',mmap_mode='r').astype('U14').tolist());fit=set(label_keys[train_sids].astype('U14').tolist())
 assert not fit&reserved and np.all(neg_keys.shape==(len(label_keys),K));valid=(neg_source>0)&(neg_keys!=b'');assert not (set(neg_keys[valid].astype('U14').tolist())&reserved);assert not np.any(neg_keys[valid]==np.broadcast_to(label_keys[:,None].astype('S14'),neg_keys.shape)[valid])
 graph_keys=np.load(HERE/'v2_training_graph_metric_keys.npy',mmap_mode='r');cache={n:np.load(HERE/f'v2_train_{n}.npy',mmap_mode='r') for n in ('node_x','edge_index','edge_attr','node_ptr','edge_ptr','fp512','formula12')}
 cache['fp']=cache.pop('fp512');cache['formula']=cache.pop('formula12')
 def lookup(keys):
  keys=np.asarray(keys,dtype='S14');ix=np.searchsorted(graph_keys,keys)
  if np.any(ix>=len(graph_keys)) or not np.array_equal(graph_keys[ix],keys):raise ValueError('Required V2 training graph missing')
  return ix
 pos_gid=lookup(label_keys[train_sids]);neg_gid=np.zeros((len(label_keys),K),dtype=np.int64)
 for j in range(K):
  ok=valid[:,j]
  if ok.any():neg_gid[ok,j]=lookup(neg_keys[ok,j])
 settings=json.loads((V3/'dataset_settings.json').read_text());spec=SpectrumStructureModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16);model=DualEncoderV2(spec).cuda()
 src=torch.load(V1/'selected.pt',map_location='cpu',weights_only=False);missing,unexpected=model.load_state_dict(src['model'],strict=False);assert not unexpected and all(k.startswith('formula_head.') for k in missing),(missing,unexpected)
 config={'experiment':'class2_dual_encoder_pubchem_v2','source_checkpoint':str(V1/'selected.pt'),'source_checkpoint_sha256':sha(V1/'selected.pt'),'data_sha256':sha(ROOT/'data/train.parquet'),'split_sha256':sha(V3/'split_freeze.json'),'reserved_keys_sha256':sha(OLD/'reserved_identity_keys.npy'),'negative_manifest_sha256':sha(HERE/'negative_mining_manifest.json'),'training_graph_cache_sha256':sha(HERE/'training_graph_cache_manifest.json'),'fit_structures':len(train_sids),'fit_spectra_each_epoch':len(train_rows),'negative_slots':int(valid.sum()),'negative_layout':'up to six highest V1 dual cosine negatives plus two distinct clean V1 fingerprint-negative replays; shortfalls filled from next V1 dual negatives','epochs':EPOCHS,'batch_size':BATCH,'optimizer':'AdamW','learning_rate_start':2e-4,'learning_rate_end':1e-5,'schedule':'single cosine decay across all three epochs','margin':MARGIN,'temperature':'warm-started from V1 learned temperature, clamped [0.02,0.20]','loss':'margin-hard InfoNCE + 0.2 in-batch InfoNCE + 0.05 fingerprint BCE + 1.0 formula/ring SmoothL1','formula_target':'12 normalized log1p descriptors: C,H,N,O,P,S,F,Cl,Br,I, total rings, aromatic rings','formula_normalization':'log1p(element count)/log1p(100); log1p(ring count)/log1p(20)','reserved_keys':len(reserved),'visible_test_used':False,'final_holdout_used':False,'confirmation_used_for_fit_or_checkpoint_selection':False,'seed':SEED}
 cfgp=HERE/'train_config.json';cfgp.write_text(json.dumps(config,indent=2)+'\n')
 optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True);steps=math.ceil(len(train_rows)/BATCH);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps*EPOCHS,eta_min=1e-5)
 latest=HERE/'latest.pt';history=[];start_epoch=1;cursor=0;step=0
 if latest.exists():
  s=torch.load(latest,map_location='cpu',weights_only=False);assert s['config_sha256']==sha(cfgp);model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler']);history=s['history'];start_epoch=s['epoch'];cursor=s['cursor'];step=s['step'];torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng']);np.random.set_state(s['numpy_rng']);random.setstate(s['python_rng']);print(f'Resuming epoch {start_epoch}, batch {cursor}',flush=True)
 started=time.monotonic();print(f'V2 training {len(train_sids):,} structures, {len(train_rows):,} spectra/epoch, {valid.sum():,} negative slots; batch={BATCH}, K={K}',flush=True)
 for epoch in range(start_epoch,EPOCHS+1):
  rng=np.random.default_rng(SEED+epoch);order=rng.permutation(train_rows);assert len(order)==len(train_rows) and len(np.unique(order))==len(order);model.train();sums=np.zeros(5,np.float64);seen=0
  for bi,st in enumerate(range(0,len(order),BATCH)):
   if epoch==start_epoch and bi<cursor:continue
   ix=order[st:st+BATCH];sid=np.asarray(row_sid[ix],np.int64);v=valid[sid];p_gid=pos_gid[np.searchsorted(train_sids,sid)];n_gid=neg_gid[sid]
   # Each fitting spectrum has the same identity-level positives and mined negatives.
   flat=np.concatenate((p_gid,n_gid.reshape(-1)));fpbits,nx,ei,ea,node_graph,ng,inverse,formula=collate(flat,cache,'cuda');nm=len(ix);inputs=corpus.inputs(ix,device='cuda')
   optimizer.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):z,fp_logits,formula_pred=model.encode_spectrum_v2(inputs);zm=model.structure(fpbits,nx,ei,ea,node_graph,ng)
   pos_z=zm[inverse[:nm]];neg_z=zm[inverse[nm:]].reshape(nm,K,-1)
   with torch.autocast('cuda',enabled=False):
    temp=model.temperature();pos_cos=(z.float()*pos_z.float()).sum(-1);pos_logit=(pos_cos-MARGIN)/temp;neg_logits=(z.float()[:,None,:]*neg_z.float()).sum(-1)/temp;neg_logits=neg_logits.masked_fill(~torch.as_tensor(v,device='cuda'),-torch.inf);lhard=F.cross_entropy(torch.cat((pos_logit[:,None],neg_logits),dim=1),torch.zeros(nm,dtype=torch.long,device='cuda'))
    bl=(z.float()@pos_z.float().T)/temp;keys=label_keys[sid].astype('U14');dup=torch.as_tensor(keys[:,None]==keys[None,:],device='cuda');dup.fill_diagonal_(False);bl=bl.masked_fill(dup,-torch.inf);lbatch=F.cross_entropy(bl,torch.arange(nm,device='cuda'))
    yfp=torch.as_tensor(np.asarray(label_fp[sid],np.float32),device='cuda');lfp=F.binary_cross_entropy_with_logits(fp_logits.float(),yfp)
    yformula=formula[inverse[:nm]].float();lformula=F.smooth_l1_loss(formula_pred.float(),yformula)
    loss=lhard+LAMBDA_BATCH*lbatch+LAMBDA_FP*lfp+LAMBDA_FORMULA*lformula
   if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite V2 loss at epoch {epoch}, batch {bi}')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step();step+=1;cursor=bi+1;seen+=nm;sums+=np.array([float(lhard.detach()),float(lbatch.detach()),float(lfp.detach()),float(lformula.detach()),float(loss.detach())])*nm
   if step%SAVE_EVERY==0:
    history.append({'epoch':epoch,'batch':bi+1,'seen':seen,'hard':sums[0]/seen,'batch_loss':sums[1]/seen,'fp':sums[2]/seen,'formula':sums[3]/seen,'total':sums[4]/seen,'temperature':float(temp.detach())})
    tmp=latest.with_suffix('.pt.tmp');torch.save({'config_sha256':sha(cfgp),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'cursor':bi+1,'step':step,'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},tmp);tmp.replace(latest);print(f'epoch={epoch} step={step} rows={seen:,} total={sums[4]/seen:.4f} hard={sums[0]/seen:.4f} batch={sums[1]/seen:.4f} fp={sums[2]/seen:.4f} formula={sums[3]/seen:.4f}',flush=True)
  summary={'epoch':epoch,'seen':seen,'hard':sums[0]/seen,'batch_loss':sums[1]/seen,'fp':sums[2]/seen,'formula':sums[3]/seen,'total':sums[4]/seen,'temperature':float(model.temperature().detach())};history.append(summary);torch.save({'model':model.state_dict(),'epoch':epoch,'history':history},HERE/f'epoch_{epoch}.pt');cursor=0
  next_epoch=epoch+1;tmp=latest.with_suffix('.pt.tmp');torch.save({'config_sha256':sha(cfgp),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':next_epoch,'cursor':0,'step':step,'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},tmp);tmp.replace(latest);print(f'Completed V2 epoch {epoch}: {summary}',flush=True)
 (HERE/'training_history.json').write_text(json.dumps(history,indent=2)+'\n');torch.save({'model':model.state_dict(),'epoch':EPOCHS,'history':history},HERE/'selected.pt');(HERE/'training_runtime.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'device':torch.cuda.get_device_name(0)},indent=2)+'\n')
if __name__=='__main__':main()
