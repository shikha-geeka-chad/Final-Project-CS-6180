"""One-epoch NP-balanced V3 fine-tune against non-COCONUT PubChem isomers."""
from __future__ import annotations
import hashlib,importlib.util,json,math,random,sys,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
V2=ROOT/'experiments/class2_dual_encoder_pubchem_v2';V3=ROOT/'experiments/class2_dual_encoder_pubchem_v3'
BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V3DATA=ROOT/'experiments/spectrum_smiles_group_supervision_v3'
SEED=20261110;EPOCHS=1;BATCH=192;K=6;MARGIN=.02;LAMBDA_RES=.5;LAMBDA_BATCH=.1;LAMBDA_FP=.05;TAU_RES=.07;SAVE_EVERY=500

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def collate(ids,cache,device='cuda'):
 ids=np.asarray(ids,dtype=np.int64);unique,inverse=np.unique(ids,return_inverse=True);xs=[];es=[];eas=[];ng=[];off=0
 for j,g in enumerate(unique):
  a,b=int(cache['node_ptr'][g]),int(cache['node_ptr'][g+1]);c,d=int(cache['edge_ptr'][g]),int(cache['edge_ptr'][g+1])
  xs.append(np.asarray(cache['node_x'][a:b],np.float32));edge=np.asarray(cache['edge_index'][:,c:d],np.int64)-a+off
  if edge.size:es.append(edge)
  eas.append(np.asarray(cache['edge_attr'][c:d],np.float32));ng.append(np.full(b-a,j,np.int64));off+=b-a
 x=np.concatenate(xs);edge=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64);eattr=np.concatenate(eas);node_graph=np.concatenate(ng)
 return (torch.as_tensor(np.asarray(cache['fp'][unique],np.float32),device=device),torch.as_tensor(x,device=device),torch.as_tensor(edge,device=device),torch.as_tensor(eattr,device=device),torch.as_tensor(node_graph,device=device),len(unique),torch.as_tensor(inverse,device=device))

def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 torch.set_num_threads(8);torch.set_float32_matmul_precision('high');random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.cuda.reset_peak_memory_stats()
 from data import Corpus
 corpus=Corpus();labels=np.load(BASE/'structure_labels.npz',allow_pickle=False);label_keys=labels['metric_key'].astype('U14');label_fp=labels['fingerprint'];labels.close()
 row_sid=np.load(BASE/'row_structure_index.npy',mmap_mode='r');train_rows=np.asarray(np.load(HERE/'np_balanced_training_rows.npy'),dtype=np.int64);all_train=np.asarray(corpus.train_indices,dtype=np.int64)
 assert np.all(np.isin(train_rows,all_train)) and len(np.unique(train_rows))==len(train_rows)
 fit_sids=np.load(HERE/'np_fit_structure_indices.npy').astype(np.int64);fit_keys=set(label_keys[fit_sids].tolist())
 reserved=set(np.load(ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1/reserved_identity_keys.npy').astype('U14').tolist())
 assert not fit_keys&reserved
 neg_gid=np.load(HERE/'synthetic_non_coconut_negative_graph_ids.npy',mmap_mode='r');neg_valid=np.load(HERE/'synthetic_negative_valid_mask.npy',mmap_mode='r')
 assert neg_gid.shape==(len(label_keys),K) and neg_valid.shape==neg_gid.shape
 graph_keys=np.load(V2/'v2_training_graph_metric_keys.npy',mmap_mode='r')
 cache={n:np.load(V2/f'v2_train_{n}.npy',mmap_mode='r') for n in ('node_x','edge_index','edge_attr','node_ptr','edge_ptr','fp512')};cache['fp']=cache.pop('fp512')
 def lookup(keys):
  a=np.asarray(keys,dtype='S14');ix=np.searchsorted(graph_keys,a)
  if np.any(ix>=len(graph_keys)) or not np.array_equal(graph_keys[ix],a):raise ValueError('positive graph cache missing')
  return ix.astype(np.int64)
 pos_gid=lookup(label_keys[fit_sids]);
 settings=json.loads((V3DATA/'dataset_settings.json').read_text())
 Dual=load('v4_dual_encoder_arch',V3/'model.py').DualEncoderV3
 Spec=load('v4_spectrum_arch',BASE/'model.py').SpectrumStructureModel
 model=Dual(Spec(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)).cuda()
 initial=V3/'selected.pt';state=torch.load(initial,map_location='cpu',weights_only=False);model.load_state_dict(state['model'],strict=True)
 config={"experiment":"class2_dual_encoder_v4_np_balanced","initialized_from":str(initial),"initial_checkpoint_sha256":sha(initial),"training_data_sha256":sha(ROOT/'data/train.parquet'),"prepared_data_audit_sha256":sha(HERE/'data_audit.json'),"reserved_key_sha256":sha(ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1/reserved_identity_keys.npy'),"fit_structures":len(fit_sids),"scheduled_spectrum_rows":len(train_rows),"epochs":EPOCHS,"batch_size":BATCH,"loss":"V3 margin InfoNCE + 0.5 same-formula residual + 0.1 duplicate-masked in-batch + 0.05 fingerprint BCE","negative_source":"up to six V3 source-1 same-formula PubChem cache negatives, excluding all COCONUT and reserved keys","backbone_learning_rate":2e-5,"structure_and_projection_learning_rate":5e-5,"minimum_learning_rate":5e-6,"schedule":"one shuffled pass over all selected NP rows plus a frozen 20% Enveda-180 anchor share; every scheduled row once","development_or_final_used_for_fit":False,"confirmation_cohort_used_for_selection":False,"seed":SEED}
 cfgp=HERE/'train_config.json';cfgp.write_text(json.dumps(config,indent=2)+'\n')
 spec_params=list(model.spectrum.parameters());spec_ids={id(p) for p in spec_params};other_params=[p for p in model.parameters() if id(p) not in spec_ids]
 optimizer=torch.optim.AdamW([{"params":spec_params,"lr":2e-5},{"params":other_params,"lr":5e-5}],weight_decay=.01,fused=True)
 steps=math.ceil(len(train_rows)/BATCH);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps*EPOCHS,eta_min=5e-6)
 latest=HERE/'latest.pt';history=[];cursor=0;step=0
 if latest.exists():
  s=torch.load(latest,map_location='cpu',weights_only=False)
  assert s['config_sha256']==sha(cfgp),'resume config differs'
  model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler']);cursor=s['cursor'];step=s['step'];history=s['history'];torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng']);np.random.set_state(s['numpy_rng']);random.setstate(s['python_rng']);print(f'Resuming at batch {cursor}',flush=True)
 order=np.random.default_rng(SEED).permutation(train_rows);assert len(order)==len(train_rows) and len(np.unique(order))==len(order) and np.array_equal(np.sort(order),np.sort(train_rows))
 model.train();start=time.monotonic();sums=np.zeros(5,np.float64);seen=0
 print(f'V4 one-epoch NP-balanced fine-tune: {len(fit_sids):,} NP fit identities; {len(train_rows):,} scheduled spectra; CUDA={torch.cuda.get_device_name(0)}',flush=True)
 for bi,st in enumerate(range(0,len(order),BATCH)):
  if bi<cursor:continue
  ix=order[st:st+BATCH];sid=np.asarray(row_sid[ix],np.int64)
  # The positive graph index is aligned by label index, not the fit-only array.
  pids=lookup(label_keys[sid]);valid=np.asarray(neg_valid[sid],bool)
  ngid=np.asarray(neg_gid[sid],np.int64)
  # Missing negative slots are masked in the loss but still need a valid graph
  # row for the batched GNN call; use that row's positive as a harmless dummy.
  ngid=np.where(valid,ngid,pids[:,None])
  flat=np.concatenate((pids,ngid.reshape(-1)));fpbits,nx,ei,ea,node_graph,ng,inverse=collate(flat,cache)
  inputs=corpus.inputs(ix,device='cuda');nm=len(ix);optimizer.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):z,fp_logits,_=model.encode_spectrum_v3(inputs);zm=model.structure(fpbits,nx,ei,ea,node_graph,ng)
  pos_z=zm[inverse[:nm]];neg_z=zm[inverse[nm:]].reshape(nm,K,-1)
  with torch.autocast('cuda',enabled=False):
   temp=model.temperature();pos_cos=(z.float()*pos_z.float()).sum(-1);pos_logit=(pos_cos-MARGIN)/temp;neg_logits=(z.float()[:,None,:]*neg_z.float()).sum(-1)/temp
   valid_t=torch.as_tensor(valid,device='cuda');neg_logits=neg_logits.masked_fill(~valid_t,-torch.inf);lhard=F.cross_entropy(torch.cat((pos_logit[:,None],neg_logits),dim=1),torch.zeros(nm,dtype=torch.long,device='cuda'))
   center=(pos_z.float()+(neg_z.float()*valid_t[...,None]).sum(1))/(1+valid_t.sum(-1)[:,None]).float();rpos=F.normalize(pos_z.float()-center,dim=-1);rneg=F.normalize(neg_z.float()-center[:,None,:],dim=-1)
   rpos_logit=(z.float()*rpos).sum(-1)/TAU_RES;rneg_logit=(z.float()[:,None,:]*rneg).sum(-1)/TAU_RES;rneg_logit=rneg_logit.masked_fill(~valid_t,-torch.inf);rlogits=torch.cat((rpos_logit[:,None],rneg_logit),dim=1);rper=F.cross_entropy(rlogits,torch.zeros(nm,dtype=torch.long,device='cuda'),reduction='none');active=valid_t.any(-1);lres=rper[active].mean() if active.any() else rper.mean()*0.
   zpos=pos_z.float();bl=(z.float()@zpos.T)/temp;keys=label_keys[sid];dup=torch.as_tensor(keys[:,None]==keys[None,:],device='cuda');dup.fill_diagonal_(False);bl=bl.masked_fill(dup,-torch.inf);lbatch=F.cross_entropy(bl,torch.arange(nm,device='cuda'))
   yfp=torch.as_tensor(np.asarray(label_fp[sid],np.float32),device='cuda');lfp=F.binary_cross_entropy_with_logits(fp_logits.float(),yfp);loss=lhard+LAMBDA_RES*lres+LAMBDA_BATCH*lbatch+LAMBDA_FP*lfp
  if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss at batch {bi}')
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step();step+=1;cursor=bi+1;seen+=nm;sums+=np.array([float(lhard.detach()),float(lres.detach()),float(lbatch.detach()),float(lfp.detach()),float(loss.detach())])*nm
  if step%SAVE_EVERY==0 or bi+1==steps:
   history.append({'step':step,'batch':bi+1,'seen':seen,'hard':sums[0]/seen,'residual':sums[1]/seen,'batch_loss':sums[2]/seen,'fp':sums[3]/seen,'total':sums[4]/seen,'temperature':float(temp.detach()),'active_negative_fraction':float(active.float().mean())})
   tmp=latest.with_suffix('.pt.tmp');torch.save({'config_sha256':sha(cfgp),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'cursor':bi+1,'step':step,'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},tmp);tmp.replace(latest)
   (HERE/'training_history.json').write_text(json.dumps(history,indent=2)+'\n')
   print(f'step={step}/{steps} seen={seen:,}/{len(train_rows):,} loss={sums[4]/seen:.4f} hard={sums[0]/seen:.4f} residual={sums[1]/seen:.4f} batch={sums[2]/seen:.4f} fp={sums[3]/seen:.4f}',flush=True)
 torch.save({'model':model.state_dict(),'epoch':1,'history':history},HERE/'selected.pt')
 (HERE/'training_runtime.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-start,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'device':torch.cuda.get_device_name(0),'steps':step,'scheduled_rows_seen':seen},indent=2)+'\n')

if __name__=='__main__':
 sys.path.insert(0,str(V3DATA));main()
