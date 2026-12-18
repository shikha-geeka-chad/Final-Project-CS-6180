"""Train warm-started spectrum/structure dual encoder on full eligible rows."""
from __future__ import annotations
import hashlib, json, math, os, random, sys, time, importlib.util
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1'
SOURCE=ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1'
V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3'
sys.path.insert(0,str(V3))
from data import Corpus
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod
SpectrumStructureModel=load_module('spectrum_structure_model',BASE/'model.py').SpectrumStructureModel
DualEncoder=load_module('dual_encoder_model',HERE/'model.py').DualEncoder

SEED=20261104; EPOCHS=3; BATCH=192; K=4; CKPT_EVERY=500

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def collate_graphs(graph_ids, graph_cache, fp_cache, node_ptr, edge_ptr, device):
 ids=np.asarray(graph_ids,dtype=np.int64); unique, inverse=np.unique(ids,return_inverse=True)
 ns=[]; eas=[]; ng=[]
 for j,gid in enumerate(unique):
  a,b=int(node_ptr[gid]),int(node_ptr[gid+1]); c,d=int(edge_ptr[gid]),int(edge_ptr[gid+1])
  ns.append(np.asarray(graph_cache['node_x'][a:b],dtype=np.float32))
  eas.append(np.asarray(graph_cache['edge_attr'][c:d],dtype=np.float32))
  ng.append(np.full(b-a,j,dtype=np.int64))
 # Cached edge indices are global across the whole corpus; translate by each graph's node start.
 es=[]; node_offset=0
 for gid in unique:
  a,b=int(node_ptr[gid]),int(node_ptr[gid+1]); c,d=int(edge_ptr[gid]),int(edge_ptr[gid+1])
  ei=np.asarray(graph_cache['edge_index'][:,c:d],dtype=np.int64)-a+node_offset
  if ei.size: es.append(ei)
  node_offset+=b-a
 x=np.concatenate(ns,axis=0); e=np.concatenate(es,axis=1) if es else np.empty((2,0),np.int64)
 ea=np.concatenate(eas,axis=0) if eas else np.empty((0,8),np.float32)
 node_graph=np.concatenate(ng)
 return (torch.as_tensor(np.asarray(fp_cache[unique],dtype=np.float32),device=device),
         torch.as_tensor(x,device=device),torch.as_tensor(e,device=device),
         torch.as_tensor(ea,device=device),torch.as_tensor(node_graph,device=device),len(unique),
         torch.as_tensor(inverse,device=device))

def main():
 if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
 torch.set_num_threads(8); torch.set_float32_matmul_precision('high')
 random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
 corpus=Corpus(); labels_archive=np.load(BASE/'structure_labels.npz')
 label_keys=labels_archive['metric_key']; label_fp=labels_archive['fingerprint']; labels_archive.close()
 row_sid=np.load(BASE/'row_structure_index.npy',mmap_mode='r')
 train_rows=np.asarray(corpus.train_indices,dtype=np.int64); train_sids=np.unique(np.asarray(row_sid[train_rows],dtype=np.int32))
 assert len(train_rows)==2_337_266 and len(train_sids)==266_155
 neg_keys=np.load(SOURCE/'pubchem_hard_negative_metric_keys.npy',mmap_mode='r')[train_sids]
 reserved=set(np.load(SOURCE/'reserved_identity_keys.npy').astype('U14').tolist())
 fitkeys=set(label_keys[train_sids].astype('U14').tolist())
 assert not fitkeys & reserved
 valid_neg=(neg_keys!=b'') & (neg_keys!=b'                ')
 assert not (set(neg_keys[valid_neg].astype('U14').tolist()) & reserved)
 graph_keys=np.load(HERE/'unique_metric_keys.npy',mmap_mode='r')
 # All arrays are memory mapped; graph IDs follow sorted official key order.
 graph_cache={'node_x':np.load(HERE/'graph_node_x.npy',mmap_mode='r'),
              'edge_index':np.load(HERE/'graph_edge_index.npy',mmap_mode='r'),
              'edge_attr':np.load(HERE/'graph_edge_attr.npy',mmap_mode='r')}
 node_ptr=np.load(HERE/'graph_node_ptr.npy',mmap_mode='r'); edge_ptr=np.load(HERE/'graph_edge_ptr.npy',mmap_mode='r')
 fp_cache=np.load(HERE/'unique_fp512.npy',mmap_mode='r')
 def lookup(keys):
  arr=np.asarray(keys,dtype='S14'); ix=np.searchsorted(graph_keys,arr)
  if np.any(ix>=len(graph_keys)) or not np.array_equal(graph_keys[ix],arr): raise ValueError('Structure missing from graph cache')
  return ix
 pos_gid=lookup(label_keys[train_sids]); neg_gid=np.zeros((len(train_sids),K),dtype=np.int64)
 neg_gid[:]=0
 for j in range(K):
  ok=valid_neg[:,j]
  if ok.any(): neg_gid[ok,j]=lookup(neg_keys[ok,j])
 sid_to_row=np.full(len(label_keys),-1,dtype=np.int32); sid_to_row[train_sids]=np.arange(len(train_sids),dtype=np.int32)
 row_to_target_sid=np.asarray(row_sid[train_rows],dtype=np.int64)
 sid_to_graph=pos_gid
 settings=json.loads((V3/'dataset_settings.json').read_text())
 spec=SpectrumStructureModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16)
 model=DualEncoder(spec).cuda()
 source= torch.load(SOURCE/'selected.pt',map_location='cpu',weights_only=False)
 missing,unexpected=model.spectrum.load_state_dict(source['model'],strict=False)
 assert not unexpected and all(k.startswith(('ring_head.','group_head.')) for k in missing), (missing,unexpected)
 config={'experiment':'class2_dual_encoder_pubchem_v1','source_checkpoint':str(SOURCE/'selected.pt'),'source_checkpoint_sha256':sha(SOURCE/'selected.pt'),
  'data_sha256':sha(ROOT/'data/train.parquet'),'split_sha256':sha(V3/'split_freeze.json'),'negative_rows_sha256':sha(SOURCE/'pubchem_hard_negative_row_ids.npy'),
  'negative_keys_sha256':sha(SOURCE/'pubchem_hard_negative_metric_keys.npy'),'graph_cache_sha256':sha(HERE/'graph_cache_manifest.json'),
  'fit_structures':len(train_sids),'fit_spectra_each_epoch':len(train_rows),'batch_size':BATCH,'epochs':EPOCHS,'seed':SEED,
  'fp':'Morgan radius 2, 512 bits, no chirality','loss':'local InfoNCE + 0.2 in-batch InfoNCE + 0.5 fingerprint BCE',
  'temperature_init':0.07,'temperature_bounds':[0.02,0.20],'graph':'4 residual GINE-style layers, width 256; mean/max pooling; fp branch gated residual alpha=0.1',
  'epoch1':'freeze spectrum backbone; head LR 1e-3','epochs2_3':'backbone LR 1e-4; head/structure LR 5e-4','reserved_keys':len(reserved),
  'visible_test_used':False,'final_holdout_used':False,'confirmation_used_for_training':False}
 cfgp=HERE/'train_config.json'; cfgp.write_text(json.dumps(config,indent=2)+'\n')
 backbone=[]
 for n,p in model.spectrum.named_parameters():
  if not n.startswith('fingerprint_head.'): backbone.append(p)
 head_params=[p for p in model.parameters() if all(p is not q for q in backbone)]
 optimizer=torch.optim.AdamW([{'params':backbone,'lr':0.0},{'params':head_params,'lr':1e-3}],weight_decay=.01,fused=True)
 latest=HERE/'latest.pt'; history=[]; start_epoch=1; cursor=0; global_step=0
 if latest.exists():
  state=torch.load(latest,map_location='cpu',weights_only=False)
  assert state['config_sha256']==sha(cfgp) and state['graph_cache_sha256']==sha(HERE/'graph_cache_manifest.json')
  model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); history=state['history']; start_epoch=state['epoch']; cursor=state['cursor']; global_step=state['global_step']
  torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng']); np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
 print(f'Dual encoder fit: {len(train_sids):,} structures, {len(train_rows):,} spectra/epoch; {valid_neg.sum():,} hard-negative slots; cache graphs={len(graph_keys):,}',flush=True)
 steps=math.ceil(len(train_rows)/BATCH); start_time=time.monotonic()
 # deterministic epoch permutations ensure each eligible row appears exactly once.
 for epoch in range(start_epoch,EPOCHS+1):
  rng=np.random.default_rng(SEED+epoch); order=rng.permutation(train_rows)
  assert len(order)==len(train_rows) and len(np.unique(order))==len(train_rows)
  frozen=epoch==1
  for n,p in model.spectrum.named_parameters(): p.requires_grad_(not frozen or n.startswith('fingerprint_head.'))
  backbone_lr=0.0 if frozen else 1e-4; head_lr=1e-3 if frozen else 5e-4
  model.train(); sums=np.zeros(4,np.float64); seen=0
  for bi,start in enumerate(range(0,len(order),BATCH)):
   if epoch==start_epoch and bi<cursor: continue
   ix=order[start:start+BATCH]; sids=np.asarray(row_sid[ix],dtype=np.int64); sidpos=sid_to_row[sids]
   if np.any(sidpos<0): raise RuntimeError('training row points to non-fit structure')
   valid=valid_neg[sidpos]; this_pos=pos_gid[sidpos]; this_neg=neg_gid[sidpos]
   # Keep a rectangular K-negative block. Invalid slots point to graph 0 but
   # are masked to -inf in the local contrastive logits below.
   flat=np.concatenate([this_pos,this_neg.reshape(-1)])
   pack=collate_graphs(flat,graph_cache,fp_cache,node_ptr,edge_ptr,'cuda')
   mol_fp,nx,ei,ea,ng,ngraphs,inverse=pack
   model_inputs=corpus.inputs(ix,device='cuda')
   optimizer.param_groups[0]['lr']=backbone_lr*(0.1+0.9*0.5*(1+math.cos(math.pi*(bi/steps))))
   optimizer.param_groups[1]['lr']=head_lr*(0.1+0.9*0.5*(1+math.cos(math.pi*(bi/steps))))
   optimizer.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16): z,fp_logits=model.encode_spectrum(model_inputs)
   with torch.autocast('cuda',dtype=torch.bfloat16): zm=model.structure(mol_fp,nx,ei,ea,ng,ngraphs)
   nm=len(this_pos); pos_index=torch.as_tensor(np.arange(nm),device='cuda')
   pos_z=zm[inverse[:nm]]; neg_z=zm[inverse[nm:]].reshape(nm,K,-1)
   with torch.autocast('cuda',enabled=False):
    logits=(z.float()@pos_z.float().T).diag()[:,None]/model.temperature()
    neg_logits=(z.float()[:,None,:]*neg_z.float()).sum(-1)/model.temperature()
    neg_logits=neg_logits.masked_fill(~torch.as_tensor(valid,device='cuda'),-torch.inf)
    local_logits=torch.cat((logits,neg_logits),dim=1)
    lhard=F.cross_entropy(local_logits,torch.zeros(nm,dtype=torch.long,device='cuda'))
    batch_logits=(z.float()@pos_z.float().T)/model.temperature()
    keys=label_keys[sids].astype('U14'); duplicate=torch.as_tensor(keys[:,None]==keys[None,:],device='cuda')
    duplicate.fill_diagonal_(False); batch_logits=batch_logits.masked_fill(duplicate,-torch.inf)
    lbatch=F.cross_entropy(batch_logits,torch.arange(nm,device='cuda'))
    yfp=torch.as_tensor(np.asarray(label_fp[sids],dtype=np.float32),device='cuda')
    lfp=F.binary_cross_entropy_with_logits(fp_logits.float(),yfp)
    loss=lhard+0.2*lbatch+0.5*lfp
   if not torch.isfinite(loss): raise FloatingPointError(f'nonfinite loss epoch={epoch} batch={bi}')
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
   sums += np.array([float(lhard.detach()),float(lbatch.detach()),float(lfp.detach()),float(loss.detach())])*len(ix); seen+=len(ix); global_step+=1; cursor=bi+1
   if global_step%CKPT_EVERY==0:
    history.append({'epoch':epoch,'batch':bi+1,'seen':seen,'hard':sums[0]/max(seen,1),'batch_loss':sums[1]/max(seen,1),'fp':sums[2]/max(seen,1),'total':sums[3]/max(seen,1)})
    torch.save({'config_sha256':sha(cfgp),'graph_cache_sha256':sha(HERE/'graph_cache_manifest.json'),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'cursor':bi+1,'global_step':global_step,'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},latest.with_suffix('.pt.tmp')); os.replace(latest.with_suffix('.pt.tmp'),latest)
    print(f'epoch={epoch} step={global_step} seen={seen:,} loss={sums[3]/seen:.4f} hard={sums[0]/seen:.4f} batch={sums[1]/seen:.4f} fp={sums[2]/seen:.4f}',flush=True)
  history.append({'epoch':epoch,'seen':seen,'hard':sums[0]/max(seen,1),'batch_loss':sums[1]/max(seen,1),'fp':sums[2]/max(seen,1),'total':sums[3]/max(seen,1)})
  torch.save({'model':model.state_dict(),'epoch':epoch,'history':history},HERE/f'epoch_{epoch}.pt')
  cursor=0; start_epoch=epoch+1
  torch.save({'config_sha256':sha(cfgp),'graph_cache_sha256':sha(HERE/'graph_cache_manifest.json'),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':start_epoch,'cursor':0,'global_step':global_step,'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},latest.with_suffix('.pt.tmp')); os.replace(latest.with_suffix('.pt.tmp'),latest)
  print(f'Completed epoch {epoch}: rows={seen:,}; losses={history[-1]}',flush=True)
 (HERE/'training_history.json').write_text(json.dumps(history,indent=2)+'\n')
 torch.save({'model':model.state_dict(),'epoch':EPOCHS,'history':history},HERE/'selected.pt')
 (HERE/'training_runtime.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-start_time,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'device':torch.cuda.get_device_name(0)},indent=2)+'\n')

if __name__=='__main__': main()
