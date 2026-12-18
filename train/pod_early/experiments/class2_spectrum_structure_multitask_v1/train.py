"""Fine-tune the mass-aware V2 spectrum encoder for fingerprints and structure descriptors."""
from __future__ import annotations
import csv,hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3'; V2=ROOT/'experiments/spectrum_smiles_mass_encoding_v2'
from model import SpectrumStructureModel
sys.path.insert(0,str(V3)); from data import Corpus

SEED=20261103; EPOCHS=3; BATCH=192; LR=1e-4; MIN_LR=1e-5; WEIGHT_DECAY=.01; FP_BITS=512; RING_CAP=15; GROUP_WEIGHT=.1; RING_WEIGHT=.1; CKPT_EVERY=1000

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def metrics(model,corpus,eval_rows,row_structure_index,targets,device='cuda'):
 model.eval(); out=[]
 with torch.no_grad():
  for start in range(0,len(eval_rows),64):
   inds=eval_rows[start:start+64]; inputs=corpus.inputs(inds,device=device)
   with torch.autocast('cuda',dtype=torch.bfloat16): pred=model(*inputs)
   fp=pred['fingerprint_logits'].float().sigmoid().cpu().numpy(); ring=pred['ring_logits'].float().softmax(-1).cpu().numpy(); group=pred['group_logits'].float().sigmoid().cpu().numpy()
   out.extend((int(i),fp[j],ring[j],group[j]) for j,i in enumerate(inds))
 # Average query spectra by official structure before selection/metrics.
 by={}
 for row,fp,ring,group in out:
  sid=int(row_structure_index[row]); by.setdefault(sid,[]).append((fp,ring,group))
 ids=sorted(by); pfp=np.stack([np.mean([x[0] for x in by[i]],axis=0) for i in ids]); pring=np.stack([np.mean([x[1] for x in by[i]],axis=0) for i in ids]); pgroup=np.stack([np.mean([x[2] for x in by[i]],axis=0) for i in ids])
 yfp=targets['fingerprint'][ids].astype(np.float32); yr=targets['ring_counts'][ids].astype(np.int64); yg=targets['group_labels'][ids].astype(np.float32)
 return {'structure_ids':ids,'fp':pfp,'ring':pring,'group':pgroup,'yfp':yfp,'yr':yr,'yg':yg}

def primary_mse(pred): return float(np.square(pred['fp']-pred['yfp']).mean())

def main():
 if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
 torch.set_num_threads(8); torch.set_float32_matmul_precision('high'); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
 corpus=Corpus(); labels=np.load(HERE/'structure_labels.npz'); structures=labels['metric_key']; targets={k:labels[k] for k in ('fingerprint','ring_counts','group_labels')}; row_ids=np.load(HERE/'row_structure_index.npy',mmap_mode='r')
 assert len(corpus.train_indices)==2337266 and len(row_ids)==len(corpus.partition_code)
 assert np.all(row_ids[corpus.train_indices]>=0) and len(set(row_ids[corpus.train_indices]))==266155
 # Class 2 tune/confirmation spectra are chosen identity-disjoint rows in the old preparation.
 selected=pd.read_parquet(ROOT/'experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet')
 tune=selected[selected.partition.eq('tune')].sort_values('train_row_index'); confirm=selected[selected.partition.eq('confirm')].sort_values('train_row_index')
 tune_rows=tune.train_row_index.to_numpy(np.int64); confirm_rows=confirm.train_row_index.to_numpy(np.int64)
 assert len(tune.metric_key.unique())==len(confirm.metric_key.unique())==200 and set(tune.metric_key).isdisjoint(confirm.metric_key)
 assert np.all(row_ids[tune_rows]>=0) and np.all(row_ids[confirm_rows]>=0)
 tune_keys=set(tune.metric_key); confirm_keys=set(confirm.metric_key)
 structure_keys=set(structures.tolist()); assert tune_keys|confirm_keys <= structure_keys
 settings=json.loads((V3/'dataset_settings.json').read_text()); cfg={'architecture':'mass-aware V2 4-layer Transformer encoder, initialized from frozen V2 encoder; decoder omitted','pretrained_checkpoint_sha256':sha(V2/'best.pt'),'mass_periods_da':[.01,.1,1.,10.,100.],'Morgan':{'radius':2,'fpSize':FP_BITS,'includeChirality':False,'official_tautomer_canonicalization':True},'heads':{'fingerprint_logits':FP_BITS,'ring_count_classes':3*16,'chemical_group_logits':4},'ring_targets':'total/aromatic/aliphatic ring counts, clipped to 15; 15 means 15 or more','group_order':['alcohol','aromatic_ring','amine','carboxylic_acid'],'loss':'mean BCE fingerprint + 0.1 * mean categorical ring cross-entropy + 0.1 * mean BCE chemical groups','checkpoint_selection':'lowest structure-averaged Morgan-bit MSE on the 200 Class 2 tune identities','training_rows_each_epoch':len(corpus.train_indices),'batch_size':BATCH,'epochs':EPOCHS,'optimizer':'fused AdamW','learning_rate':LR,'minimum_learning_rate':MIN_LR,'weight_decay':WEIGHT_DECAY,'precision':'bf16 autocast; fp32 parameters','seed':SEED,'fixed_v1_used_for_selection':False,'final_holdout_used':False,'data_sha256':sha(ROOT/'data/train.parquet'),'split_sha256':sha(V3/'split_freeze.json'),'label_manifest_sha256':sha(HERE/'label_manifest.json')}
 cfgpath=HERE/'train_config.json'
 if cfgpath.exists(): assert json.loads(cfgpath.read_text())==cfg,'Settings changed on resume'
 else: cfgpath.write_text(json.dumps(cfg,indent=2)+'\n')
 model=SpectrumStructureModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16).cuda()
 ck=torch.load(V2/'best.pt',map_location='cpu',weights_only=False)['model']; own=model.state_dict(); shared={k:v for k,v in ck.items() if k in own}
 expected=[k for k in own if k.startswith(('peak_proj.','meta_proj.','adduct_embed.','instrument_embed.','src_pos.','encoder.'))]
 assert len(shared)==len(expected) and set(shared)==set(expected),f'pretrained shared tensors {len(shared)}/{len(expected)}'
 own.update(shared); model.load_state_dict(own)
 optim=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY,fused=True)
 steps=(len(corpus.train_indices)+BATCH-1)//BATCH; sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=steps*EPOCHS,eta_min=MIN_LR)
 latest=HERE/'latest.pt'; start_epoch=1; cursor=0; history=[]; global_step=0; elapsed_before=0.
 if latest.exists():
  state=torch.load(latest,map_location='cpu',weights_only=False); assert state['config_sha256']==sha(cfgpath)
  model.load_state_dict(state['model']); optim.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler']); start_epoch=state['epoch']; cursor=state['cursor']; history=state['history']; global_step=state['global_step']; elapsed_before=state['elapsed_seconds']; torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng']); np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng']); print(f"Resuming epoch {start_epoch}, batch {cursor}/{steps}",flush=True)
 started=time.monotonic(); best=float('inf'); bestpath=HERE/'best.pt'
 if bestpath.exists(): best=torch.load(bestpath,map_location='cpu',weights_only=False)['tune_fingerprint_mse']
 def checkpoint(epoch,cursor):
  tmp=latest.with_suffix('.pt.tmp'); torch.save({'config_sha256':sha(cfgpath),'model':model.state_dict(),'optimizer':optim.state_dict(),'scheduler':sched.state_dict(),'epoch':epoch,'cursor':cursor,'history':history,'global_step':global_step,'elapsed_seconds':elapsed_before+time.monotonic()-started,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},tmp); os.replace(tmp,latest)
 print(f"Train structures 266155, spectra {len(corpus.train_indices):,}, batches/epoch {steps:,}, tune {len(tune_rows)} spectra/200 keys; initialized shared tensors {len(shared)}",flush=True)
 for epoch in range(start_epoch,EPOCHS+1):
  rng=np.random.default_rng(SEED+epoch); schedule=rng.permutation(np.asarray(corpus.train_indices,dtype=np.int64))
  assert len(np.unique(schedule))==len(corpus.train_indices)
  model.train(); tokenloss=ringloss=grouploss=0.; seen=0
  for batchno,start in enumerate(range(0,len(schedule),BATCH),start=0):
   if epoch==start_epoch and batchno<cursor: continue
   ix=schedule[start:start+BATCH]; sid=np.asarray(row_ids[ix],dtype=np.int64); assert np.all(sid>=0)
   inputs=corpus.inputs(ix); yfp=torch.from_numpy(np.asarray(targets['fingerprint'][sid],dtype=np.float32)).cuda(non_blocking=True); yr=torch.from_numpy(np.asarray(targets['ring_counts'][sid],dtype=np.int64)).cuda(non_blocking=True); yg=torch.from_numpy(np.asarray(targets['group_labels'][sid],dtype=np.float32)).cuda(non_blocking=True)
   optim.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pred=model(*inputs); lf=F.binary_cross_entropy_with_logits(pred['fingerprint_logits'].float(),yfp); lr=F.cross_entropy(pred['ring_logits'].float().reshape(-1,16),yr.reshape(-1)); lg=F.binary_cross_entropy_with_logits(pred['group_logits'].float(),yg); loss=lf+.1*lr+.1*lg
   if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss epoch {epoch} batch {batchno}')
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optim.step(); sched.step(); global_step+=1; seen+=len(ix); tokenloss+=float(lf.detach())*len(ix); ringloss+=float(lr.detach())*len(ix); grouploss+=float(lg.detach())*len(ix); cursor=batchno+1
   if global_step%500==0: print(f'Epoch {epoch} batch {cursor}/{steps}, rows {seen:,}, losses fp/ring/group {tokenloss/seen:.4f}/{ringloss/seen:.4f}/{grouploss/seen:.4f}, lr {sched.get_last_lr()[0]:.2e}, GPU peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True)
   if global_step%CKPT_EVERY==0: checkpoint(epoch,cursor)
  assert seen==len(corpus.train_indices)
  ev=metrics(model,corpus,tune_rows,row_ids,targets); tune_mse=primary_mse(ev); record={'epoch':epoch,'training_rows_seen':seen,'training_fp_bce':tokenloss/seen,'training_ring_ce':ringloss/seen,'training_group_bce':grouploss/seen,'tune_structures':len(ev['structure_ids']),'tune_fingerprint_bit_mse':tune_mse,'elapsed_minutes':(elapsed_before+time.monotonic()-started)/60}; history.append(record)
  with (HERE/'training_history.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(record)); w.writeheader();w.writerows(history)
  print(json.dumps(record),flush=True)
  if tune_mse<best:
   best=tune_mse; tmp=bestpath.with_suffix('.pt.tmp'); torch.save({'model':model.state_dict(),'selected_epoch':epoch,'tune_fingerprint_mse':tune_mse,'config_sha256':sha(cfgpath)},tmp);os.replace(tmp,bestpath)
  epoch+=1;cursor=0; checkpoint(epoch,cursor)
 result={'epochs_completed':EPOCHS,'selected_epoch':torch.load(bestpath,map_location='cpu',weights_only=False)['selected_epoch'],'best_tune_fingerprint_bit_mse':best,'training_structures':266155,'training_spectra_each_epoch':len(corpus.train_indices),'updates':global_step,'elapsed_minutes':(elapsed_before+time.monotonic()-started)/60,'gpu':torch.cuda.get_device_name(0),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
 (HERE/'training_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
