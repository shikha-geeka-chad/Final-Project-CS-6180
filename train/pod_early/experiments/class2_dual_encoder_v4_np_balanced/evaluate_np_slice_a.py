"""Compare frozen V3 and V4 on Slice A using identical full-pool mass windows."""
from __future__ import annotations
import importlib.util,json,os,sys,time,pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd,torch

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
AUDIT=ROOT/'experiments/class2_np_holdout_audit_v1';V3=ROOT/'experiments/class2_dual_encoder_pubchem_v3';V3DATA=ROOT/'experiments/spectrum_smiles_group_supervision_v3';BASE=ROOT/'experiments/class2_spectrum_structure_multitask_v1';V2=ROOT/'experiments/class2_dual_encoder_pubchem_v2';CAT=ROOT/'data/catalogs';PC=CAT/'casmi26-pubchem-tier'
PPM=10e-6
sys.path.insert(0,str(V3DATA));from data import Corpus
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def encode_batch(result,models):
 keys,mass,fp,x,edge,ea,nptr,eptr=result;n=len(keys)
 if not n:return keys,mass,{}
 node_graph=np.repeat(np.arange(n,dtype=np.int64),np.diff(nptr))
 args=(torch.as_tensor(fp.astype(np.float32),device='cuda'),torch.as_tensor(x.astype(np.float32),device='cuda'),torch.as_tensor(edge.astype(np.int64),device='cuda'),torch.as_tensor(ea.astype(np.float32),device='cuda'),torch.as_tensor(node_graph,device='cuda'),n)
 zs={}
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for name,model in models.items():zs[name]=model.structure(*args).float().cpu().numpy()
 return keys,mass,zs
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=min(32,os.cpu_count() or 1));ap.add_argument('--chunk',type=int,default=2048);args=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 from rdkit import RDLogger
 RDLogger.DisableLog('rdApp.*');torch.set_num_threads(8);torch.set_float32_matmul_precision('high');torch.cuda.reset_peak_memory_stats();started=time.monotonic()
 helper=load('v4_np_audit_helpers',AUDIT/'score_np_pools.py')
 settings=json.loads((V3DATA/'dataset_settings.json').read_text());Spec=load('v4_np_eval_spec',BASE/'model.py').SpectrumStructureModel;D3=load('v4_np_eval_dual',V3/'model.py').DualEncoderV3
 models={}
 for name,path in [('v3',V3/'selected.pt'),('v4',HERE/'selected.pt')]:
  m=D3(Spec(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16));m.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True);models[name]=m.cuda().eval()
 corpus=Corpus();qdf=pd.read_parquet(AUDIT/'np_holdout_query_spectra.parquet');qdf=qdf[qdf['slice'].eq('A')].sort_values(['metric_key','train_row_index']).reset_index(drop=True)
 rows=qdf.train_row_index.to_numpy(np.int64);keys=qdf.metric_key.astype(str).to_numpy();groups={}
 for i,key in enumerate(keys):groups.setdefault(key,[]).append(i)
 qrows={n:np.zeros((len(rows),256),np.float32) for n in models}
 with torch.inference_mode():
  for st in range(0,len(rows),128):
   ix=rows[st:st+128];inputs=corpus.inputs(ix,device='cuda')
   for name,model in models.items():
    with torch.autocast('cuda',dtype=torch.bfloat16):z,_,_=model.encode_spectrum_v3(inputs)
    qrows[name][st:st+len(ix)]=z.float().cpu().numpy()
 qmeta={};targets=[];sorted_qids=[]
 for key,positions in groups.items():
  target=float(qdf.iloc[positions].neutral_mass_estimate_da.median());qid=key;sorted_qids.append(qid);targets.append(target)
  qmeta[qid]={'truth':key,'target':target,'query_count':len(positions),'q':{n:qrows[n][positions].mean(0) for n in models},'scores':{n:{} for n in models}}
 targets=np.asarray(targets,np.float64);order=np.argsort(targets,kind='stable');sorted_targets=targets[order];sorted_qids=[sorted_qids[i] for i in order]
 pool=ProcessPoolExecutor(max_workers=args.workers,initializer=helper.init_worker)
 # Build the exact same Full PubChem + COCONUT pool for both models.
 coco=pickle.load(open(CAT/'coconut-casmi26-candidates/coco_meta.pkl','rb'));cmass=np.load(CAT/'coconut-casmi26-candidates/coco_mass.npy',mmap_mode='r')
 plite=pickle.load(open(CAT/'pubchemlite-cc0/pubchemlite_meta.pkl','rb'))
 prior_keys=set(map(str,coco['keys']))|set(map(str,plite['keys']))
 cat_pending={};ckeys=np.asarray(coco['keys']).astype(str);csmis=np.asarray(coco['smiles']).astype(str)
 for qid in sorted_qids:
  t=qmeta[qid]['target'];lo=int(np.searchsorted(cmass,t*(1-PPM),'left'));hi=int(np.searchsorted(cmass,t*(1+PPM),'right'))
  for ix in range(lo,hi):
   key=str(ckeys[ix]);rec=cat_pending.setdefault(key,{'smi':str(csmis[ix]),'mass':float(cmass[ix]),'qids':set()});rec['qids'].add(qid)
 cat_items=[(k,v['smi'],v['mass']) for k,v in cat_pending.items()]
 print(f'Slice A: {len(qmeta)} structures, {len(rows)} spectra; COCONUT mass candidates={len(cat_items):,}',flush=True)
 cat_tasks=(('catalog',cat_items[st:st+args.chunk]) for st in range(0,len(cat_items),args.chunk))
 for batch_no,res in enumerate(pool.map(helper.featurize_task,cat_tasks,chunksize=1),1):
  ck,mass,zs=encode_batch(res,models)
  for i,kb in enumerate(ck):
   key=kb.decode('ascii')
   for qid in cat_pending.get(key,{}).get('qids',()):
    t=qmeta[qid]['target']
    if abs(float(mass[i])-t)>t*PPM:continue
    for name in models:qmeta[qid]['scores'][name][key]=float(np.dot(qmeta[qid]['q'][name],zs[name][i]))
  if batch_no%100==0:print(f'COCONUT graph batches {batch_no:,}; elapsed {time.monotonic()-started:.1f}s',flush=True)
 # Merge overlapping mass windows so each PubChem row is parsed/encoded once.
 pcmass=np.load(PC/'pc_mass.npy',mmap_mode='r');intervals=[]
 for qid in sorted_qids:
  t=qmeta[qid]['target'];lo=int(np.searchsorted(pcmass,t*(1-PPM),'left'));hi=int(np.searchsorted(pcmass,t*(1+PPM),'right'))
  if hi>lo:intervals.append((lo,hi))
 intervals.sort();merged=[]
 for lo,hi in intervals:
  if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],hi))
  else:merged.append((lo,hi))
 pc_rows=np.concatenate([np.arange(a,b,dtype=np.int64) for a,b in merged]) if merged else np.empty(0,np.int64);del pcmass
 print(f'Full PubChem unique rows to score: {len(pc_rows):,}',flush=True)
 total=(len(pc_rows)+args.chunk-1)//args.chunk
 pc_tasks=(('pc',pc_rows[st:st+args.chunk]) for st in range(0,len(pc_rows),args.chunk))
 for bi,res in enumerate(pool.map(helper.featurize_task,pc_tasks,chunksize=1),1):
  ck,mass,zs=encode_batch(res,models)
  left,right=helper.query_memberships(mass,sorted_targets,sorted_qids)
  for i,kb in enumerate(ck):
   key=kb.decode('ascii')
   if not key:continue
   for pos in range(int(left[i]),int(right[i])):
    qid=sorted_qids[pos];t=qmeta[qid]['target']
    if abs(float(mass[i])-t)>t*PPM:continue
    for name in models:
     score=float(np.dot(qmeta[qid]['q'][name],zs[name][i]));old=qmeta[qid]['scores'][name].get(key)
     if old is None or score>old:qmeta[qid]['scores'][name][key]=score
  if bi%100==0 or bi==total:print(f'PubChem batches {bi:,}/{total:,}; elapsed {time.monotonic()-started:.1f}s',flush=True)
 pool.shutdown(wait=True)
 result=[];tops=[];score_rows=[];rankmaps={f'{n}_{variant}':{} for n in models for variant in ('raw','prior08')}
 for qid,qm in qmeta.items():
  for name in models:
   raw_order=sorted(qm['scores'][name].items(),key=lambda x:(-x[1],x[0]));prior_order=sorted(qm['scores'][name].items(),key=lambda x:(-(x[1]+(.08 if x[0] in prior_keys else 0.)),x[0]))
   for variant,orderc in [('raw',raw_order),('prior08',prior_order)]:
    rank=next((i+1 for i,(key,_) in enumerate(orderc) if key==qid),None);rankmaps[f'{name}_{variant}'][qid]=rank
    result.append({'metric_key':qid,'model':name,'scoring':'raw_cosine' if variant=='raw' else 'raw_cosine_plus_frozen_0.08_catalog_prior','candidate_count':len(orderc),'truth_present':rank is not None,'truth_rank':rank,'rr_at_25':1/rank if rank is not None and rank<=25 else 0.0,'query_spectra':qm['query_count'],'neutral_mass_da':qm['target']})
    for r,(key,score) in enumerate(orderc[:25],1):tops.append({'metric_key':qid,'model':name,'scoring':variant,'rank':r,'candidate_metric_key':key,'score':score+(.08 if variant=='prior08' and key in prior_keys else 0.),'is_truth':key==qid})
   for key,v3score in qm['scores']['v3'].items():
    score_rows.append({'metric_key':qid,'candidate_metric_key':key,'v3_score':v3score,'v4_score':qm['scores']['v4'][key],'catalog_prior_member':key in prior_keys})
 results=pd.DataFrame(result);top=pd.DataFrame(tops);results.to_parquet(HERE/'slice_a_fullpool_results_v4.parquet',index=False,compression='zstd');top.to_parquet(HERE/'slice_a_fullpool_top25_v4.parquet',index=False,compression='zstd');pd.DataFrame(score_rows).to_parquet(HERE/'slice_a_fullpool_candidate_scores_v4.parquet',index=False,compression='zstd')
 summary={}
 for name,mp in rankmaps.items():
  ranks=[r if r is not None else np.inf for r in mp.values()];a=np.asarray(ranks,float);summary[name]={'structures':len(a),'truth_mass_window':int(np.isfinite(a).sum()),'rank1':int((a==1).sum()),'top5':int((a<=5).sum()),'top25':int((a<=25).sum()),'mrr25':float(np.where(a<=25,1/np.maximum(a,1),0).mean())}
 pairs={}
 for variant in ('raw','prior08'):
  v3set={k for k,v in rankmaps[f'v3_{variant}'].items() if v is not None and v<=25};v4set={k for k,v in rankmaps[f'v4_{variant}'].items() if v is not None and v<=25}
  pairs[variant]={'gains':len(v4set-v3set),'losses':len(v3set-v4set),'both':len(v3set&v4set)}
 report={'experiment':'class2_dual_encoder_v4_np_balanced','cohort':'Slice A; prior inspected Class 2 development set','pool':'Full local PubChem tier plus COCONUT; neutral mass ±10 ppm; candidate keys canonicalized by same feature pipeline; V3/V4 evaluated on identical per-query candidate dictionaries','catalog_prior':'Previously assessed fixed +0.08 to raw cosine for COCONUT or PubChemLite membership; no V4-specific tuning. This is a comparative replay, not a fresh validation score.','summary':summary,'paired_top25':pairs,'query_spectra':len(rows),'runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),'visible_test_used':False,'final_holdout_used':False}
 (HERE/'slice_a_fullpool_results_v4.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
