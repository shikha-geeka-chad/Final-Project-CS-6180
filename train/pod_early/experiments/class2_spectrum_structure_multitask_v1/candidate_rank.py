"""Rank PubChem mass-window candidates using shared-preparation probabilistic heads."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,json,os,sys,time
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;CAT=ROOT/'data/catalogs/casmi26-pubchem-tier';BASE=ROOT/'experiments/class2_pubchem_fingerprint_v1'
FP_BITS=512;RING_CAP=15;PPM=10.;WORKERS=min(48,os.cpu_count() or 1)
MASS=OFF=SMILES=TAUT=GEN=None
sys.path.insert(0,str(ROOT/'experiments/spectrum_smiles_group_supervision_v3'));from group_labels import labels_for_mol

def init():
 global MASS,OFF,SMILES,TAUT,GEN
 RDLogger.DisableLog('rdApp.*');MASS=np.load(CAT/'pc_mass.npy',mmap_mode='r');OFF=np.load(CAT/'pc_off.npy',mmap_mode='r');SMILES=np.load(CAT/'pc_smiles.npy',mmap_mode='r');TAUT=rdMolStandardize.TautomerEnumerator();GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=FP_BITS,includeChirality=False)

def z(x):
 x=np.asarray(x,dtype=np.float64);return (x-x.mean())/max(float(x.std()),1e-8)

def one(task):
 sample,key,mass,pfp,pring,pgroup=task;tol=mass*PPM*1e-6;lo=int(np.searchsorted(MASS,mass-tol,'left'));hi=int(np.searchsorted(MASS,mass+tol,'right'))
 records={};invalid=0
 for row in range(lo,hi):
  smi=bytes(SMILES[OFF[row]:OFF[row+1]]).decode('ascii')
  try:
   mol=Chem.MolFromSmiles(smi)
   if mol is None:invalid+=1;continue
   Chem.RemoveStereochemistry(mol);mol=TAUT.Canonicalize(mol);Chem.SanitizeMol(mol);ck=Chem.MolToInchiKey(mol)[:14]
   if not ck or ck in records:continue
   fp=GEN.GetFingerprintAsNumPy(mol).astype(np.uint8);gb=np.asarray(labels_for_mol(mol),dtype=np.uint8)
   rv=np.minimum([rdMolDescriptors.CalcNumRings(mol),rdMolDescriptors.CalcNumAromaticRings(mol),rdMolDescriptors.CalcNumAliphaticRings(mol)],RING_CAP).astype(np.int64)
   records[ck]=(Chem.MolToSmiles(mol,canonical=True,isomericSmiles=False),fp,gb,rv)
  except (ValueError,RuntimeError):
   invalid+=1;continue
 keys=list(records)
 if not keys:return {'sample_id':sample,'metric_key':key,'window_rows':hi-lo,'invalid_rows':invalid,'pool_keys':0,'truth_in_window':False,'truth_rank_fp':None,'truth_rank_multitask':None,'ranked':[]}
 fps=np.stack([records[k][1] for k in keys]).astype(np.float32);groups=np.stack([records[k][2] for k in keys]).astype(np.float32);rings=np.stack([records[k][3] for k in keys]).astype(np.int64)
 overlap=fps@pfp; bits=fps.sum(1); fp_score=overlap/np.maximum(float(pfp.sum())+bits-overlap,1e-12)
 pg=np.clip(pgroup,1e-6,1-1e-6); group_score=(groups*np.log(pg)+(1-groups)*np.log(1-pg)).mean(1)
 pr=np.clip(pring,1e-8,1.0); ring_score=np.log(pr[np.arange(3)[None,:],rings]).mean(1)
 combo=z(fp_score)+.1*z(group_score)+.1*z(ring_score)
 order_fp=sorted(range(len(keys)),key=lambda i:(-float(fp_score[i]),keys[i])); order_combo=sorted(range(len(keys)),key=lambda i:(-float(combo[i]),keys[i]))
 rank_fp={keys[i]:j+1 for j,i in enumerate(order_fp)};rank_combo={keys[i]:j+1 for j,i in enumerate(order_combo)}
 top=[]; selected=set(order_fp[:1000])|set(order_combo[:1000])
 for i in sorted(selected,key=lambda j:(rank_fp[keys[j]],keys[j])):
  top.append({'candidate_metric_key':keys[i],'smiles':records[keys[i]][0],'fingerprint_score':float(fp_score[i]),'fingerprint_rank':rank_fp[keys[i]],'group_log_probability':float(group_score[i]),'ring_log_probability':float(ring_score[i]),'multitask_score':float(combo[i]),'multitask_rank':rank_combo[keys[i]]})
 return {'sample_id':sample,'metric_key':key,'window_rows':hi-lo,'invalid_rows':invalid,'pool_keys':len(keys),'truth_in_window':key in records,'truth_rank_fp':rank_fp.get(key),'truth_rank_multitask':rank_combo.get(key),'ranked':top}

def main():
 assert not (HERE/'candidate_ranked_confirm_top1000.parquet').exists()
 pred=np.load(HERE/'model_predictions.npz');fpk=dict(zip(pred['confirm_metric_key'].tolist(),pred['confirm_fingerprint']));rpk=dict(zip(pred['confirm_metric_key'].tolist(),pred['confirm_ring_probabilities']));gpk=dict(zip(pred['confirm_metric_key'].tolist(),pred['confirm_group_probabilities']))
 q=pd.read_parquet(BASE/'selected_spectra.parquet');q=q[q.partition.eq('confirm')];truth=q.groupby('metric_key',sort=True).agg(mass=('neutral_mass_da','median'),spectra=('train_row_index','size')).reset_index();assert len(truth)==200 and set(truth.metric_key)==set(fpk)
 tasks=[(i,row.metric_key,float(row.mass),fpk[row.metric_key].astype(np.float32),rpk[row.metric_key].astype(np.float32),gpk[row.metric_key].astype(np.float32)) for i,row in enumerate(truth.itertuples(index=False))]
 start=time.monotonic();results=[];partial=HERE/'candidate_rank_partials';partial.mkdir(exist_ok=True)
 for path in partial.glob('*.json.gz'):
  with gzip.open(path,'rt') as f:results.append(json.load(f))
 done={int(x['sample_id']) for x in results};tasks=[t for t in tasks if t[0] not in done]
 if done:print(f'Resuming candidate ranking from {len(done)} saved molecules',flush=True)
 with ProcessPoolExecutor(max_workers=WORKERS,initializer=init) as pool:
  fs=[pool.submit(one,t) for t in tasks]
  for f in as_completed(fs):
   x=f.result();results.append(x)
   with gzip.open(partial/f"{x['sample_id']:03d}.json.gz",'wt') as stream:json.dump(x,stream,separators=(',',':'))
   if len(results)%10==0:print(f'Confirmation mass-window ranking {len(results)}/200 in {time.monotonic()-start:.1f}s',flush=True)
 results.sort(key=lambda x:x['sample_id']); rows=[];meta=[]
 for x in results:
  meta.append({k:x[k] for k in ['metric_key','window_rows','invalid_rows','pool_keys','truth_in_window','truth_rank_fp','truth_rank_multitask']})
  rows.extend({'query_metric_key':x['metric_key'],**r} for r in x['ranked'])
 pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows),preserve_index=False),HERE/'candidate_ranked_confirm_top1000.parquet',compression='zstd')
 pd.DataFrame(meta).to_csv(HERE/'candidate_rank_metadata.csv',index=False)
 info={'structures':200,'mass_filter_ppm':PPM,'mass_window_rows':int(sum(x['window_rows'] for x in results)),'candidate_pool_keys':int(sum(x['pool_keys'] for x in results)),'seconds':time.monotonic()-start,'workers':WORKERS,'descriptor_weights_frozen':{'group_zscore':.1,'ring_zscore':.1},'note':'No candidate is removed by ring/group predictions; fingerprint-only and multitask rankings use the same deduplicated mass-window pool.'}
 (HERE/'candidate_rank_inference.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2))
if __name__=='__main__':main()
