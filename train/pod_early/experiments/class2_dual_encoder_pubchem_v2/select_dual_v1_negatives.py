"""Select six V1-embedding impostors plus two V1-negative replay entries."""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1';OLD=ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 start=time.monotonic();sample=np.load(HERE/'sampled_pubchem_row_ids.npy',mmap_mode='r');unique_rows=np.load(HERE/'sampled_unique_pubchem_rows.npy',mmap_mode='r');row_keys=np.load(HERE/'sampled_row_metric_keys.npy',mmap_mode='r');cand_keys=np.load(HERE/'sampled_candidate_metric_keys.npy',mmap_mode='r');cand_z=np.load(HERE/'sampled_candidate_embeddings_v1.fp16.npy',mmap_mode='r');spec_z=np.load(HERE/'training_identity_spectrum_embeddings_v1.npy',mmap_mode='r')
 truths=np.load(OLD/'training_structure_keys.npy',mmap_mode='r');ids=np.load(HERE/'sampled_structure_ids.npy',mmap_mode='r');reserved=set(np.load(OLD/'reserved_identity_keys.npy',mmap_mode='r').astype('U14').tolist())
 old_keys=np.load(OLD/'pubchem_hard_negative_metric_keys.npy',mmap_mode='r');old_rows=np.load(OLD/'pubchem_hard_negative_row_ids.npy',mmap_mode='r');old_scores=np.load(OLD/'pubchem_hard_negative_similarity.npy',mmap_mode='r')
 out_keys=np.full((len(truths),8),b'',dtype='S14');out_rows=np.full((len(truths),8),-1,dtype=np.int64);out_scores=np.full((len(truths),8),np.nan,dtype=np.float32);out_source=np.zeros((len(truths),8),dtype=np.uint8)
 valid_counts=np.zeros(len(ids),dtype=np.int16);new_slots=old_slots=0
 for i,sid0 in enumerate(ids):
  sid=int(sid0);rows=sample[i];rows=rows[rows>=0]
  if len(rows):
   rp=np.searchsorted(unique_rows,rows);assert np.all(unique_rows[rp]==rows)
   keys=row_keys[rp];cand={}
   for r,k in zip(rows,keys):
    kb=bytes(k)
    if not kb or kb==bytes(truths[sid]) or kb.decode('ascii') in reserved:continue
    if kb not in cand:cand[kb]=int(r)
   valid_counts[i]=len(cand)
  else:cand={}
  ranked=[]
  if cand:
   ck=np.asarray(sorted(cand),dtype='S14');gi=np.searchsorted(cand_keys,ck);assert np.all(cand_keys[gi]==ck)
   scores=np.asarray(cand_z[gi],dtype=np.float32)@np.asarray(spec_z[sid],dtype=np.float32)
   order=np.lexsort((ck,-scores));ranked=[(bytes(ck[j]),int(cand[bytes(ck[j])]),float(scores[j]),1) for j in order]
  selected=[];selected_keys=set()
  for item in ranked:
   if len(selected)>=6:break
   if item[0] not in selected_keys:selected.append(item);selected_keys.add(item[0])
  # Preserve the old table's highest-ranked distinct candidates as replay.
  replay_added=0
  for j in range(old_keys.shape[1]):
   kb=bytes(old_keys[sid,j])
   if not kb or kb.decode('ascii') in reserved or kb==bytes(truths[sid]) or kb in selected_keys:continue
   selected.append((kb,int(old_rows[sid,j]),float(old_scores[sid,j]),2));selected_keys.add(kb);replay_added+=1
   if replay_added==2:break
  # Fill any shortfall using the next hardest sampled impostors.
  for item in ranked:
   if len(selected)>=8:break
   if item[0] not in selected_keys:selected.append(item);selected_keys.add(item[0])
  for j,item in enumerate(selected[:8]):
   out_keys[sid,j]=item[0];out_rows[sid,j]=item[1];out_scores[sid,j]=item[2];out_source[sid,j]=item[3]
  new_slots+=int(sum(x[3]==1 for x in selected));old_slots+=int(sum(x[3]==2 for x in selected))
  if (i+1)%50_000==0:print(f'selected identity negatives {i+1:,}/{len(ids):,}',flush=True)
 assert not (set(out_keys[out_source>0].astype('U14').tolist())&reserved)
 assert np.all(out_keys[out_source>0]!=np.broadcast_to(truths[ids,None],out_keys[ids].shape)[out_source[ids]>0])
 np.save(HERE/'dual_v2_hard_negative_metric_keys.npy',out_keys);np.save(HERE/'dual_v2_hard_negative_row_ids.npy',out_rows);np.save(HERE/'dual_v2_hard_negative_scores.npy',out_scores);np.save(HERE/'dual_v2_hard_negative_source.npy',out_source)
 report={'fitting_structures':len(ids),'max_sampled_rows_per_identity':int(sample.shape[1]),'mean_valid_distinct_wrong_keys_in_sample':float(valid_counts.mean()),'median_valid_distinct_wrong_keys_in_sample':float(np.median(valid_counts)),'identities_with_six_or_more_valid_sampled_keys':int((valid_counts>=6).sum()),'hard_negative_slots':int((out_source>0).sum()),'dual_v1_mined_slots':int(new_slots),'v1_replay_slots':int(old_slots),'identities_with_8_negatives':int(((out_source>0).sum(axis=1)==8).sum()),'reserved_key_intersection':0,'positive_identity_collision_count':0,'source_policy':'up to six highest V1 dual cosine impostors, then two highest distinct clean V1 fingerprint hard negatives; fill shortfall from next V1 dual impostors','seconds':time.monotonic()-start,'inputs':{'sampled_row_ids_sha256':sha(HERE/'sampled_pubchem_row_ids.npy'),'sampled_row_keys_sha256':sha(HERE/'sampled_row_metric_keys.npy'),'candidate_embeddings_sha256':sha(HERE/'sampled_candidate_embeddings_v1.fp16.npy'),'query_embeddings_sha256':sha(HERE/'training_identity_spectrum_embeddings_v1.npy'),'reserved_keys_sha256':sha(OLD/'reserved_identity_keys.npy')},'outputs':{}}
 for name in ('dual_v2_hard_negative_metric_keys.npy','dual_v2_hard_negative_row_ids.npy','dual_v2_hard_negative_scores.npy','dual_v2_hard_negative_source.npy'):report['outputs'][name]=sha(HERE/name)
 (HERE/'negative_mining_manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
