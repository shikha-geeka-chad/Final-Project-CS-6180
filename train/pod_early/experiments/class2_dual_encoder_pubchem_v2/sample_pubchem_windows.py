"""Deterministically sample up to 128 PubChem rows per fitting mass window."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
V1=ROOT/'experiments/class2_spectrum_structure_hard_negative_pubchem_v1'; CAT=ROOT/'data/catalogs/casmi26-pubchem-tier'
SEED=20261105; PPM=10.; MAX_SAMPLE=128
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 keys=np.load(V1/'training_structure_keys.npy',mmap_mode='r'); masses=np.load(V1/'training_query_neutral_masses.npy',mmap_mode='r'); pc_mass=np.load(CAT/'pc_mass.npy',mmap_mode='r')
 sids=np.flatnonzero(np.isfinite(masses)).astype(np.int32)
 assert len(sids)==266_155
 sampled=np.lib.format.open_memmap(HERE/'sampled_pubchem_row_ids.npy',mode='w+',dtype=np.int64,shape=(len(sids),MAX_SAMPLE));sampled[:]=-1
 window_count=np.zeros(len(sids),dtype=np.int32)
 for i,sid in enumerate(sids):
  m=float(masses[sid]);tol=m*PPM*1e-6
  lo=int(np.searchsorted(pc_mass,m-tol,side='left'));hi=int(np.searchsorted(pc_mass,m+tol,side='right'));n=hi-lo;window_count[i]=n
  take=min(MAX_SAMPLE,n)
  if take:
   rng=np.random.default_rng(SEED+int(sid)); sampled[i,:take]=rng.choice(n,size=take,replace=False).astype(np.int64)+lo
  if (i+1)%50_000==0: print(f'sampled {i+1:,}/{len(sids):,} identities',flush=True)
 sampled.flush()
 unique=np.unique(np.asarray(sampled[sampled>=0]));np.save(HERE/'sampled_unique_pubchem_rows.npy',unique)
 report={'seed':SEED,'ppm':PPM,'maximum_rows_per_identity':MAX_SAMPLE,'fit_identities':len(sids),'window_row_count':{'min':int(window_count.min()),'median':float(np.median(window_count)),'mean':float(window_count.mean()),'p10':int(np.quantile(window_count,.1)),'p90':int(np.quantile(window_count,.9)),'identities_with_under_128':int((window_count<MAX_SAMPLE).sum()),'identities_with_empty_window':int((window_count==0).sum())},'sampled_slots':int(np.sum(sampled>=0)),'unique_pubchem_rows_to_score':int(len(unique)),'input_hashes':{'training_structure_keys.npy':sha(V1/'training_structure_keys.npy'),'training_query_neutral_masses.npy':sha(V1/'training_query_neutral_masses.npy'),'pc_mass.npy':sha(CAT/'pc_mass.npy')},'outputs':{'sampled_pubchem_row_ids.npy':sha(HERE/'sampled_pubchem_row_ids.npy'),'sampled_unique_pubchem_rows.npy':sha(HERE/'sampled_unique_pubchem_rows.npy')}}
 (HERE/'sampling_manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
