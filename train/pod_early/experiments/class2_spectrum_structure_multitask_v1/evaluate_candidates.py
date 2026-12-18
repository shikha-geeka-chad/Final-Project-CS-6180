"""Evaluate fingerprint-only and fixed multitask candidate scores on Class 2 confirmation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent

def summarize(ranks):
    x=pd.Series(ranks,dtype='float64')
    rr=np.where(x.le(25),1/np.maximum(x.to_numpy(),1),0.0)
    return {'rank1':int(x.eq(1).sum()),'top5':int(x.le(5).sum()),'top25':int(x.le(25).sum()),'mrr25':float(rr.mean())}

def main():
    meta=pd.read_csv(HERE/'candidate_rank_metadata.csv')
    result=meta.rename(columns={'truth_rank_fp':'fingerprint_rank','truth_rank_multitask':'multitask_rank'}).copy()
    result['fingerprint_rr25']=np.where(result.fingerprint_rank.le(25),1/np.maximum(result.fingerprint_rank,1),0.0)
    result['multitask_rr25']=np.where(result.multitask_rank.le(25),1/np.maximum(result.multitask_rank,1),0.0)
    result.to_csv(HERE/'candidate_ranking_results.csv',index=False)
    f=result.fingerprint_rank; m=result.multitask_rank
    f_inf=f.fillna(np.inf); m_inf=m.fillna(np.inf)
    out={
      'evaluation':'Class 2 identity-disjoint 200 confirmation structures; this cohort was used for earlier ridge diagnostics, so comparative development only',
      'structures':len(result),
      'coverage':{
        'truth_in_attached_pubchem_mass_window':int(result.truth_in_window.sum()),
        'truth_in_fingerprint_top1000':int(f.le(1000).sum()),
        'truth_in_multitask_top1000':int(m.le(1000).sum()),
        'truth_in_fingerprint_top25':int(f.le(25).sum()),
        'truth_in_multitask_top25':int(m.le(25).sum())},
      'fingerprint_only':summarize(f),
      'fingerprint_plus_groups_and_rings':summarize(m),
      'paired':{
        'top25_gains':int(((f_inf>25)&(m_inf<=25)).sum()),
        'top25_losses':int(((f_inf<=25)&(m_inf>25)).sum()),
        'rank1_gains':int(((f_inf!=1)&(m_inf==1)).sum()),
        'rank1_losses':int(((f_inf==1)&(m_inf!=1)).sum())},
      'candidate_scores':'Each query uses the same deduplicated PubChem ±10 ppm pool; soft Morgan Tanimoto is the primary score. The auxiliary score adds within-query z-scored mean group log-likelihood and mean ring-count log-likelihood, each with fixed weight 0.1. No candidates are filtered by descriptor predictions.'}
    (HERE/'candidate_evaluation_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
