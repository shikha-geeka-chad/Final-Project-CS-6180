"""Evaluate the frozen multitask encoder on existing Class 2 tune/confirm identities."""
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];V3=ROOT/'experiments/spectrum_smiles_group_supervision_v3';V2=ROOT/'experiments/spectrum_smiles_mass_encoding_v2';BASE=ROOT/'experiments/class2_pubchem_fingerprint_v1'
from model import SpectrumStructureModel
sys.path.insert(0,str(V3));from data import Corpus

@torch.no_grad()
def predict_eval(model,corpus,eval_rows,row_structure_index,targets):
 model.eval(); out=[]
 for start in range(0,len(eval_rows),64):
  inds=eval_rows[start:start+64]; inputs=corpus.inputs(inds)
  with torch.autocast('cuda',dtype=torch.bfloat16): pred=model(*inputs)
  fp=pred['fingerprint_logits'].float().sigmoid().cpu().numpy(); ring=pred['ring_logits'].float().softmax(-1).cpu().numpy(); group=pred['group_logits'].float().sigmoid().cpu().numpy()
  out.extend((int(i),fp[j],ring[j],group[j]) for j,i in enumerate(inds))
 by={}
 for row,fp,ring,group in out: by.setdefault(int(row_structure_index[row]),[]).append((fp,ring,group))
 ids=sorted(by); pfp=np.stack([np.mean([x[0] for x in by[i]],axis=0) for i in ids]); pring=np.stack([np.mean([x[1] for x in by[i]],axis=0) for i in ids]); pgroup=np.stack([np.mean([x[2] for x in by[i]],axis=0) for i in ids])
 return {'structure_ids':ids,'fp':pfp,'ring':pring,'group':pgroup,'yfp':targets['fingerprint'][ids].astype(np.float32),'yr':targets['ring_counts'][ids].astype(np.int64),'yg':targets['group_labels'][ids].astype(np.float32)}

def average_precision(y,p):
 order=np.argsort(-p,kind='stable'); y=y[order].astype(bool); hits=np.cumsum(y); pos=int(y.sum())
 return float(np.sum((hits/np.arange(1,len(y)+1))*y)/max(pos,1))
def auc(y,p):
 y=y.astype(bool); pos=int(y.sum()); neg=len(y)-pos
 if not pos or not neg:return float('nan')
 order=np.argsort(p,kind='stable'); ranks=np.empty(len(p),float); vals=p[order]; i=0
 while i<len(vals):
  j=i+1
  while j<len(vals) and vals[j]==vals[i]:j+=1
  ranks[order[i:j]]=(i+j-1)/2+1; i=j
 return float((ranks[y].sum()-pos*(pos+1)/2)/(pos*neg))
def summarize(pred):
 y=pred['yfp']; p=pred['fp']; res={'structures':len(y),'fingerprint_bit_mse':float(((p-y)**2).mean()),'fingerprint_micro_roc_auc':auc(y.ravel(),p.ravel()),'fingerprint_micro_average_precision':average_precision(y.ravel(),p.ravel()),'true_bit_prevalence':float(y.mean()),'mean_true_bits':float(y.sum(1).mean()),'mean_predicted_bits_at_0_5':float((p>=.5).sum(1).mean()),'mean_top32_precision':float(np.take_along_axis(y,np.argsort(p,axis=1)[:,-32:],axis=1).sum(1).mean()/32),'mean_top32_recall':float(np.mean(np.take_along_axis(y,np.argsort(p,axis=1)[:,-32:],axis=1).sum(1)/np.maximum(y.sum(1),1)))}
 g={}
 for j,name in enumerate(['alcohol','aromatic_ring','amine','carboxylic_acid']):
  yt=pred['yg'][:,j].astype(int); yp=pred['group'][:,j]
  g[name]={'positives':int(yt.sum()),'prevalence':float(yt.mean()),'average_precision':average_precision(yt,yp),'auroc':auc(yt,yp),'brier':float(np.mean((yt-yp)**2))}
 res['chemical_groups']=g
 bins=np.arange(16,dtype=np.float32); expected=(pred['ring']*bins[None,None,:]).sum(-1);
 res['ring_counts']={name:{'mae':float(np.abs(expected[:,j]-pred['yr'][:,j]).mean()),'categorical_accuracy':float((pred['ring'][:,j].argmax(-1)==pred['yr'][:,j]).mean())} for j,name in enumerate(['total','aromatic','aliphatic'])}
 return res

def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 data=np.load(HERE/'structure_labels.npz'); targets={k:data[k] for k in ['fingerprint','ring_counts','group_labels']}; rowids=np.load(HERE/'row_structure_index.npy',mmap_mode='r'); keys=data['metric_key']
 corpus=Corpus(); ck=torch.load(HERE/'best.pt',map_location='cpu',weights_only=False)
 settings=json.loads((V3/'dataset_settings.json').read_text()); model=SpectrumStructureModel(len(settings['adduct_vocabulary'])+1,len(settings['instrument_vocabulary'])+1,ring_classes=16).cuda().eval(); model.load_state_dict(ck['model'])
 frame=pd.read_parquet(BASE/'selected_spectra.parquet'); summaries={}; predictions={}
 for part in ['tune','confirm']:
  sub=frame[frame.partition.eq(part)].sort_values('train_row_index'); rows=sub.train_row_index.to_numpy(np.int64)
  pred=predict_eval(model,corpus,rows,rowids,targets)
  summaries[part]=summarize(pred); predictions[part]=pred
  rowsout=[]
  for i,sid in enumerate(pred['structure_ids']):
   d={'metric_key':keys[sid],'fingerprint_bit_mse':float(((pred['fp'][i]-pred['yfp'][i])**2).mean()),'true_fingerprint_bits':int(pred['yfp'][i].sum()),'predicted_bits_at_0_5':int((pred['fp'][i]>=.5).sum())}
   for j,name in enumerate(['total','aromatic','aliphatic']):d[f'true_{name}_rings']=int(pred['yr'][i,j]);d[f'predicted_{name}_rings']=float((pred['ring'][i,j]*np.arange(16)).sum())
   for j,name in enumerate(['alcohol','aromatic_ring','amine','carboxylic_acid']):d[f'true_{name}']=int(pred['yg'][i,j]);d[f'probability_{name}']=float(pred['group'][i,j])
   rowsout.append(d)
  pd.DataFrame(rowsout).to_csv(HERE/f'{part}_structure_predictions.csv',index=False)
 # Existing ridge baseline evaluated on the same confirmation spectra and canonical-tautomer fingerprint labels.
 conf=frame[frame.partition.eq('confirm')].sort_values('train_row_index').reset_index(drop=True)
 sys.path.insert(0,str(ROOT/'experiments/class1_cosine_fixed_v1'));from run import load_selected_peaks
 sys.path.insert(0,str(ROOT/'experiments/class2_pubchem_fingerprint_v1'));from train import feature_matrix,predict
 import pyarrow.parquet as pq
 spectra=load_selected_peaks(pq.ParquetFile(ROOT/'data/train.parquet'),dict(zip(conf.train_row_index.astype(int),conf.precursor_mz.astype(float))))
 ridge=predict(feature_matrix(conf,spectra),np.load(BASE/'ridge_weights.npy'))
 ridge_by={k:ridge[part.index.to_numpy()].mean(0) for k,part in conf.groupby('metric_key',sort=True)}
 new=predictions['confirm']; model_by={keys[sid]:new['fp'][i] for i,sid in enumerate(new['structure_ids'])}
 common=sorted(set(ridge_by)&set(model_by)); truth={keys[sid]:new['yfp'][i] for i,sid in enumerate(new['structure_ids'])}
 ridge_mse=float(np.mean([np.square(ridge_by[k]-truth[k]).mean() for k in common])); model_mse=float(np.mean([np.square(model_by[k]-truth[k]).mean() for k in common]))
 summaries['confirm']['ridge_baseline_same_confirm_rows']={'structures':len(common),'fingerprint_bit_mse':ridge_mse,'mean_top32_precision':float(np.mean([truth[k][np.argsort(ridge_by[k])[-32:]].sum()/32 for k in common])),'mean_top32_recall':float(np.mean([truth[k][np.argsort(ridge_by[k])[-32:]].sum()/max(truth[k].sum(),1) for k in common]))}
 summaries['confirm']['multitask_vs_ridge_mse_relative_reduction']=float(1-model_mse/ridge_mse)
 np.savez_compressed(HERE/'model_predictions.npz', tune_metric_key=keys[predictions['tune']['structure_ids']], tune_fingerprint=predictions['tune']['fp'], tune_ring_probabilities=predictions['tune']['ring'], tune_group_probabilities=predictions['tune']['group'], confirm_metric_key=keys[predictions['confirm']['structure_ids']], confirm_fingerprint=predictions['confirm']['fp'], confirm_ring_probabilities=predictions['confirm']['ring'], confirm_group_probabilities=predictions['confirm']['group'])
 out={'checkpoint_epoch':ck['selected_epoch'],'checkpoint_selection':'tune structure-averaged Morgan bit MSE','evaluation':'The 200 Class 2 confirmation identities were excluded from fitting; they have earlier been used for ridge diagnostics, so report as comparative development, not a new untouched set.','results':summaries,'fixed_v1_evaluation_not_used':True,'final_holdout_used':False}
 (HERE/'evaluation_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
