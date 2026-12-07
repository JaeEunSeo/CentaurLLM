#!/usr/bin/env python3
"""Pick one residual layer by participant-grouped linear probes on SAE Training activations.

Rule (fixed in advance): mean cross-validated R^2 over the task variables present,
then the EARLIEST layer reaching >= 95% of the best layer's score.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input-dir',required=True,type=Path,help='holds layer_<L>_train.pt and layer_<L>_train_metadata.csv')
p.add_argument('--layers',required=True);p.add_argument('--output',required=True,type=Path)
p.add_argument('--baseline',type=Path,help='optional baseline CSV; adds the model choice logit as a probe target')
p.add_argument('--variant');p.add_argument('--max-rows',type=int,default=4000);p.add_argument('--seed',type=int,default=42)
p.add_argument('--fallback-layer',type=int,default=16);a=p.parse_args()
layers=[int(x) for x in a.layers.split(',')]
TARGETS=['reward_mean_difference','information_difference','horizon']

scores={}
for layer in layers:
    x=torch.load(a.input_dir/f'layer_{layer}_train.pt',map_location='cpu',weights_only=True).float().numpy()
    meta=pd.read_csv(a.input_dir/f'layer_{layer}_train_metadata.csv',dtype=str)
    if len(x)!=len(meta):raise ValueError(f'Row mismatch at layer {layer}')
    if set(meta['split'])!={'SAE Training'}:raise ValueError('Layer selection may use the SAE Training split only')
    if a.baseline:
        b=pd.read_csv(a.baseline,dtype=str)
        if a.variant:b=b[b['prompt_variant']==a.variant]
        prob=pd.to_numeric(b.set_index('unique_prompt_id')['arm_a_branch_probability_restricted'],errors='coerce').clip(1e-4,1-1e-4)
        meta['model_choice_logit']=meta['unique_prompt_id'].map(np.log(prob/(1-prob)))
    keep=np.random.default_rng(a.seed).permutation(len(x))[:a.max_rows]
    x,meta=x[keep],meta.iloc[keep]
    groups=meta['participant_group_id'].to_numpy()
    probe=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(1,5,5)))
    row={}
    for target in TARGETS+['model_choice_logit']:
        if target not in meta:continue
        y=pd.to_numeric(meta[target],errors='coerce').to_numpy(float);ok=np.isfinite(y)
        if ok.sum()<200 or np.std(y[ok])==0:continue
        pred=cross_val_predict(probe,x[ok],y[ok],groups=groups[ok],cv=GroupKFold(5))
        row[target]=float(1-np.sum((y[ok]-pred)**2)/np.sum((y[ok]-y[ok].mean())**2))
    scores[layer]={'targets':row,'mean_r2':float(np.mean(list(row.values()))) if row else None}
    print(layer,scores[layer],flush=True)

valid={l:s['mean_r2'] for l,s in scores.items() if s['mean_r2'] is not None}
if valid and max(valid.values())>0:
    chosen=min(l for l,v in valid.items() if v>=0.95*max(valid.values()));reason='earliest layer within 95% of best mean probe R^2'
else:
    chosen=a.fallback_layer;reason='no usable probe target; fallback layer'
a.output.write_text(json.dumps({'chosen_layer':chosen,'rule':reason,'scores':scores,'rows_per_layer':a.max_rows,'seed':a.seed},indent=2)+'\n')
print(chosen)
