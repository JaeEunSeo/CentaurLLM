#!/usr/bin/env python3
"""Create a reproducible participant-grouped internal SAE train/validation set."""
import argparse,csv,json,sys,os
from pathlib import Path
import torch
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.data_split import grouped_train_validation_indices
from centaur_pipeline.provenance import file_sha256

def atomic_torch_save(value,path):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--activations',required=True,type=Path);p.add_argument('--metadata',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--validation-fraction',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if not a.activations.is_file() or not a.metadata.is_file():raise FileNotFoundError('Real SAE Training activations and metadata are required')
    x=torch.load(a.activations,map_location='cpu',weights_only=True)
    meta=pd.read_csv(a.metadata,dtype=str).fillna('')
    if x.ndim!=2 or len(x)!=len(meta):raise ValueError('Activation rows and metadata must be aligned [N, hidden_dim]')
    if 'unique_prompt_id' not in meta or meta['unique_prompt_id'].duplicated().any():raise ValueError('Metadata requires unique prompt IDs')
    if 'split' not in meta or set(meta['split'])!={'SAE Training'}:raise ValueError('Only the outer SAE Training split may enter this internal partition')
    train_ix,val_ix=grouped_train_validation_indices(meta,a.validation_fraction,a.seed)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,ix in (('train',train_ix),('internal_validation',val_ix)):
        atomic_torch_save(x[ix],a.output_dir/f'{name}_activations.pt')
        meta.iloc[ix].to_csv(a.output_dir/f'{name}_metadata.csv',index=False)
    train_groups=set(meta.iloc[train_ix]['participant_group_id']);val_groups=set(meta.iloc[val_ix]['participant_group_id'])
    report={'status':'created','outer_split':'SAE Training','seed':a.seed,'validation_fraction_requested':a.validation_fraction,
      'train_rows':len(train_ix),'validation_rows':len(val_ix),'train_groups':len(train_groups),'validation_groups':len(val_groups),
      'group_overlap':sorted(train_groups&val_groups),'input_activation_sha256':file_sha256(a.activations),
      'input_metadata_sha256':file_sha256(a.metadata),'purpose':'Internal SAE reconstruction/hyperparameter validation only; outer study split unchanged'}
    (a.output_dir/'internal_split_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
