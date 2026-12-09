#!/usr/bin/env python3
"""Create a reproducible, prompt-leakage-safe internal SAE partition."""
import argparse,csv,hashlib,json,sys,os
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
    p.add_argument('--contexts',type=Path,help='Optional aligned SAE Training context CSV used to join exact hashes for all three prompt variants by unique_prompt_id.')
    p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--validation-fraction',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--legacy-participant-only',action='store_true',
      help='Explicitly allow a participant-group-only split when all three exact prompt variants/hashes are unavailable. This does not prevent duplicate-prompt leakage.')
    a=p.parse_args()
    if not a.activations.is_file() or not a.metadata.is_file():raise FileNotFoundError('Real SAE Training activations and metadata are required')
    x=torch.load(a.activations,map_location='cpu',weights_only=True)
    meta=pd.read_csv(a.metadata,dtype=str).fillna('')
    if a.contexts is not None:
        if not a.contexts.is_file():raise FileNotFoundError(f'Context CSV not found: {a.contexts}')
        prompt_columns=('full_prefix_prompt','game_local_prompt','game_local_with_instructions_prompt')
        hash_columns=tuple(f'{name}_sha256' for name in prompt_columns)
        by_id={}
        with a.contexts.open(newline='',encoding='utf-8') as f:
            reader=csv.DictReader(f)
            required={'unique_prompt_id','participant_group_id','split',*prompt_columns}
            missing=required-set(reader.fieldnames or [])
            if missing:raise ValueError(f'Context CSV is missing required columns: {sorted(missing)}')
            for row in reader:
                uid=row['unique_prompt_id']
                if not uid or uid in by_id:raise ValueError(f'Context CSV has missing or duplicate unique_prompt_id: {uid!r}')
                if row['split']!='SAE Training':raise ValueError('Context CSV may contain only the outer SAE Training split')
                if not all(row.get(c) for c in prompt_columns):raise ValueError(f'Context has an empty prompt variant: {uid}')
                by_id[uid]=(row['participant_group_id'],row['split'],*(hashlib.sha256(row[c].encode('utf-8')).hexdigest() for c in prompt_columns))
        if 'unique_prompt_id' not in meta:raise ValueError('Metadata requires unique_prompt_id to join context prompt hashes')
        if meta['unique_prompt_id'].duplicated().any():raise ValueError('Metadata unique_prompt_id values must be unique')
        missing_ids=set(meta['unique_prompt_id'])-set(by_id)
        if missing_ids:raise ValueError(f'{len(missing_ids)} metadata IDs are missing from --contexts')
        for column in ('participant_group_id','split'):
            if column not in meta:raise ValueError(f'Metadata is missing {column!r}')
        for i,row in meta.iterrows():
            context=by_id[row['unique_prompt_id']]
            if str(row['participant_group_id'])!=context[0] or str(row['split'])!=context[1]:
                raise ValueError(f'Metadata/context group or split mismatch for unique_prompt_id {row["unique_prompt_id"]}')
        for j,column in enumerate(hash_columns,start=2):meta[column]=meta['unique_prompt_id'].map(lambda uid:by_id[uid][j])
    if x.ndim!=2 or len(x)!=len(meta):raise ValueError('Activation rows and metadata must be aligned [N, hidden_dim]')
    if 'unique_prompt_id' not in meta or meta['unique_prompt_id'].duplicated().any():raise ValueError('Metadata requires unique prompt IDs')
    if 'split' not in meta or set(meta['split'])!={'SAE Training'}:raise ValueError('Only the outer SAE Training split may enter this internal partition')
    train_ix,val_ix,split_report=grouped_train_validation_indices(
      meta,a.validation_fraction,a.seed,
      allow_legacy_participant_only=a.legacy_participant_only,return_report=True)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,ix in (('train',train_ix),('internal_validation',val_ix)):
        atomic_torch_save(x[ix],a.output_dir/f'{name}_activations.pt')
        meta.iloc[ix].to_csv(a.output_dir/f'{name}_metadata.csv',index=False)
    train_groups=set(meta.iloc[train_ix]['participant_group_id']);val_groups=set(meta.iloc[val_ix]['participant_group_id'])
    report={'status':'created','outer_split':'SAE Training','seed':a.seed,
      **split_report,'train_groups':len(train_groups),'validation_groups':len(val_groups),
      'group_overlap_count':len(train_groups&val_groups),'input_activation_sha256':file_sha256(a.activations),
      'input_metadata_sha256':file_sha256(a.metadata),'purpose':'Internal SAE reconstruction/hyperparameter validation only; outer study split unchanged'}
    (a.output_dir/'internal_split_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
