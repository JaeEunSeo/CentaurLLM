#!/usr/bin/env python3
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.discovery import discover_feature_associations
p=argparse.ArgumentParser();p.add_argument('--activations',required=True);p.add_argument('--metadata',required=True);p.add_argument('--output',required=True);p.add_argument('--discovery-split',default='Feature Discovery');p.add_argument('--validation-split',default='Feature Validation');a=p.parse_args()
act_path=Path(a.activations)
acts=torch.load(act_path,map_location='cpu',weights_only=True).numpy() if act_path.suffix=='.pt' else np.load(act_path,mmap_mode='r')
with open(a.metadata,encoding='utf-8',newline='') as f:meta=list(csv.DictReader(f))
import pandas as pd
for row in meta:
    for c in ('horizon','reward_mean_difference','prompt_token_length','more_informative_arm_choice_probability','lower_observed_mean_arm_choice_probability'):
        if row.get(c,'')!='':row[c]=float(row[c])
res=discover_feature_associations(acts,pd.DataFrame(meta),discovery_split=a.discovery_split,validation_split=a.validation_split)
Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(res,indent=2)+'\n',encoding='utf-8');print(f'Feature-outcome tests: {len(res)}')
