#!/usr/bin/env python3
"""Fit Wilson-style two-arm model to first-free-choice or model probabilities."""
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.cognitive import fit_wilson_model
p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--output',default='outputs/cognitive_fit.json')
p.add_argument('--target',choices=['sampled','expected'],default='sampled');p.add_argument('--probability-column',default='arm_a_branch_probability_restricted')
p.add_argument('--split',default=None);p.add_argument('--group-by',default='participant_group_id,horizon,information_condition');a=p.parse_args()
with a.input.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
if a.split:rows=[r for r in rows if r.get('split')==a.split]
if not rows:raise SystemExit('No input rows matched; refusing to create model results')
groups=defaultdict(list)
for r in rows:
    key=tuple(r.get(c,'') for c in a.group_by.split(','));groups[key].append(r)
out=[]
for key,rs in groups.items():
    def val(r,name,default=0.0):
        s=r.get(name,'');return float(s) if s not in ('',None) else default
    mean=[val(r,'reward_mean_difference') for r in rs]
    info=[val(r,'information_difference') for r in rs]
    # Parser records n_A - n_B; Wilson signed bonus is positive for A more informative.
    info=[0.0 if x==0 else (-1.0 if x>0 else 1.0) for x in info]
    side=[val(r,'side_difference',0.0) for r in rs]
    choice=[float(r.get('human_choice')==r.get('arm_a_original_label')) for r in rs]
    exp=[val(r,a.probability_column) for r in rs] if a.target=='expected' else None
    fit=fit_wilson_model(mean,info,side,choice,expected_probabilities=exp)
    out.append({'group_key':key,'rows':len(rs),'fit':fit,'side_bias_status':'side_difference is zero unless explicitly present; original transcript side-position mapping must be validated before substantive interpretation'})
Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps({'fits':out,'target':a.target},indent=2)+'\n',encoding='utf-8')
print(f'Wrote {len(out)} group fits to {a.output}')
