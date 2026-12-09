#!/usr/bin/env python3
"""Fit Wilson-style two-arm model to first-free-choice or model probabilities.

Input rows must carry the covariates themselves (a contexts+results join);
missing or non-finite covariates are an error, never silently set to 0.
Bias term B (`--bias-term`):
- first_label (default): s = +1 on every row, so B is a bias toward arm A. Arm A is the
  label named first in the instructions ("labeled X and Y"), so B is a first-presented-label
  bias. Transcripts carry no left/right position, so a spatial side bias cannot be estimated.
- side_column: use a `side_difference` column (legacy; skipped if the column is absent).
- none: do not fit B.
"""
import argparse,csv,json,math,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.cognitive import fit_wilson_model

MAX_ERRORS_SHOWN=10

def parse_float(r,name,errors):
    s=(r.get(name) or '').strip()
    try:
        v=float(s)
        if not math.isfinite(v):raise ValueError
        return v
    except ValueError:
        errors.append(f"{r.get('unique_prompt_id','<no id>')}: {name}={s!r}");return None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',default='outputs/cognitive_fit.json')
    p.add_argument('--target',choices=['sampled','expected'],default='sampled');p.add_argument('--probability-column',default='arm_a_branch_probability_restricted')
    p.add_argument('--split',default=None);p.add_argument('--group-by',default='participant_group_id,horizon,information_condition')
    p.add_argument('--bias-term',choices=['first_label','side_column','none'],default='first_label',
                   help='first_label: B = bias toward arm A, the label named first in the instructions')
    a=p.parse_args()
    with a.input.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);header=set(reader.fieldnames or []);rows=list(reader)
    group_cols=[c.strip() for c in a.group_by.split(',') if c.strip()]
    choice_col='human_choice' if 'human_choice' in header else 'target_human_choice'
    required=['reward_mean_difference','information_difference',*group_cols]
    if a.split:required.append('split')
    if a.target=='sampled':required+=[choice_col,'arm_a_original_label','arm_b_original_label']
    else:required.append(a.probability_column)
    missing=[c for c in required if c not in header]
    if missing:raise SystemExit(f'Input is missing required columns: {", ".join(missing)} '
                                '(join contexts covariates to the model/human rows by unique_prompt_id first)')
    if a.split:rows=[r for r in rows if r.get('split')==a.split]
    if not rows:raise SystemExit('No input rows matched; refusing to create model results')
    has_side=a.bias_term=='side_column' and 'side_difference' in header and any((r.get('side_difference') or '').strip() for r in rows)

    groups=defaultdict(list)
    for r in rows:groups[tuple(r.get(c,'') for c in group_cols)].append(r)
    errors=[];prepared=[]
    for key,rs in groups.items():
        mean,info,side,choice,exp=[],[],[],[],[]
        for r in rs:
            m=parse_float(r,'reward_mean_difference',errors);i=parse_float(r,'information_difference',errors)
            s=parse_float(r,'side_difference',errors) if has_side else (1.0 if a.bias_term=='first_label' else 0.0)
            if a.target=='sampled':
                h=r.get(choice_col);la=r.get('arm_a_original_label');lb=r.get('arm_b_original_label')
                if h not in (la,lb) or not h:errors.append(f"{r.get('unique_prompt_id','<no id>')}: {choice_col}={h!r} is neither arm label ({la!r}, {lb!r})");c=None
                else:c=float(h==la)
            else:
                c=parse_float(r,a.probability_column,errors)
            if None in (m,i,s,c):continue
            # Parser records n_A - n_B; Wilson signed bonus is positive for A more informative.
            mean.append(m);info.append(0.0 if i==0 else (-1.0 if i>0 else 1.0));side.append(s)
            if a.target=='sampled':choice.append(c)
            else:choice.append(0.0);exp.append(c)
        prepared.append((key,rs,mean,info,side,choice,exp if a.target=='expected' else None))
    if errors:
        shown='\n  '.join(errors[:MAX_ERRORS_SHOWN])
        raise SystemExit(f'{len(errors)} invalid value(s); refusing to fit with missing covariates:\n  {shown}'
                         +(f'\n  ... and {len(errors)-MAX_ERRORS_SHOWN} more' if len(errors)>MAX_ERRORS_SHOWN else ''))

    out=[]
    for key,rs,mean,info,side,choice,exp in prepared:
        fit=fit_wilson_model(mean,info,side,choice,expected_probabilities=exp)
        notes=[]
        if not fit['alpha_identifiable']:notes.append('information bonus not identifiable: no information difference in this group (e.g. [2,2] games)')
        if a.bias_term=='none':notes.append('bias term not fitted (--bias-term none)')
        elif a.bias_term=='side_column' and not has_side:notes.append('side term not fitted: input has no side_difference; transcript side-position mapping is unverified')
        elif a.bias_term=='side_column' and not fit['side_bias_identifiable']:notes.append('side term not identifiable: side_difference is zero in this group')
        out.append({'group_key':dict(zip(group_cols,key)),'rows':len(rs),'fit':fit,'notes':notes})
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    bias_meaning={'first_label':'side_bias = bias toward arm A (first label named in the instructions); positive favours arm A',
                  'side_column':'side_bias = coefficient on side_difference','none':'not fitted'}[a.bias_term]
    Path(a.output).write_text(json.dumps({'fits':out,'target':a.target,'group_by':group_cols,'bias_term':a.bias_term,
        'bias_term_meaning':bias_meaning,'side_difference_present':has_side},indent=2)+'\n',encoding='utf-8')
    print(f'Wrote {len(out)} group fits to {a.output}')

if __name__=='__main__':main()
