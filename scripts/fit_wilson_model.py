#!/usr/bin/env python3
"""Fit Wilson-style two-arm model to first-free-choice or model probabilities.

Input rows must carry the covariates themselves (a contexts+results join);
missing or non-finite covariates are an error, never silently set to 0.
Bias term (`--bias-term`):
- first_label (default): fit first_label_bias, a bias toward arm A, the label named first
  in the instructions ("labeled X and Y"). Transcripts carry no left/right position, so the
  spatial side bias of Wilson et al. (2014) cannot be estimated.
- none: do not fit a bias term.
"""
import argparse,csv,json,math,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.cognitive import fit_wilson_model
from centaur_pipeline.label_order import inspect_arm_label_order
from centaur_pipeline.provenance import file_sha256, fingerprint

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
    p.add_argument('--contexts',type=Path,help='source contexts CSV with full_prefix_prompt and original arm labels')
    p.add_argument('--label-order-report',type=Path,help='output from scripts/validate_arm_label_order.py for the same contexts and split')
    p.add_argument('--target',choices=['sampled','expected'],default='sampled');p.add_argument('--probability-column',default='arm_a_branch_probability_restricted')
    p.add_argument('--split',default=None);p.add_argument('--group-by',default='participant_group_id,horizon,information_condition')
    p.add_argument('--bias-term',choices=['first_label','none'],default='first_label',
                   help='first_label: fit first_label_bias, a bias toward arm A (the label named first in the instructions)')
    a=p.parse_args()
    if a.bias_term=='first_label' and (a.contexts is None or a.label_order_report is None or a.split is None):
        raise SystemExit('--bias-term first_label requires --contexts, --label-order-report, and --split')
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

    label_validation=None
    if a.bias_term=='first_label':
        if not a.contexts.is_file() or not a.label_order_report.is_file():raise FileNotFoundError('Contexts and label-order report must exist')
        report=json.loads(a.label_order_report.read_text(encoding='utf-8'))
        report_payload={k:v for k,v in report.items() if k!='report_fingerprint'}
        if report.get('report_fingerprint')!=fingerprint(report_payload):raise ValueError('Label-order report fingerprint is invalid')
        context_sha=file_sha256(a.contexts)
        if report.get('contexts_sha256')!=context_sha or report.get('split')!=a.split or report.get('status')!='PASS':
            raise ValueError('Label-order report does not validate this contexts file and split')
        with a.contexts.open(encoding='utf-8',newline='') as f:
            context_rows=list(csv.DictReader(f))
        context_by_id={}
        for r in context_rows:
            if r.get('split')!=a.split:continue
            uid=r.get('unique_prompt_id')
            if not uid or uid in context_by_id:raise ValueError('Context IDs are missing or duplicated for label-order join')
            context_by_id[uid]=r
        for r in rows:
            uid=r.get('unique_prompt_id')
            c=context_by_id.get(uid)
            if c is None:raise ValueError(f'No label-validated context for fit row {uid!r}')
            if (r.get('arm_a_original_label')!=c.get('arm_a_original_label')
                    or r.get('arm_b_original_label')!=c.get('arm_b_original_label')):
                raise ValueError(f'Arm label mismatch between fit input and source context for {uid}')
            result=inspect_arm_label_order(c.get('full_prefix_prompt'),c.get('arm_a_original_label'),c.get('arm_b_original_label'))
            if result['status']!='validated':raise ValueError(f'Label order {result["status"]} for fit row {uid}')
        label_validation={"contexts_sha256":context_sha,"report_fingerprint":report['report_fingerprint'],
            "split":a.split,"fit_rows_checked":len(rows),"status":"PASS"}

    groups=defaultdict(list)
    for r in rows:groups[tuple(r.get(c,'') for c in group_cols)].append(r)
    errors=[];prepared=[]
    for key,rs in groups.items():
        mean,info,choice,exp=[],[],[],[]
        for r in rs:
            m=parse_float(r,'reward_mean_difference',errors);i=parse_float(r,'information_difference',errors)
            if a.target=='sampled':
                h=r.get(choice_col);la=r.get('arm_a_original_label');lb=r.get('arm_b_original_label')
                if h not in (la,lb) or not h:errors.append(f"{r.get('unique_prompt_id','<no id>')}: {choice_col}={h!r} is neither arm label ({la!r}, {lb!r})");c=None
                else:c=float(h==la)
            else:
                c=parse_float(r,a.probability_column,errors)
            if None in (m,i,c):continue
            # Parser records n_A - n_B; Wilson signed bonus is positive for A more informative.
            mean.append(m);info.append(0.0 if i==0 else (-1.0 if i>0 else 1.0))
            if a.target=='sampled':choice.append(c)
            else:choice.append(0.0);exp.append(c)
        prepared.append((key,rs,mean,info,choice,exp if a.target=='expected' else None))
    if errors:
        shown='\n  '.join(errors[:MAX_ERRORS_SHOWN])
        raise SystemExit(f'{len(errors)} invalid value(s); refusing to fit with missing covariates:\n  {shown}'
                         +(f'\n  ... and {len(errors)-MAX_ERRORS_SHOWN} more' if len(errors)>MAX_ERRORS_SHOWN else ''))

    out=[]
    for key,rs,mean,info,choice,exp in prepared:
        fit=fit_wilson_model(mean,info,choice,expected_probabilities=exp,fit_first_label_bias=a.bias_term=='first_label')
        notes=[]
        if not fit['alpha_identifiable']:notes.append('information bonus not identifiable from the fitted covariate design (e.g. no information difference or complete confounding)')
        if a.bias_term=='none':notes.append('first_label_bias not fitted (--bias-term none)')
        elif not fit['first_label_bias_identifiable']:notes.append('first_label_bias not identifiable from the fitted covariate design; reported as null')
        if fit.get('optimizer_success') is False:notes.append('optimizer failed; parameter values are not converged estimates')
        out.append({'group_key':dict(zip(group_cols,key)),'rows':len(rs),'fit':fit,'notes':notes})
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    bias_meaning={'first_label':'first_label_bias = bias toward arm A (first label named in the instructions); positive favours arm A',
                  'none':'no bias term fitted'}[a.bias_term]
    Path(a.output).write_text(json.dumps({'fits':out,'target':a.target,'group_by':group_cols,'bias_term':a.bias_term,
        'bias_term_meaning':bias_meaning,'label_order_validation':label_validation},indent=2)+'\n',encoding='utf-8')
    print(f'Wrote {len(out)} group fits to {a.output}')

if __name__=='__main__':main()
