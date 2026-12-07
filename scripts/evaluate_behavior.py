#!/usr/bin/env python3
"""Paired behavioral analysis of baseline vs SAE-steered held-out choices."""
import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.behavior import summarize_paired_rows,bootstrap_mean_ci

def load_unique(path, variant):
    with Path(path).open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    selected=[r for r in rows if r.get('prompt_variant')==variant and r.get('inference_status','ok')=='ok']
    index={}
    for r in selected:
        key=r['unique_prompt_id']
        if key in index:raise ValueError(f'Duplicate completed result for {key}/{variant}')
        index[key]=r
    return index

def probability(row, col):
    value=row.get(col,'')
    if value in ('',None):return None
    value=float(value)
    if not 0<=value<=1:raise ValueError(f'Probability outside [0,1] in {col}: {value}')
    return value

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,type=Path);p.add_argument('--steering',required=True,type=Path)
    p.add_argument('--variant',default='full_prefix');p.add_argument('--output',required=True,type=Path)
    p.add_argument('--n-bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    base=load_unique(a.baseline,a.variant);inter=load_unique(a.steering,a.variant)
    if not inter:raise ValueError('No completed intervention rows for requested variant')
    rows=[]
    for uid,s in inter.items():
        if uid not in base:raise ValueError(f'Intervention lacks matched baseline row: {uid}')
        b=base[uid]
        if s.get('split')!='Final Steering Evaluation':continue
        for key in ('is_psych101_test','is_exact_test_provenance_transcript'):
            if str(s.get(key,'')).lower() in {'true','1','yes'}:
                raise ValueError(f'Protected Psych-101 test provenance row in steering output: {uid}')
        if b.get('split')!=s.get('split'):raise ValueError(f'Split mismatch for {uid}')
        for k in ('participant_group_id','experiment_id','horizon','information_condition','human_choice','arm_a_original_label','arm_b_original_label'):
            if b.get(k)!=s.get(k):raise ValueError(f'Metadata mismatch for {uid}: {k}')
        bp=probability(b,'arm_a_branch_probability_restricted');ip=probability(s,'arm_a_branch_probability_restricted')
        if bp is None or ip is None:raise ValueError(f'Missing arm-A probability for {uid}')
        more=s.get('more_informative_arm','');lower=s.get('lower_observed_mean_arm','')
        a_label=s['arm_a_original_label'];b_label=s['arm_b_original_label']
        rows.append({'unique_prompt_id':uid,'participant_group_id':s['participant_group_id'],'split':s['split'],
          'experiment_id':s['experiment_id'],'horizon':s['horizon'],'information_condition':s['information_condition'],
          'human_choice':s['human_choice'],'arm_a_original_label':a_label,'arm_b_original_label':b_label,
          'baseline_probability':bp,'intervention_probability':ip,
          'baseline_human_choice_probability':(bp if s['human_choice']==a_label else 1-bp),
          'intervention_human_choice_probability':(ip if s['human_choice']==a_label else 1-ip),
          'baseline_more_informative_probability':(probability(b,'more_informative_arm_branch_probability') if b.get('more_informative_arm') else None),
          'more_informative_probability':(probability(s,'more_informative_arm_branch_probability') if more else None),
          'baseline_lower_mean_probability':(probability(b,'lower_observed_mean_arm_branch_probability') if b.get('lower_observed_mean_arm') else None),
          'lower_mean_probability':(probability(s,'lower_observed_mean_arm_branch_probability') if lower else None),
          'baseline_correct':float((a_label if bp>=.5 else b_label)==s['human_choice']),
          'intervention_correct':float((a_label if ip>=.5 else b_label)==s['human_choice']),
          'baseline_human_nll':-math.log(max(bp if s['human_choice']==a_label else 1-bp,1e-300)),
          'intervention_human_nll':-math.log(max(ip if s['human_choice']==a_label else 1-ip,1e-300))})
    if not rows:raise ValueError('No matched Final Steering Evaluation rows; no report written')
    result=summarize_paired_rows(rows,n_boot=a.n_bootstrap,seed=a.seed)
    groups=[r['participant_group_id'] for r in rows]
    for measure in ('correct','human_nll'):
        x=[r[f'baseline_{measure}'] for r in rows];y=[r[f'intervention_{measure}'] for r in rows]
        result.setdefault('prediction_metrics',{})[measure]={
          'baseline':bootstrap_mean_ci(x,groups,a.n_bootstrap,a.seed),
          'intervention':bootstrap_mean_ci(y,groups,a.n_bootstrap,a.seed),
          'paired_delta':bootstrap_mean_ci([j-i for i,j in zip(x,y)],groups,a.n_bootstrap,a.seed)}
    cells=defaultdict(list)
    for r in rows:
        cells[(r['experiment_id'],r['horizon'],r['information_condition'])].append(r)
    result['by_experiment_horizon_information']={}
    for key,cell in sorted(cells.items()):
        summary={'n_contexts':len(cell),'n_participant_groups':len({r['participant_group_id'] for r in cell})}
        for name,bcol,icol in (
          ('arm_a_probability','baseline_probability','intervention_probability'),
          ('human_choice_probability','baseline_human_choice_probability','intervention_human_choice_probability'),
          ('prediction_accuracy','baseline_correct','intervention_correct'),
          ('more_informative_probability','baseline_more_informative_probability','more_informative_probability'),
          ('lower_observed_mean_probability_proxy','baseline_lower_mean_probability','lower_mean_probability')):
            pairs=[(r.get(bcol),r.get(icol)) for r in cell if r.get(bcol) is not None and r.get(icol) is not None]
            summary[name]={'n':len(pairs),'baseline_mean':sum(float(x) for x,_ in pairs)/len(pairs) if pairs else None,
              'intervention_mean':sum(float(y) for _,y in pairs)/len(pairs) if pairs else None,
              'mean_delta':sum(float(y)-float(x) for x,y in pairs)/len(pairs) if pairs else None}
        result['by_experiment_horizon_information']['|'.join(key)]=summary
    result['matched_baseline_rows_available']=len(base);result['matched_intervention_rows_available']=len(inter)
    result['analysis_seed']=a.seed;result['bootstrap_replicates']=a.n_bootstrap
    result['prompt_variant']=a.variant
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(a.output),'n_contexts':len(rows),'n_groups':len(set(groups))},indent=2))

if __name__=='__main__':main()
