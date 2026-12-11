#!/usr/bin/env python3
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.discovery import discover_feature_associations,OUTCOMES
from centaur_pipeline.provenance import make_run_manifest,file_sha256,fingerprint
p=argparse.ArgumentParser();p.add_argument('--activations',required=True);p.add_argument('--metadata',required=True);p.add_argument('--output',required=True)
p.add_argument('--frozen-output',required=True,help='D에게 넘길 validated feature 목록 (한 번만 쓰기)')
p.add_argument('--discovery-split',default='Feature Discovery');p.add_argument('--validation-split',default='Feature Validation');a=p.parse_args()
frozen_path=Path(a.frozen_output)
if frozen_path.exists():raise SystemExit(f'Frozen feature file already exists; refusing to overwrite: {frozen_path}')
act_path=Path(a.activations)
acts=torch.load(act_path,map_location='cpu',weights_only=True).numpy() if act_path.suffix=='.pt' else np.load(act_path,mmap_mode='r')
with open(a.metadata,encoding='utf-8',newline='') as f:meta=list(csv.DictReader(f))
import pandas as pd
for row in meta:
    for c in ('horizon','reward_mean_difference','prompt_token_length','more_informative_arm_choice_probability','lower_observed_mean_arm_choice_probability'):
        if row.get(c,'')!='':row[c]=float(row[c])
config={'discovery_split':a.discovery_split,'validation_split':a.validation_split,'outcomes':OUTCOMES,
        'nuisance':['experiment_id','prompt_token_length','participant_group_id'],'outcome_nuisance':'<outcome>_delta_r','horizons':[1,6],
        'n_boot':2000,'seed':42,'q':0.05,'alpha':0.05,
        'bh_family':'discovery H6 p, all features x outcomes','holm_family':'validation H6 p, all discovery candidates',
        'pass_rule':'Holm p < alpha and sign(delta_r) and sign(r_h6) match discovery'}
manifest=make_run_manifest(config,{'activations':file_sha256(act_path),'metadata':file_sha256(a.metadata)})
# manifest에 적은 값을 그대로 넘김 (함수 기본값이 바뀌어도 manifest와 실제 실행이 어긋나지 않도록)
res=discover_feature_associations(acts,pd.DataFrame(meta),discovery_split=config['discovery_split'],validation_split=config['validation_split'],
                                  outcomes=config['outcomes'],nuisance=tuple(config['nuisance']),horizons=tuple(config['horizons']),
                                  n_boot=config['n_boot'],seed=config['seed'],q=config['q'],alpha=config['alpha'])

# Overall
summary={o:{'tests':sum(r['outcome']==o for r in res),'bh_passed':sum(r['outcome']==o and r['discovery_bh_passed'] for r in res),
            'candidates':sum(r['outcome']==o and r['discovery_candidate'] for r in res),
            'validated':sum(r['outcome']==o and bool(r.get('validation_passed')) for r in res)} for o in OUTCOMES}
report={'manifest':manifest,'summary':summary,'results':res}
Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

# Passed validation(freeze; for D)
keep=('feature_id','outcome','discovery_r_h1','discovery_r_h6','discovery_delta_r','discovery_q_bh_h6','discovery_delta_ci_low','discovery_delta_ci_high',
      'validation_r_h1','validation_r_h6','validation_delta_r','validation_p_h6_holm','discovery_groups_h6','validation_groups_h6')
features=[{**{k:r[k] for k in keep},'expected_direction':int(np.sign(r['discovery_r_h6']))} for r in res if r.get('validation_passed')]
frozen={'schema_version':1,'manifest_fingerprint':manifest['manifest_fingerprint'],'git_commit':manifest['git_commit'],
        'discovery_report_sha256':file_sha256(a.output),'pass_rule':config['pass_rule'],
        'feature_ids_by_outcome':{o:','.join(str(f['feature_id']) for f in features if f['outcome']==o) for o in OUTCOMES},
        'bh_passed_feature_ids':{o:','.join(str(r['feature_id']) for r in res if r['outcome']==o and r['discovery_bh_passed']) for o in OUTCOMES},
        'features':features}
frozen['frozen_fingerprint']=fingerprint({k:v for k,v in frozen.items()})
frozen_path.parent.mkdir(parents=True,exist_ok=True)
with frozen_path.open('x',encoding='utf-8') as f:f.write(json.dumps(frozen,indent=2)+'\n')   # 'x': 이미 있으면 실패
print(json.dumps({'summary':summary,'frozen_feature_ids':frozen['feature_ids_by_outcome']},indent=2))
