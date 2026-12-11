"""CPU tests for exploration effects, descriptive control comparison and strength selection (C-02, C-03, C-06)."""
import importlib.util, json, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.behavior import (paired_outcome_deltas, horizon_contrast, bootstrap_horizon_contrast,
    signed_effect, describe_control_comparison, vocabulary_mass_ratio)
from centaur_pipeline.provenance import fingerprint

def load():
    spec=importlib.util.spec_from_file_location('select_strength',ROOT/'scripts/select_strength.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def base_rows(n_groups=6,per=4):
    rows=[]
    for g in range(n_groups):
        for h in (1,6):
            for cond in ('Unequal Information','Equal Information'):
                for i in range(per):
                    rows.append({'unique_prompt_id':f'g{g}h{h}{cond[0]}{i}','participant_group_id':f'g{g}','horizon':str(h),
                        'information_condition':cond,'split':'Feature Validation','more_informative_arm_branch_probability':'0.40',
                        'lower_observed_mean_arm_branch_probability':'0.20','choice_branch_vocabulary_mass':'0.98'})
    return rows

def steer(rows,d1,d6,mass=0.98,col='more_informative_arm_branch_probability'):
    out=[]
    for r in rows:
        s=dict(r);d=d6 if r['horizon']=='6' else d1
        s[col]=str(float(r[col])+d);s['choice_branch_vocabulary_mass']=str(mass);out.append(s)
    return out

class EffectTests(unittest.TestCase):
    def test_horizon_contrast_and_bootstrap(self):
        b=base_rows();s=steer(b,.01,.06)
        d=paired_outcome_deltas(b,s,'directed')
        self.assertEqual(len(d),6*2*4)                        # Unequal Information rows only
        c=horizon_contrast(d);self.assertAlmostEqual(c['effect'],.05);self.assertEqual(c['n_participant_groups'],6)
        bc=bootstrap_horizon_contrast(d,n_boot=200)
        self.assertAlmostEqual(bc['ci_low'],.05,places=6);self.assertAlmostEqual(bc['ci_high'],.05,places=6)
        self.assertEqual(len(paired_outcome_deltas(b,steer(b,0,0,col='lower_observed_mean_arm_branch_probability'),'random')),48)
        with self.assertRaisesRegex(ValueError,'no baseline'):paired_outcome_deltas(b[1:],s,'directed')
    def test_pairing_rejects_duplicates_missing_rows_and_metadata_mismatch(self):
        b=base_rows();s=steer(b,.01,.06)
        with self.assertRaisesRegex(ValueError,'Duplicate baseline'):
            paired_outcome_deltas(b+[dict(b[0])],s,'directed')
        with self.assertRaisesRegex(ValueError,'Duplicate steered'):
            paired_outcome_deltas(b,s+[dict(s[0])],'directed')
        with self.assertRaisesRegex(ValueError,'missing baseline-matched'):
            paired_outcome_deltas(b,s[1:],'directed')
        mismatch=[dict(r) for r in s];mismatch[0]['participant_group_id']='other'
        with self.assertRaisesRegex(ValueError,'participant-group mismatch'):
            paired_outcome_deltas(b,mismatch,'directed')
    def test_participant_cluster_bootstrap_reproducible_and_validates_clusters(self):
        rows=[('p1','1',.1),('p1','1',.2),('p1','6',.4),('p1','6',.5),
              ('p2','1',-.1),('p2','6',.2)]
        a=bootstrap_horizon_contrast(rows,n_boot=500,seed=42)
        b=bootstrap_horizon_contrast(rows,n_boot=500,seed=42)
        self.assertEqual((a['ci_low'],a['ci_high']),(b['ci_low'],b['ci_high']))
        self.assertEqual(a['resampling_unit'],'participant_group_id')
        self.assertTrue(a['participant_cluster_rows_resampled_together'])
        self.assertIn('context-weighted',a['estimand'])
        with self.assertRaisesRegex(ValueError,'both horizons'):
            bootstrap_horizon_contrast([('p1','1',.1),('p2','1',.2),('p2','6',.4)])
        with self.assertRaisesRegex(ValueError,'finite'):
            horizon_contrast([('p1','1',float('nan')),('p1','6',.1)])
    def test_signed_effect_and_descriptive_control_comparison(self):
        self.assertEqual(signed_effect(.05,1,'add'),.05);self.assertEqual(signed_effect(.05,-1,'add'),-.05)
        self.assertEqual(signed_effect(.05,1,'ablate'),-.05)
        with self.assertRaisesRegex(ValueError,'expected_direction'):signed_effect(.1,0,'add')
        r=describe_control_comparison(.5,[.1]*19)
        self.assertEqual((r['n_controls_outperformed'],r['n_controls_tied_or_above']),(19,0))
        self.assertEqual(r['descriptive_control_outperformance_fraction'],1.0)
        self.assertEqual((r['target_rank_descending'],r['target_rank_percentile']),(1.0,1.0))
        self.assertEqual(r['control_effect_distribution']['n'],19)
        r=describe_control_comparison(.5,[.1]*18+[.5])
        self.assertEqual((r['n_controls_outperformed'],r['n_controls_tied_or_above']),(18,1))
        self.assertEqual(r['target_rank_descending'],1.5)  # average rank for a tie at the top
        with self.assertRaisesRegex(ValueError,'finite'):describe_control_comparison(float('nan'),[0.0])
    def test_vocabulary_mass_ratio(self):
        b=base_rows();self.assertAlmostEqual(vocabulary_mass_ratio(b,steer(b,0,0,mass=.49))['ratio'],.5)

class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.mod=load()
    def run_(self,rows,k,role='target',idx=None,mode='add',split='Feature Validation'):
        m={'split':split,'mode':mode,'strength':k,'run_role':role,'features':[7] if role=='target' else [100+(idx or 0)]}
        if role!='target':m.update(control_index=idx,control_targets=[7])
        return {'path':f'{role}{idx}k{k}','manifest':m,'rows':rows}
    def runs(self,b,k,target_d6,mass=.98,ctrl_best=.02,best={}):
        out=[self.run_(steer(b,0,target_d6,mass),k)]
        rng=np.random.default_rng(int(k*10))
        for role in ('feature_control','direction_control'):
            for j in range(19):
                out.append(self.run_(steer(b,0,best.get(role,ctrl_best) if j==0 else float(rng.uniform(-.01,.01))),k,role,j))
        return out
    def test_each_control_set_can_veto(self):
        b=base_rows()
        for role in ('feature_control','direction_control'):
            rep=self.mod.select_strength(b,self.runs(b,5,.08,best={role:.09}),'directed',1)
            self.assertIsNone(rep['selected_strength'],role);self.assertLess(rep['levels'][0][role]['n_controls_outperformed'],19)
    def test_selects_smallest_k_that_keeps_output_and_beats_both_control_sets(self):
        b=base_rows()
        runs=(self.runs(b,1,.01)                       # beaten by a control (.02)
              +self.runs(b,2,.05,mass=.85)              # beats controls but output collapses (0.85/0.98 < 0.9)
              +self.runs(b,5,.08)+self.runs(b,10,.12)
              +[self.run_(b,0)])                        # k = 0 is ignored
        rep=self.mod.select_strength(b,runs,'directed',1)
        got={lv['strength']:lv['passed'] for lv in rep['levels']}
        self.assertEqual(got,{1:False,2:False,5:True,10:True});self.assertEqual(rep['selected_strength'],5)
        lv1=rep['levels'][0];self.assertLess(lv1['feature_control']['n_controls_outperformed'],19)
        self.assertFalse(rep['levels'][1]['output_kept'])
        self.assertEqual(rep['levels'][2]['feature_control']['n_controls_outperformed'],19)
    def test_wrong_direction_selects_nothing_and_incomplete_controls_never_pass(self):
        b=base_rows();runs=self.runs(b,5,.08)
        self.assertIsNone(self.mod.select_strength(b,runs,'directed',-1)['selected_strength'])
        rep=self.mod.select_strength(b,runs[:-1],'directed',1)
        self.assertEqual(rep['levels'][0]['status'],'incomplete controls');self.assertIsNone(rep['selected_strength'])
    def test_rejects_final_split_and_mixed_runs(self):
        b=base_rows()
        with self.assertRaisesRegex(ValueError,'never chosen on Final'):self.mod.select_strength(b,[self.run_(b,1,split='Final Steering Evaluation')],'directed',1)
        with self.assertRaisesRegex(ValueError,'one mode'):self.mod.select_strength(b,[self.run_(b,1),self.run_(b,2,mode='clamp_floor')],'directed',1)
        with self.assertRaisesRegex(ValueError,'Two target'):self.mod.select_strength(b,[self.run_(b,1),self.run_(b,1)],'directed',1)
    def test_expected_direction_from_frozen(self):
        fz={'features':[{'feature_id':7,'outcome':'directed','expected_direction':-1},{'feature_id':8,'outcome':'directed','expected_direction':1}]}
        self.assertEqual(self.mod.expected_direction_from_frozen(fz,'directed',[7]),-1)
        with self.assertRaisesRegex(ValueError,'share one'):self.mod.expected_direction_from_frozen(fz,'directed',[7,8])
        with self.assertRaisesRegex(ValueError,'not validated'):self.mod.expected_direction_from_frozen(fz,'random',[7])
    def test_frozen_configuration_requires_complete_identical_validation_run_set(self):
        common={'mode':'add','strength_reference':'max','clamp_value':None,'layer':12,
            'token_position':'opening_delimiter','prompt_variant':'full_prefix','model_id':'model',
            'model_revision':'rev','dtype':'bfloat16','device':'cuda','model_sharding':'two-gpu',
            'prefill_mode':'chunked','prefill_chunk_size':512,'split':'Feature Validation',
            'input_fingerprints':{'contexts_csv_sha256':'ctx','baseline_csv_sha256':'base','sae_checkpoint_sha256':'ckpt'},
            'frozen_sha256':'frozen-sha','frozen_fingerprint':'frozen-fp'}
        runs=[]
        target={**common,'run_role':'target','strength':5.0,'features':[7],
                'expected_direction':{'7':1},'fingerprint':'target-manifest'}
        runs.append({'path':'target','manifest':target,'rows':[]})
        for role in ('feature_control','direction_control'):
            for j in range(19):
                manifest={**common,'run_role':role,'strength':5.0,'features':[100+j],
                    'control_targets':[7],'control_index':j,'fingerprint':f'{role}-{j}'}
                if role=='feature_control':manifest['controls_fingerprint']='controls-fp'
                else:manifest['direction_seed']=10000+j
                runs.append({'path':f'{role}-{j}','manifest':manifest,'rows':[]})
        report={'selected_strength':5.0,'target_feature_ids':[7],'outcome':'directed',
                'levels':[{'strength':5.0,'passed':True}]}
        frozen={'frozen_fingerprint':'frozen-fp'}
        baseline_manifest={'manifest_fingerprint':'baseline-manifest',
            'input_fingerprints':{'filtered_ids_and_split_sha256':'split-ids'}}
        cfg=self.mod.build_frozen_configuration(report,runs,frozen,'frozen-sha','ctx','base',baseline_manifest)
        self.assertEqual(len(cfg['validation_run_manifest_fingerprints']),39)
        self.assertEqual(cfg['control_fingerprints'],['controls-fp'])
        self.assertEqual(cfg['direction_control_seeds'],[10000+i for i in range(19)])
        with self.assertRaisesRegex(ValueError,'incomplete direction_control'):
            self.mod.build_frozen_configuration(report,runs[:-1],frozen,'frozen-sha','ctx','base',baseline_manifest)
    def test_validation_baseline_manifest_binds_dataset_split_and_filtered_ids(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path=Path(td)/'baseline.csv';csv_path.write_text('fixture')
            config={'split_filter':'Feature Validation'}
            inputs={'contexts_csv_sha256':'ctx-sha','filtered_ids_and_split_sha256':'split-ids-sha'}
            def write_manifest(cfg,ins):
                signed={'schema_version':1,'config':cfg,'config_fingerprint':fingerprint(cfg),
                    'input_fingerprints':ins,'git_commit':'abc','synthetic_mode':False}
                manifest={**signed,'manifest_fingerprint':fingerprint(signed)}
                csv_path.with_suffix('.csv.manifest.json').write_text(json.dumps(manifest))
            write_manifest(config,inputs)
            self.assertEqual(self.mod.validate_validation_baseline_manifest(csv_path,'ctx-sha')['config'],config)
            write_manifest(config,{**inputs,'contexts_csv_sha256':'wrong'})
            with self.assertRaisesRegex(ValueError,'dataset fingerprint'):
                self.mod.validate_validation_baseline_manifest(csv_path,'ctx-sha')
            write_manifest({'split_filter':'Final Steering Evaluation'},inputs)
            with self.assertRaisesRegex(ValueError,'must be filtered to Feature Validation'):
                self.mod.validate_validation_baseline_manifest(csv_path,'ctx-sha')
            write_manifest(config,{'contexts_csv_sha256':'ctx-sha'})
            with self.assertRaisesRegex(ValueError,'filtered-ID/split provenance'):
                self.mod.validate_validation_baseline_manifest(csv_path,'ctx-sha')
    def test_cli_writes_once(self):
        b=base_rows()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);fields=list(b[0])
            def write(name,rows,manifest):
                p=d/name
                with p.open('w',newline='') as f:w=__import__('csv').DictWriter(f,fields);w.writeheader();w.writerows(rows)
                manifest=dict(manifest);manifest['fingerprint']=fingerprint(manifest)
                (d/(name+'.run.json')).write_text(json.dumps(manifest));return str(p)
            base=write('base.csv',b,{})
            paths=[write(f"r{i}.csv",r['rows'],r['manifest']) for i,r in enumerate(self.runs(b,5,.08))]
            sys.argv=['x','--baseline',base,'--runs',*paths,'--outcome','directed','--expected-direction','1','--output',str(d/'out.json')]
            self.mod.main();rep=json.loads((d/'out.json').read_text())
            self.assertEqual(rep['selected_strength'],5);self.assertIn('decision_fingerprint',rep)
            with self.assertRaises(SystemExit):self.mod.main()

if __name__=='__main__':unittest.main()
