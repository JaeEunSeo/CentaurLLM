"""CPU tests for exploration effects, the control rank test and strength selection (C-02, C-03, C-06)."""
import importlib.util, json, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.behavior import (paired_outcome_deltas, horizon_contrast, bootstrap_horizon_contrast,
    signed_effect, control_rank_test, vocabulary_mass_ratio)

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
    def test_signed_effect_and_rank_test(self):
        self.assertEqual(signed_effect(.05,1,'add'),.05);self.assertEqual(signed_effect(.05,-1,'add'),-.05)
        self.assertEqual(signed_effect(.05,1,'ablate'),-.05)
        with self.assertRaisesRegex(ValueError,'expected_direction'):signed_effect(.1,0,'add')
        r=control_rank_test(.5,[.1]*19);self.assertEqual((r['p_value'],r['beats_all']),(.05,True))
        r=control_rank_test(.5,[.1]*18+[.5]);self.assertEqual((r['p_value'],r['beats_all']),(.1,False))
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
            self.assertIsNone(rep['selected_strength'],role);self.assertFalse(rep['levels'][0][role]['beats_all'])
    def test_selects_smallest_k_that_keeps_output_and_beats_both_control_sets(self):
        b=base_rows()
        runs=(self.runs(b,1,.01)                       # beaten by a control (.02)
              +self.runs(b,2,.05,mass=.85)              # beats controls but output collapses (0.85/0.98 < 0.9)
              +self.runs(b,5,.08)+self.runs(b,10,.12)
              +[self.run_(b,0)])                        # k = 0 is ignored
        rep=self.mod.select_strength(b,runs,'directed',1)
        got={lv['strength']:lv['passed'] for lv in rep['levels']}
        self.assertEqual(got,{1:False,2:False,5:True,10:True});self.assertEqual(rep['selected_strength'],5)
        lv1=rep['levels'][0];self.assertFalse(lv1['feature_control']['beats_all'])
        self.assertFalse(rep['levels'][1]['output_kept'])
        self.assertEqual(rep['levels'][2]['feature_control']['p_value'],.05)
    def test_wrong_direction_selects_nothing_and_incomplete_controls_never_pass(self):
        b=base_rows();runs=self.runs(b,5,.08)
        self.assertIsNone(self.mod.select_strength(b,runs,'directed',-1)['selected_strength'])
        rep=self.mod.select_strength(b,runs[:-1],'directed',1)
        self.assertEqual(rep['levels'][0]['status'],'incomplete controls');self.assertIsNone(rep['selected_strength'])
    def test_rejects_final_split_and_mixed_runs(self):
        b=base_rows()
        with self.assertRaisesRegex(ValueError,'never chosen on Final'):self.mod.select_strength(b,[self.run_(b,1,split='Final Steering Evaluation')],'directed',1)
        with self.assertRaisesRegex(ValueError,'one mode'):self.mod.select_strength(b,[self.run_(b,1),self.run_(b,2,mode='clamp_positive')],'directed',1)
        with self.assertRaisesRegex(ValueError,'Two target'):self.mod.select_strength(b,[self.run_(b,1),self.run_(b,1)],'directed',1)
    def test_expected_direction_from_frozen(self):
        fz={'features':[{'feature_id':7,'outcome':'directed','expected_direction':-1},{'feature_id':8,'outcome':'directed','expected_direction':1}]}
        self.assertEqual(self.mod.expected_direction_from_frozen(fz,'directed',[7]),-1)
        with self.assertRaisesRegex(ValueError,'share one'):self.mod.expected_direction_from_frozen(fz,'directed',[7,8])
        with self.assertRaisesRegex(ValueError,'not validated'):self.mod.expected_direction_from_frozen(fz,'random',[7])
    def test_cli_writes_once(self):
        b=base_rows()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);fields=list(b[0])
            def write(name,rows,manifest):
                p=d/name
                with p.open('w',newline='') as f:w=__import__('csv').DictWriter(f,fields);w.writeheader();w.writerows(rows)
                (d/(name+'.run.json')).write_text(json.dumps(manifest));return str(p)
            base=write('base.csv',b,{})
            paths=[write(f"r{i}.csv",r['rows'],r['manifest']) for i,r in enumerate(self.runs(b,5,.08))]
            sys.argv=['x','--baseline',base,'--runs',*paths,'--outcome','directed','--expected-direction','1','--output',str(d/'out.json')]
            self.mod.main();rep=json.loads((d/'out.json').read_text())
            self.assertEqual(rep['selected_strength'],5);self.assertIn('decision_fingerprint',rep)
            with self.assertRaises(SystemExit):self.mod.main()

if __name__=='__main__':unittest.main()
