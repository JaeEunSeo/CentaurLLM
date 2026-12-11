"""CPU tests for the Final-split exploration analysis (C-03, C-05, C-06)."""
import importlib.util, sys, unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'tests'))
from test_strength_selection import base_rows, steer

def load():
    spec=importlib.util.spec_from_file_location('analyze_exploration_effect',ROOT/'scripts/analyze_exploration_effect.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def final(rows):return [{**r,'split':'Final Steering Evaluation'} for r in rows]

class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.mod=load()
    def run_(self,rows,role='target',idx=None,k=5,mode='add'):
        m={'split':'Final Steering Evaluation','mode':mode,'strength':k,'run_role':role,'features':[7] if role=='target' else [1]}
        if role!='target':m.update(control_index=idx,control_targets=[7])
        return {'path':f'{role}{idx}','manifest':m,'rows':rows}
    def runs(self,b,d6,ctrl=0.0,mode='add',noise=True):
        rng=np.random.default_rng(1)
        out=[self.run_(steer(b,0,d6),mode=mode)]
        for role in ('feature_control','direction_control'):
            out+=[self.run_(steer(b,0,ctrl+(float(rng.uniform(-.005,.005)) if noise else 0)),role,j,mode=mode) for j in range(19)]
        return out
    def test_reports_effect_ci_controls_groups_and_baseline_signal(self):
        b=final(base_rows())
        for r in b:                                            # baseline: more exploration at horizon 6
            if r['horizon']=='6':r['more_informative_arm_branch_probability']='0.50'
        rep=self.mod.analyze(b,self.runs(b,.06),'directed',1,n_boot=200)
        self.assertAlmostEqual(rep['baseline_exploration']['effect'],.10)
        e=rep['steering_effect'];self.assertAlmostEqual(e['effect'],.06);self.assertGreater(e['signed_ci'][0],0)
        self.assertEqual(rep['feature_control']['n_controls_outperformed'],19)
        self.assertEqual(rep['direction_control']['target_rank_descending'],1.0)
        self.assertEqual(rep['direction_control']['control_effect_distribution']['n'],19)
        self.assertEqual((rep['n_participant_groups'],rep['n_rows_analysed']),(6,48))
        self.assertTrue(rep['descriptive_criteria_met']);self.assertIn('participant groups',rep['limitations'][0])
    def test_not_supported_when_wrong_direction_or_control_ties(self):
        b=final(base_rows())
        self.assertFalse(self.mod.analyze(b,self.runs(b,.06),'directed',-1,n_boot=100)['descriptive_criteria_met'])
        rep=self.mod.analyze(b,self.runs(b,.06,ctrl=.06,noise=False),'directed',1,n_boot=100)
        self.assertLess(rep['feature_control']['n_controls_outperformed'],19);self.assertFalse(rep['descriptive_criteria_met'])
        rep=self.mod.analyze(b,self.runs(b,-.06,mode='ablate'),'directed',1,n_boot=100)   # ablating a + feature lowers it: supported
        self.assertTrue(rep['descriptive_criteria_met'])
    def test_not_supported_when_ci_includes_zero(self):
        b=final(base_rows());runs=self.runs(b,0.0)
        rows=[]
        for r in steer(b,0,0):
            if r['horizon']=='6':
                g=int(r['participant_group_id'][1:]);r['more_informative_arm_branch_probability']=str(.4+(.2 if g%2==0 else -.15))
            rows.append(r)
        runs[0]=self.run_(rows)
        rep=self.mod.analyze(b,runs,'directed',1,n_boot=500)
        self.assertGreater(rep['steering_effect']['signed_effect'],0);self.assertLess(rep['steering_effect']['signed_ci'][0],0)
        self.assertEqual(rep['feature_control']['n_controls_outperformed'],19);self.assertFalse(rep['descriptive_criteria_met'])
    def test_guards(self):
        b=final(base_rows())
        with self.assertRaisesRegex(ValueError,'only Final'):self.mod.analyze(base_rows(),self.runs(b,.06),'directed',1)
        runs=self.runs(b,.06)+[self.run_(b,k=10)]
        with self.assertRaisesRegex(ValueError,'one frozen strength'):self.mod.analyze(b,runs,'directed',1)
        rep=self.mod.analyze(b,self.runs(b,.06)[:-1],'directed',1,n_boot=50)
        self.assertTrue(rep['direction_control']['status'].startswith('incomplete'));self.assertFalse(rep['descriptive_criteria_met'])

if __name__=='__main__':unittest.main()
