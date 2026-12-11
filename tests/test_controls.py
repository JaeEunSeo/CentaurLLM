"""CPU tests for matched feature controls (C-03)."""
import importlib.util, json, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.controls import percentile_rank, parse_id_list, bh_passed_union, select_matched_feature_controls
from centaur_pipeline.provenance import fingerprint
try: import torch
except ImportError: torch=None

def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/f'scripts/{name}.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

class RankTests(unittest.TestCase):
    def test_percentile_rank_is_0_to_1_with_tied_mean(self):
        self.assertTrue(np.allclose(percentile_rank([10,1,100]),[.5,0,1]))
        self.assertTrue(np.allclose(percentile_rank([1,2,2,3]),[0,.5,.5,1]))
    def test_parse_and_union(self):
        self.assertEqual(parse_id_list('3, 1,,2'),[3,1,2]);self.assertEqual(parse_id_list(None),[])
        self.assertEqual(bh_passed_union({'bh_passed_feature_ids':{'directed':'5,2','random':'2,9'}}),[2,5,9])
        with self.assertRaisesRegex(ValueError,'bh_passed'):bh_passed_union({})

class MatchTests(unittest.TestCase):
    def setUp(self):
        # 40 features: frequency and max both increase with ID; 0 and 1 never fired
        self.freq=np.linspace(0,.5,40);self.mx=np.linspace(0,8,40);self.freq[1]=0;self.mx[1]=0
        self.stats={'frequency':self.freq,'max':self.mx}
    def test_nearest_by_rank_mse_excluding_targets_dead_and_bh(self):
        out=select_matched_feature_controls(self.stats,[20],exclude_ids=[19,21],n=4)
        self.assertEqual([c['feature_id'] for c in out['targets']['20']['controls']],[18,22,17,23])  # tie 18/22 by ID
        self.assertEqual(out['control_sets'],[[18],[22],[17],[23]])
        self.assertEqual(out['n_live_features'],38);self.assertEqual(out['n_candidates'],35)
        self.assertEqual(out['excluded_feature_ids'],[19,21])
        c=out['targets']['20']['controls'][0]
        self.assertAlmostEqual(c['max_diff'],self.mx[18]-self.mx[20]);self.assertAlmostEqual(c['mse'],(2/37)**2)
    def test_default_is_19_and_sets_never_reuse_a_feature(self):
        f=np.linspace(.01,.5,60);m=np.linspace(.1,8,60)
        out=select_matched_feature_controls({'frequency':f,'max':m},[10,11])
        self.assertEqual(len(out['control_sets']),19)
        flat=[f for s in out['control_sets'] for f in s]
        self.assertEqual(len(flat),len(set(flat)));self.assertFalse({10,11}&set(flat))
        self.assertTrue(all(len(s)==2 for s in out['control_sets']))
    def test_rejects_dead_target_bad_ids_and_too_few_candidates(self):
        with self.assertRaisesRegex(ValueError,'never fired'):select_matched_feature_controls(self.stats,[1])
        with self.assertRaises(IndexError):select_matched_feature_controls(self.stats,[40])
        with self.assertRaisesRegex(ValueError,'unique'):select_matched_feature_controls(self.stats,[5,5])
        with self.assertRaisesRegex(ValueError,'Not enough'):select_matched_feature_controls(self.stats,[5],n=38)

@unittest.skipIf(torch is None,"PyTorch is not installed")
class ScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.sel=load('select_matched_controls');cls.runner=load('evaluate_steering')
    def setUp(self):
        f=torch.linspace(0,.5,40);m=torch.linspace(0,8,40)
        self.ckpt={'feature_stats':{'frequency':f,'max':m,'split':'SAE Training (train + internal validation)','rows':torch.tensor(300)}}
        self.frozen={'feature_ids_by_outcome':{'directed':'20','random':''},'bh_passed_feature_ids':{'directed':'20,21','random':'19'}}
        self.frozen['frozen_fingerprint']=fingerprint(self.frozen)
    def test_build_excludes_frozen_bh_union_and_records_provenance(self):
        rec=self.sel.build_controls(self.ckpt,'abc',[20],self.frozen,'fz',n=3)
        self.assertEqual(rec['control_sets'],[[18],[22],[17]])
        self.assertEqual((rec['sae_checkpoint_sha256'],rec['frozen_file_sha256'],rec['feature_stats_rows']),('abc','fz',300))
        self.assertIn('controls_fingerprint',rec)
        with self.assertRaisesRegex(ValueError,'not validated'):self.sel.build_controls(self.ckpt,'abc',[5],self.frozen,'fz')
        tampered={**self.frozen,'feature_ids_by_outcome':{'directed':'20,22','random':''}}
        with self.assertRaisesRegex(ValueError,'fingerprint'):self.sel.build_controls(self.ckpt,'abc',[20],tampered,'fz',n=3)
    def test_runner_resolves_only_matching_controls_file(self):
        rec=self.sel.build_controls(self.ckpt,'abc',[20],self.frozen,'fz',n=3)
        feats,info=self.runner.resolve_control_run(rec,[20],1,'abc')
        self.assertEqual(feats,[22]);self.assertEqual((info['run_role'],info['control_index'],info['control_targets']),('feature_control',1,[20]))
        with self.assertRaisesRegex(ValueError,'differ from --features'):self.runner.resolve_control_run(rec,[21],0,'abc')
        with self.assertRaisesRegex(ValueError,'different SAE checkpoint'):self.runner.resolve_control_run(rec,[20],0,'zzz')
        with self.assertRaisesRegex(ValueError,'different frozen discovery'):
            self.runner.resolve_control_run(rec,[20],0,'abc','other-frozen')
        with self.assertRaisesRegex(ValueError,'control-index'):self.runner.resolve_control_run(rec,[20],3,'abc')
        tampered={**rec,'control_sets':[[17],[22],[18]]}
        with self.assertRaisesRegex(ValueError,'fingerprint'):self.runner.resolve_control_run(tampered,[20],0,'abc')
    def test_targets_from_frozen(self):
        fz={'feature_ids_by_outcome':{'directed':'20,22','random':''},
            'features':[{'feature_id':20,'outcome':'directed','expected_direction':1},{'feature_id':22,'outcome':'directed','expected_direction':-1}]}
        fz['frozen_fingerprint']=fingerprint(fz)
        feats,info=self.runner.targets_from_frozen(fz,'directed')
        self.assertEqual(feats,[20,22]);self.assertEqual(info,{'frozen_outcome':'directed','expected_direction':{'20':1,'22':-1},'frozen_fingerprint':fz['frozen_fingerprint']})
        self.assertEqual(self.runner.targets_from_frozen(fz,'directed',[22])[0],[22])
        with self.assertRaisesRegex(ValueError,'not validated'):self.runner.targets_from_frozen(fz,'directed',[21])
        with self.assertRaisesRegex(ValueError,'fingerprint'):self.runner.targets_from_frozen({**fz,'frozen_fingerprint':'stale'},'directed')
        with self.assertRaisesRegex(ValueError,'nothing to steer'):self.runner.targets_from_frozen(fz,'random')
        empty={'feature_ids_by_outcome':{}};empty['frozen_fingerprint']=fingerprint({'feature_ids_by_outcome':{}})
        with self.assertRaisesRegex(ValueError,'no outcome'):self.runner.targets_from_frozen(empty,'random')
        corrupt={**fz,'features':[{'feature_id':20,'outcome':'directed','expected_direction':0}]}
        corrupt['frozen_fingerprint']=fingerprint({k:v for k,v in corrupt.items() if k!='frozen_fingerprint'})
        with self.assertRaisesRegex(ValueError,r'must be -1 or \+1'):self.runner.targets_from_frozen(corrupt,'directed',[20])
    def test_cli_writes_once(self):
        with tempfile.TemporaryDirectory() as d:
            ck=Path(d)/'sae.pt';torch.save(self.ckpt,ck);out=Path(d)/'controls.json'
            sys.argv=['x','--checkpoint',str(ck),'--features','20','--n','2','--output',str(out)];self.sel.main()
            self.assertEqual(json.loads(out.read_text())['control_sets'],[[19],[21]])
            with self.assertRaises(SystemExit):self.sel.main()

if __name__=='__main__':unittest.main()
