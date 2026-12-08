"""CPU-only tests for the steering runner's split guard and splice-in mode. Never load Minitaur."""
import importlib.util, math, sys, unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'artifacts/minitaur_baseline'))
try: import torch
except ImportError: torch=None

def load_runner():
    spec=importlib.util.spec_from_file_location('evaluate_steering',ROOT/'scripts/evaluate_steering.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def ctx(i,split,**kw):
    return {'unique_prompt_id':f'p{i}','split':split,'is_psych101_test':'False','is_exact_test_provenance_transcript':'False',**kw}

@unittest.skipIf(torch is None,"PyTorch is not installed")
class SteeringSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.runner=load_runner()

    def setUp(self):
        rows=[ctx(1,'Final Steering Evaluation'),ctx(2,'Feature Validation'),ctx(3,'Feature Validation',is_psych101_test='True'),
              ctx(4,'Feature Discovery'),ctx(5,'SAE Training'),ctx(6,'Feature Validation')]
        self.contexts={r['unique_prompt_id']:r for r in rows}
        self.baselines={(f'p{i}','full_prefix'):{} for i in range(1,6)}   # p6 has no baseline row

    def ids(self,**kw):
        return [r['unique_prompt_id'] for r in self.runner.select_eligible_steering_contexts(self.contexts,self.baselines,'full_prefix',**kw)]

    def test_default_split_is_final_only(self):
        self.assertEqual(self.ids(),['p1'])

    def test_feature_validation_split_excludes_final_holdout_and_unpaired_rows(self):
        self.assertEqual(self.ids(split='Feature Validation'),['p2'])

    def test_discovery_and_sae_training_splits_are_refused(self):
        for split in ('Feature Discovery','SAE Training','final_steering_evaluation'):
            with self.assertRaisesRegex(ValueError,'Steering split must be one of'):self.ids(split=split)

    def test_paired_branch_kl(self):
        self.assertEqual(self.runner.paired_branch_kl(.3,.3),0.0)
        self.assertAlmostEqual(self.runner.paired_branch_kl(.5,.9),.5*math.log(.5/.9)+.5*math.log(.5/.1),places=12)
        self.assertGreater(self.runner.paired_branch_kl(.5,.9),0)
        self.assertTrue(math.isfinite(self.runner.paired_branch_kl(1.0,0.0)))

@unittest.skipIf(torch is None,"PyTorch is not installed")
class ReconstructionOnlyTests(unittest.TestCase):
    def test_reconstruction_only_needs_no_feature_ids_and_keeps_dtype(self):
        from centaur_pipeline.sae import SparseAutoencoder,normalize_fit
        from centaur_pipeline.steering import intervene_latent
        torch.manual_seed(3);x=torch.randn(5,12);_,center,scale=normalize_fit(x);sae=SparseAutoencoder(12,24,top_k=4)
        with torch.no_grad():expect=center+scale*sae.decode(sae.encode((x-center)/scale))
        out=intervene_latent(sae,x,[],'reconstruction_only',normalization_center=center,normalization_scale=scale)
        self.assertTrue(torch.allclose(out,expect,atol=1e-6))
        xb=x.to(torch.bfloat16)
        self.assertEqual(intervene_latent(sae,xb,[],'reconstruction_only',normalization_center=center,normalization_scale=scale).dtype,torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'At least one target feature'):intervene_latent(sae,x,[],'ablate',1.0)

if __name__=='__main__':unittest.main()
