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

@unittest.skipIf(torch is None,"PyTorch is not installed")
class AdditiveSteeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.runner=load_runner()

    def setUp(self):
        from centaur_pipeline.sae import SparseAutoencoder,normalize_fit
        from centaur_pipeline.steering import intervene_latent
        self.intervene=intervene_latent
        torch.manual_seed(11);self.x=torch.randn(6,12)*3+1;_,self.center,self.scale=normalize_fit(self.x)
        self.sae=SparseAutoencoder(12,24,top_k=2)
        with torch.no_grad():z=self.sae.encode((self.x-self.center)/self.scale)
        self.off=[i for i in range(24) if not bool((z[:,i]>0).any())][0]   # inactive in every row

    def test_add_moves_inactive_feature_by_reference_times_decoder_column(self):
        ref=torch.tensor([2.5]);out=self.intervene(self.sae,self.x,[self.off],'add',.8,add_reference=ref,
            normalization_center=self.center,normalization_scale=self.scale)
        expect=self.scale*(.8*2.5)*self.sae.decoder.weight[:,self.off].detach()
        self.assertTrue(torch.allclose(out-self.x,expect.expand_as(self.x),atol=1e-5))
        amp=self.intervene(self.sae,self.x,[self.off],'amplify',.8,normalization_center=self.center,normalization_scale=self.scale)
        self.assertTrue(torch.allclose(amp,self.x,atol=1e-6))       # multiplicative amplify cannot move an off feature
        zero=self.intervene(self.sae,self.x,[self.off],'add',0.0,add_reference=ref,normalization_center=self.center,normalization_scale=self.scale)
        self.assertTrue(torch.allclose(zero,self.x,atol=1e-6))

    def test_add_keeps_bf16_dtype(self):
        out=self.intervene(self.sae,self.x.to(torch.bfloat16),[self.off],'add',1.0,add_reference=[1.0],
            normalization_center=self.center,normalization_scale=self.scale)
        self.assertEqual(out.dtype,torch.bfloat16)

    def test_add_rejects_missing_or_invalid_reference(self):
        for ref,msg in ((None,'requires add_reference'),([1.0,2.0],'one value per target'),([float('nan')],'finite and positive'),([0.0],'finite and positive')):
            with self.assertRaisesRegex(ValueError,msg):self.intervene(self.sae,self.x,[self.off],'add',1.0,add_reference=ref)

    def test_additive_reference_reads_feature_stats_and_residual_units(self):
        stats={'max':torch.full((24,),2.0),'p99':torch.full((24,),1.5)};stats['max'][3]=0.0;stats['p99'][3]=float('nan')
        ckpt={'feature_stats':stats,'normalization':{'center':self.center,'scale':self.scale}}
        ref,resid=self.runner.additive_reference(self.sae,ckpt,[1,5],'p99')
        self.assertTrue(torch.equal(ref,torch.tensor([1.5,1.5])))
        # unit-norm decoder columns and a shared scalar scale: residual move = scale * reference
        self.assertTrue(torch.allclose(resid,1.5*self.scale[0]*torch.ones(2),atol=1e-5))
        with self.assertRaisesRegex(ValueError,r'Features \[3\]'):self.runner.additive_reference(self.sae,ckpt,[1,3],'max')
        with self.assertRaisesRegex(ValueError,'no feature_stats'):self.runner.additive_reference(self.sae,{},[1],'max')

    def test_clamp_floor_floor_is_per_feature_and_only_raises(self):
        with torch.no_grad():z=self.sae.encode((self.x-self.center)/self.scale)
        on=int(z.gt(0).sum(0).argmax())                     # feature active in some rows
        hi=float(z[:,on].max())
        floor=torch.tensor([3.0,hi/2])                       # off feature raised to 3; on feature raised only where below hi/2
        out=self.intervene(self.sae,self.x,[self.off,on],'clamp_floor',clamp_value=floor,
            normalization_center=self.center,normalization_scale=self.scale)
        znew=z.clone();znew[:,self.off]=3.0;znew[:,on]=torch.maximum(z[:,on],torch.tensor(hi/2))
        expect=self.x+self.scale*(self.sae.decode(znew)-self.sae.decode(z)).detach()
        self.assertTrue(torch.allclose(out,expect,atol=1e-5))
        row=int(z[:,on].argmax())                            # row already above the floor: that feature is untouched
        self.assertAlmostEqual(float(znew[row,on]),hi,places=6)
        same=self.intervene(self.sae,self.x,[self.off],'clamp_floor',clamp_value=0.0,normalization_center=self.center,normalization_scale=self.scale)
        self.assertTrue(torch.allclose(same,self.x,atol=1e-6))   # k = 0 floor is a no-op
        for c,msg in ((None,'requires clamp_value'),([1.0,2.0,3.0],'one value per target'),([float('inf'),1.0],'finite')):
            with self.assertRaisesRegex(ValueError,msg):self.intervene(self.sae,self.x,[self.off,on],'clamp_floor',clamp_value=c)

    def test_clamp_floor_is_strength_times_reference_or_absolute(self):
        stats={'max':torch.full((24,),2.0),'p99':torch.full((24,),1.5)};stats['max'][3]=0.0
        ckpt={'feature_stats':stats,'normalization':{'center':self.center,'scale':self.scale}}
        floor,units=self.runner.clamp_floor(self.sae,ckpt,[1,5],5.0,'max')
        self.assertTrue(torch.equal(floor,torch.tensor([10.0,10.0])))
        self.assertEqual(units,{'clamp_value_source':'strength_x_reference','strength_reference':'max','clamp_latent_value':[10.0,10.0]})
        floor,units=self.runner.clamp_floor(self.sae,ckpt,[1,5],0.0,'max',clamp_value=4.0)
        self.assertEqual((floor,units['clamp_value_source'],units['clamp_latent_value']),(4.0,'absolute',[4.0,4.0]))
        with self.assertRaisesRegex(ValueError,'not both'):self.runner.clamp_floor(self.sae,ckpt,[1],2.0,'max',clamp_value=4.0)
        with self.assertRaisesRegex(ValueError,'>= 0'):self.runner.clamp_floor(self.sae,ckpt,[1],-1.0,'max')
        with self.assertRaisesRegex(ValueError,r'Features \[3\]'):self.runner.clamp_floor(self.sae,ckpt,[3],1.0,'max')

    def test_random_direction_matches_target_norm_per_row_with_fixed_direction(self):
        kw=dict(add_reference=[2.0],normalization_center=self.center,normalization_scale=self.scale)
        with torch.no_grad():z=self.sae.encode((self.x-self.center)/self.scale)
        on=int(z.gt(0).sum(0).argmax())
        for mode,extra in (('add',kw),('ablate',dict(normalization_center=self.center,normalization_scale=self.scale))):
            feat=[self.off] if mode=='add' else [on]
            target=self.intervene(self.sae,self.x,feat,mode,1.5,**extra)
            ctrl=self.intervene(self.sae,self.x,feat,'random_direction',1.5,target_mode=mode,direction_seed=10003,**extra)
            want=(target-self.x).norm(dim=-1);got=(ctrl-self.x).norm(dim=-1)
            self.assertTrue(torch.allclose(got,want,atol=1e-4),mode)
            moved=(ctrl-self.x)[want>0]
            if len(moved):
                u=moved/moved.norm(dim=-1,keepdim=True)
                self.assertTrue(torch.allclose(u,u[0].expand_as(u),atol=1e-4))          # one direction for all rows
                d=(target-self.x)[want>0][0];self.assertLess(abs(float(torch.dot(u[0],d/d.norm()))),.9)  # not the target direction
        a=self.intervene(self.sae,self.x,[self.off],'random_direction',1.0,target_mode='add',direction_seed=10000,**kw)
        b=self.intervene(self.sae,self.x,[self.off],'random_direction',1.0,target_mode='add',direction_seed=10001,**kw)
        self.assertFalse(torch.allclose(a,b));self.assertTrue(torch.equal(a,self.intervene(self.sae,self.x,[self.off],'random_direction',1.0,target_mode='add',direction_seed=10000,**kw)))
        bf=self.intervene(self.sae,self.x.to(torch.bfloat16),[self.off],'random_direction',1.0,target_mode='add',direction_seed=10000,**kw)
        self.assertEqual(bf.dtype,torch.bfloat16)
        for tm,ds,msg in ((None,1,'target_mode'),('random_direction',1,'target_mode'),('add',None,'direction_seed')):
            with self.assertRaisesRegex(ValueError,msg):self.intervene(self.sae,self.x,[self.off],'random_direction',1.0,target_mode=tm,direction_seed=ds,**kw)

    def test_direction_control_settings_and_hook_records_delta_norm(self):
        extra,info=self.runner.resolve_direction_control('add',4,[7])
        self.assertEqual(extra,{'target_mode':'add','direction_seed':10004})
        self.assertEqual((info['run_role'],info['control_index'],info['control_targets']),('direction_control',4,[7]))
        with self.assertRaisesRegex(ValueError,'in \\[0, 18\\]'):self.runner.resolve_direction_control('add',19,[7])
        with self.assertRaisesRegex(ValueError,'no target change'):self.runner.resolve_direction_control('reconstruction_only',0,[])
        from centaur_pipeline.steering import SAESteeringHook
        class Block(torch.nn.Module):
            def forward(self,h):return h
        class Inner(torch.nn.Module):
            def __init__(s):super().__init__();s.layers=torch.nn.ModuleList([Block()])
        class Model(torch.nn.Module):
            def __init__(s):super().__init__();s.model=Inner()
        m=Model();h=self.x.reshape(1,6,12)
        with SAESteeringHook(m,0,self.sae,[self.off],'add',1.0,add_reference=[2.0],normalization_center=self.center,normalization_scale=self.scale) as hook:
            out=m.model.layers[0](h)
        self.assertAlmostEqual(hook.last_delta_l2,float((out[0,-1]-h[0,-1]).norm()),places=4)
        self.assertGreater(hook.last_delta_l2,0)

    def test_zero_strength_neutral_modes(self):
        f=self.runner.zero_strength_is_neutral_run
        for mode in ('amplify','suppress','add','clamp_floor'):self.assertTrue(f(mode,0.0),mode)
        self.assertFalse(f('clamp_floor',0.0,clamp_value=2.0))      # absolute floor moves latents
        self.assertFalse(f('add',1.0));self.assertFalse(f('ablate',0.0));self.assertFalse(f('reconstruction_only',0.0))
        self.assertFalse(f('matched_random_feature',0.0))

    def test_removed_and_renamed_modes_fail_loudly(self):
        # matched_random_feature/random_feature were unmatched single-feature controls; clamp_positive is now clamp_floor.
        for mode in ('matched_random_feature','random_feature','clamp_positive'):
            with self.assertRaisesRegex(ValueError,'Unknown intervention mode'):
                self.intervene(self.sae,self.x,[self.off],mode,1.0,clamp_value=1.0,normalization_center=self.center,normalization_scale=self.scale)

    def test_intervention_step_must_be_branch_step_for_opening_delimiter(self):
        self.runner.check_intervention_step('opening_delimiter',1)
        self.runner.check_intervention_step('prompt_last',3)
        with self.assertRaisesRegex(ValueError,'not the branch step'):self.runner.check_intervention_step('opening_delimiter',2)

if __name__=='__main__':unittest.main()
