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

    def final_settings_fixture(self):
        config={'mode':'add','strength_reference':'max','clamp_value':None,'layer':12,
            'token_position':'opening_delimiter','prompt_variant':'full_prefix','model_id':'model',
            'model_revision':'revision','dtype':'bfloat16','device':'cuda','model_sharding':'two-gpu',
            'prefill_mode':'chunked','prefill_chunk_size':512,'target_feature_ids':[7],
            'outcome':'directed','expected_direction':1,'selected_strength':5.0,
            'validation_split':'Feature Validation','contexts_csv_sha256':'ctx','sae_checkpoint_sha256':'ckpt',
            'frozen_file_sha256':'frozen','frozen_fingerprint':'frozen-fp','control_fingerprints':['controls-fp'],
            'validation_baseline_sha256':'baseline','validation_baseline_manifest_fingerprint':'baseline-manifest',
            'validation_split_ids_fingerprint':'validation-ids',
            'direction_control_seeds':[10000+i for i in range(19)],
            'validation_run_manifest_fingerprints':[f'{i:064x}' for i in range(39)]}
        document={'selected_strength':5.0,'selected_level_passed':True,'frozen_configuration':config}
        from centaur_pipeline.provenance import fingerprint
        document['decision_fingerprint']=fingerprint(document)
        runtime={k:config[k] for k in self.runner.FROZEN_EXECUTION_FIELDS}
        runtime.update({k:config[k] for k in ('target_feature_ids','outcome','expected_direction','contexts_csv_sha256',
            'sae_checkpoint_sha256','frozen_file_sha256','frozen_fingerprint')})
        return document,runtime

    def test_final_configuration_is_required_and_manual_targets_are_refused(self):
        with self.assertRaisesRegex(ValueError,'requires --frozen'):
            self.runner.require_final_configuration('Final Steering Evaluation',None,None,None,'')
        with self.assertRaisesRegex(ValueError,'rejects manual --features'):
            self.runner.require_final_configuration('Final Steering Evaluation','frozen','directed','settings','7')
        with self.assertRaisesRegex(ValueError,'only used for Final'):
            self.runner.require_final_configuration('Feature Validation',None,None,'settings','')

    def test_final_frozen_configuration_rejects_every_override_and_bad_provenance(self):
        doc,runtime=self.final_settings_fixture()
        self.assertEqual(self.runner.validate_final_settings_document(doc,runtime)['selected_strength'],5.0)
        for key,value,message in (
            ('mode','clamp_floor','differs from Feature Validation'),
            ('strength_reference','p99','differs from Feature Validation'),
            ('layer',13,'differs from Feature Validation'),
            ('token_position','prompt_last','differs from Feature Validation'),
            ('prompt_variant','game_local','differs from Feature Validation'),
            ('sae_checkpoint_sha256','other','differs from Feature Validation'),
            ('frozen_file_sha256','other','differs from Feature Validation'),
            ('contexts_csv_sha256','other','differs from Feature Validation')):
            with self.subTest(key=key):
                changed=dict(runtime);changed[key]=value
                with self.assertRaisesRegex(ValueError,message):self.runner.validate_final_settings_document(doc,changed)
        for strength,reference,clamp,message in ((10.0,'max',None,'--strength differs'),
                (5.0,'p90',None,'--strength-reference differs'),(5.0,'max',1.0,'--clamp-value differs')):
            with self.assertRaisesRegex(ValueError,message):
                self.runner.resolve_final_overrides(doc['frozen_configuration'],strength,reference,clamp)
        invalid={**doc,'decision_fingerprint':'stale'}
        with self.assertRaisesRegex(ValueError,'decision fingerprint'):
            self.runner.validate_final_settings_document(invalid,runtime)
        for bad in ({**doc,'selected_level_passed':False},
                    {**doc,'frozen_configuration':{**doc['frozen_configuration'],'validation_run_manifest_fingerprints':['one']}}):
            from centaur_pipeline.provenance import fingerprint
            bad['decision_fingerprint']=fingerprint({k:v for k,v in bad.items() if k!='decision_fingerprint'})
            with self.assertRaisesRegex(ValueError,'not selected|require one target'):
                self.runner.validate_final_settings_document(bad,runtime)
        duplicated={**doc,'frozen_configuration':{**doc['frozen_configuration'],
            'validation_run_manifest_fingerprints':['same']*39}}
        from centaur_pipeline.provenance import fingerprint
        duplicated['decision_fingerprint']=fingerprint({k:v for k,v in duplicated.items() if k!='decision_fingerprint'})
        with self.assertRaisesRegex(ValueError,'must be unique'):
            self.runner.validate_final_settings_document(duplicated,runtime)
        missing_split={**doc,'frozen_configuration':{k:v for k,v in doc['frozen_configuration'].items()
            if k!='validation_split_ids_fingerprint'}}
        missing_split['decision_fingerprint']=fingerprint({k:v for k,v in missing_split.items() if k!='decision_fingerprint'})
        with self.assertRaisesRegex(ValueError,'incomplete'):
            self.runner.validate_final_settings_document(missing_split,runtime)

    def test_final_control_file_must_match_frozen_discovery_and_validation_fingerprint(self):
        from centaur_pipeline.provenance import fingerprint
        payload={'target_feature_ids':[7],'sae_checkpoint_sha256':'ckpt','frozen_file_sha256':'frozen',
                 'control_sets':[[8]]}
        controls={**payload,'controls_fingerprint':fingerprint(payload)}
        config={'control_fingerprints':[controls['controls_fingerprint']]}
        feats,_=self.runner.resolve_final_control_file(controls,[7],0,'ckpt','frozen',config)
        self.assertEqual(feats,[8])
        with self.assertRaisesRegex(ValueError,'different frozen discovery'):
            self.runner.resolve_final_control_file(controls,[7],0,'ckpt','other',config)
        with self.assertRaisesRegex(ValueError,'not part of the Feature Validation'):
            self.runner.resolve_final_control_file(controls,[7],0,'ckpt','frozen',{'control_fingerprints':['other']})
    def test_control_run_rejects_tampered_control_file_fingerprint(self):
        from centaur_pipeline.provenance import fingerprint
        payload={'target_feature_ids':[7],'sae_checkpoint_sha256':'ckpt','control_sets':[[8]]}
        controls={**payload,'controls_fingerprint':fingerprint(payload)}
        self.assertEqual(self.runner.resolve_control_run(controls,[7],0,'ckpt')[0],[8])
        controls['control_sets']=[[9]]
        with self.assertRaisesRegex(ValueError,'Controls fingerprint'):
            self.runner.resolve_control_run(controls,[7],0,'ckpt')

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

    def test_steering_token_metadata_comes_from_scorer_and_matches_baseline(self):
        score={'candidate_ids_a':[8,13,4],'candidate_ids_b':[8,14], 'branch_index':1,
            'branch_token_a':13,'branch_token_b':14,'branch_token_count_a':3,'branch_token_count_b':2,
            'boundary_status':'stable_exact_concatenation','max_input_tokens':4096}
        baseline={'arm_a_continuation_token_ids':'[8, 13, 4]','arm_b_continuation_token_ids':'[8, 14]',
            'choice_branch_token_index':'1','choice_branch_arm_a_token_id':'13','choice_branch_arm_b_token_id':'14',
            'choice_branch_token_count_a':'3','choice_branch_token_count_b':'2'}
        values=self.runner.validated_scoring_metadata(score,[8,13,4],[8,14],1,baseline)
        self.assertEqual(values['arm_a_continuation_token_ids'],'[8, 13, 4]')
        self.assertEqual(values['arm_b_continuation_token_ids'],'[8, 14]')
        self.assertEqual(values['choice_branch_token_index'],1)
        changed={**score,'candidate_ids_a':[8,99,4]}
        with self.assertRaisesRegex(ValueError,'scorer arm A candidate token IDs'):
            self.runner.validated_scoring_metadata(changed,[8,13,4],[8,14],1,baseline)
        changed_baseline={**baseline,'choice_branch_token_index':'2'}
        with self.assertRaisesRegex(ValueError,'branch index'):
            self.runner.validated_scoring_metadata(score,[8,13,4],[8,14],1,changed_baseline)
        changed_baseline={**baseline,'arm_b_continuation_token_ids':'[8, 15]'}
        with self.assertRaisesRegex(ValueError,'baseline arm B candidate token IDs'):
            self.runner.validated_scoring_metadata(score,[8,13,4],[8,14],1,changed_baseline)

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
        # In this deliberately tiny residual space, BF16 cannot attain the
        # requested norm along the seeded direction; refuse to emit a false match.
        with self.assertRaisesRegex(RuntimeError,'differs from target'):
            self.intervene(self.sae,self.x.to(torch.bfloat16),[self.off],'random_direction',1.0,target_mode='add',direction_seed=10000,**kw)
        for tm,ds,msg in ((None,1,'target_mode'),('random_direction',1,'target_mode'),('add',None,'direction_seed')):
            with self.assertRaisesRegex(ValueError,msg):self.intervene(self.sae,self.x,[self.off],'random_direction',1.0,target_mode=tm,direction_seed=ds,**kw)

    def test_random_direction_matches_post_cast_norm_for_bf16_fp16_fp32(self):
        from centaur_pipeline.steering import random_unit_direction, _random_direction_with_matched_realized_norm
        torch.manual_seed(91)
        for dtype in (torch.bfloat16,torch.float16,torch.float32):
            with self.subTest(dtype=dtype):
                x=(torch.randn(8,4096)*0.5+0.5).to(dtype)
                intended=torch.full((8,1),0.0011,dtype=torch.float64)
                target_direction=random_unit_direction(4096,4401).reshape(1,-1)
                target=(x.double()+intended*target_direction).to(dtype)
                target_norm=(target.double()-x.double()).norm(dim=-1,keepdim=True)
                if dtype == torch.bfloat16:
                    self.assertFalse(torch.allclose(target_norm,intended,atol=1e-8,rtol=0))
                direction=random_unit_direction(4096,4402)
                ctrl=_random_direction_with_matched_realized_norm(x,target_norm,direction)
                realized=(ctrl.double()-x.double()).norm(dim=-1,keepdim=True)
                self.assertEqual(ctrl.dtype,dtype)
                self.assertTrue(torch.all((realized-target_norm).abs()<=1e-4))
                again=_random_direction_with_matched_realized_norm(x,target_norm,direction)
                self.assertTrue(torch.equal(ctrl,again))

    def test_random_direction_zero_strength_and_unattainable_norm_fail_closed(self):
        from centaur_pipeline.steering import random_unit_direction, _random_direction_with_matched_realized_norm
        zero=torch.zeros((3,1),dtype=torch.float64)
        x=torch.tensor([[0.5,1.0],[1.5,2.0]],dtype=torch.bfloat16)
        self.assertTrue(torch.equal(_random_direction_with_matched_realized_norm(x,zero,random_unit_direction(2,3)),x))
        x_bf16=self.x.to(torch.bfloat16)
        neutral=self.intervene(self.sae,x_bf16,[self.off],'random_direction',0.0,target_mode='add',
            direction_seed=10000,add_reference=[1.0],normalization_center=self.center,normalization_scale=self.scale)
        self.assertTrue(torch.equal(neutral,x_bf16))
        with self.assertRaisesRegex(RuntimeError,'differs from target by more than 0.0001'):
            _random_direction_with_matched_realized_norm(torch.tensor([[1.0]],dtype=torch.bfloat16),
                torch.tensor([[0.01]],dtype=torch.float64),random_unit_direction(1,3))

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
