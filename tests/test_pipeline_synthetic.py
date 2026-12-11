"""CPU-only synthetic integration tests. Never load Minitaur or use human prompts."""
import csv, importlib.util, json, math, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'artifacts/minitaur_baseline'))
try: import torch
except ImportError: torch=None

from centaur_pipeline.cognitive import choice_probability,fit_wilson_model,recover_parameters
from centaur_pipeline.behavior import paired_intervention_summary
from centaur_pipeline.discovery import benjamini_hochberg
from centaur_pipeline.provenance import make_run_manifest,write_or_validate_manifest,write_or_validate_run_lock,fingerprint
from result_storage import merge_result_shards

@unittest.skipIf(torch is None,"PyTorch is not installed; synthetic model integration needs CPU PyTorch")
class TinyModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from evaluate_minitaur_baseline import score_choice_pair
        from centaur_pipeline.activation import extract_one
        from centaur_pipeline.sae import SparseAutoencoder,normalize_fit
        from centaur_pipeline.steering import SAESteeringHook,intervene_latent
        cls.score=staticmethod(score_choice_pair);cls.extract=staticmethod(extract_one)
        cls.SAE=SparseAutoencoder;cls.normalize_fit=staticmethod(normalize_fit)
        cls.SteeringHook=SAESteeringHook;cls.intervene=staticmethod(intervene_latent)

    def make_tokenizer(self,delimiter_anywhere=False):
        class Enc:
            def __init__(self,ids):self.input_ids=ids
        class CharTokenizer:
            def encode(self,text,add_special_tokens=False):
                # Tiny stand-in for a tokenizer where the response opener is a
                # single token; other text remains character-tokenized.
                if delimiter_anywhere:  # Llama-like: " <<" is one token wherever it occurs
                    ids=[];parts=text.split(' <<')
                    for j,part in enumerate(parts):ids+=([129] if j else [])+[ord(c)+2 for c in part]
                else:ids=[129] if text==' <<' else [ord(c)+2 for c in text]
                return ([1]+ids) if add_special_tokens else ids
            def __call__(self,text,add_special_tokens=True,return_tensors=None):
                ids=self.encode(text,add_special_tokens)
                if return_tensors=='pt':return Enc(torch.tensor([ids],dtype=torch.long))
                return Enc(ids)
        return CharTokenizer()

    def make_lm(self):
        class TinyBlock(torch.nn.Module):
            def __init__(self,d):
                super().__init__();self.proj=torch.nn.Linear(d,d,bias=False)
            def forward(self,x,past=None):
                if past is None:
                    past_sum=torch.zeros((x.shape[0],1,x.shape[-1]),device=x.device,dtype=x.dtype);past_length=0
                else:past_sum,past_length=past
                sums=x.cumsum(dim=1)+past_sum
                hidden=torch.tanh(self.proj(sums))
                cache=(past_sum+x.sum(dim=1,keepdim=True),past_length+x.shape[1])
                return hidden,cache
        class Backbone(torch.nn.Module):
            def __init__(self,d):
                super().__init__();self.embed=torch.nn.Embedding(130,d);self.position_embed=torch.nn.Embedding(4096,d)
                self.layers=torch.nn.ModuleList([TinyBlock(d)]);self.call_trace=[]
            def forward(self,input_ids,past_key_values=None,use_cache=True,return_dict=True,
                        attention_mask=None,position_ids=None):
                past_length=0 if past_key_values is None else past_key_values[0][1]
                if position_ids is None:
                    position_ids=torch.arange(past_length,past_length+input_ids.shape[1],device=input_ids.device).unsqueeze(0)
                self.call_trace.append({'input_ids':input_ids.detach().cpu().tolist(),
                  'input_device':str(input_ids.device),
                  'past_key_values_is_none':past_key_values is None,
                  'attention_mask':None if attention_mask is None else attention_mask.detach().cpu().tolist(),
                  'position_ids':position_ids.detach().cpu().tolist()})
                x=self.embed(input_ids)+self.position_embed(position_ids);new=[]
                for i,layer in enumerate(self.layers):
                    prior=None if past_key_values is None else past_key_values[i]
                    x,cache=layer(x,prior);new.append(cache)
                return type('Out',(),{'last_hidden_state':x,'past_key_values':tuple(new)})()
        class LM(torch.nn.Module):
            def __init__(self):
                super().__init__();self.model=Backbone(8);self.lm_head=torch.nn.Linear(8,130,bias=False)
                self.config=type('Config',(),{'max_position_embeddings':4096})()
            def forward(self,input_ids,**kwargs):return self.model(input_ids,**kwargs)
            def get_input_embeddings(self):return self.model.embed
        torch.manual_seed(5);return LM().eval()

    def naive_seq_logprob(self,model,tok,prompt,candidate):
        p=tok(prompt,add_special_tokens=True).input_ids;c=tok.encode(candidate,False)
        ids=torch.tensor([p+c],dtype=torch.long)
        with torch.inference_mode():
            out=model.model(ids,use_cache=False,return_dict=True)
            logits=model.lm_head(out.last_hidden_state[0]).float();lp=torch.log_softmax(logits,dim=-1)
            return sum(float(lp[len(p)-1+i,c[i]]) for i in range(len(c)))

    def test_actual_evaluator_cache_matches_naive_teacher_forcing(self):
        model=self.make_lm();tok=self.make_tokenizer();prompt='Psych task. You press'
        a=' <<A>>';b=' <<B>>'
        score=self.score(model,tok,prompt,a,b,'cpu',4096)
        expected_a=self.naive_seq_logprob(model,tok,prompt,a);expected_b=self.naive_seq_logprob(model,tok,prompt,b)
        self.assertEqual(score['candidate_ids_a'],tok.encode(a,False))
        self.assertEqual(score['candidate_ids_b'],tok.encode(b,False))
        # The cached path accumulates per-step float32 log probabilities, while
        # the naive path sums full-sequence float32 values as Python floats.
        # For these six-token candidates, the GPU-server discrepancy was
        # 1.91e-6 at a score magnitude near 32 (well below one float32 ULP).
        sequence_logprob_atol=5e-6
        self.assertLessEqual(abs(score['sequence_logprob_a']-expected_a),sequence_logprob_atol)
        self.assertLessEqual(abs(score['sequence_logprob_b']-expected_b),sequence_logprob_atol)
        self.assertAlmostEqual(score['branch_probability_a']+score['branch_probability_b'],1.0,places=7)
        self.assertTrue(0<score['branch_probability_a']<1)
        self.assertTrue(0<score['branch_probability_b']<1)
        self.assertTrue(0<score['branch_vocabulary_mass']<=1)

    def test_single_device_full_prefill_defaults_match_explicit_legacy_call(self):
        tok=self.make_tokenizer();args=('Psych task. You press',' <<A>>',' <<B>>','cpu',4096)
        implicit=self.score(self.make_lm(),tok,*args)
        explicit=self.score(self.make_lm(),tok,*args,prefill_mode='full',prefill_chunk_size=512)
        self.assertEqual(implicit['candidate_ids_a'],explicit['candidate_ids_a'])
        self.assertAlmostEqual(implicit['branch_probability_a'],explicit['branch_probability_a'],places=7)
        self.assertEqual(implicit['prefill_forward_count'],1)

    def test_chunked_prefill_matches_full_scoring_and_preserves_cache_positions(self):
        prompt='Psych task. You press';candidate_a=' <<A>>';candidate_b=' <<B>>'
        full_model=self.make_lm();tok=self.make_tokenizer()
        full=self.score(full_model,tok,prompt,candidate_a,candidate_b,'cpu',4096,prefill_mode='full')
        prompt_ids=tok(prompt,add_special_tokens=True).input_ids
        self.assertEqual(prompt_ids[0],1)  # BOS is included in the first prefill chunk.
        for chunk_size in (1,7,len(prompt_ids)-1,len(prompt_ids),len(prompt_ids)+3):
            model=self.make_lm();lm_head_shapes=[]
            hook=model.lm_head.register_forward_hook(
                lambda _module,inputs,_output:lm_head_shapes.append(tuple(inputs[0].shape)))
            try:
                chunked=self.score(model,tok,prompt,candidate_a,candidate_b,'cpu',4096,
                  prefill_mode='chunked',prefill_chunk_size=chunk_size)
            finally:hook.remove()

            # Both candidates retain the same tokenizer IDs and branch point.
            self.assertEqual(chunked['candidate_ids_a'],full['candidate_ids_a'])
            self.assertEqual(chunked['candidate_ids_b'],full['candidate_ids_b'])
            self.assertEqual(chunked['branch_index'],full['branch_index'])
            for key in ('sequence_logprob_a','sequence_logprob_b','branch_probability_a',
                        'branch_probability_b','branch_vocabulary_mass'):
                self.assertAlmostEqual(chunked[key],full[key],delta=1e-5,msg=f'{key}, chunk_size={chunk_size}')
            self.assertAlmostEqual(chunked['branch_probability_a']+chunked['branch_probability_b'],1.0,places=7)
            self.assertTrue(0<chunked['branch_vocabulary_mass']<=1)

            prefill_calls=math.ceil(len(prompt_ids)/chunk_size)
            calls=model.model.call_trace
            self.assertEqual(len(calls[:prefill_calls]),prefill_calls)
            seen_ids=[];expected_start=0
            for call in calls[:prefill_calls]:
                ids=call['input_ids'][0];seen_ids.extend(ids)
                expected_end=expected_start+len(ids)
                self.assertEqual(call['position_ids'],[list(range(expected_start,expected_end))])
                self.assertEqual(call['attention_mask'],[[1]*expected_end])
                self.assertEqual(call['past_key_values_is_none'],expected_start==0)
                expected_start=expected_end
            self.assertEqual(seen_ids,prompt_ids)  # no missing, repeated, or reordered chunk tokens
            self.assertTrue(all(not call['past_key_values_is_none'] for call in calls[prefill_calls:]))
            # The LM head sees only a single final hidden vector, never every
            # prefill token's vocabulary logits.
            self.assertTrue(lm_head_shapes)
            self.assertTrue(all(shape==(1,8) for shape in lm_head_shapes))

    def test_full_and_chunked_activation_extraction_match_exact_target_token(self):
        from centaur_pipeline.activation import extract_one
        tok=self.make_tokenizer();prompt='long synthetic prompt across chunks'
        for token_position in ('prompt_last','opening_delimiter'):
            full,_=extract_one(self.make_lm(),tok,prompt,[0],token_position)
            for chunk_size in (1,3,7):
                chunked,info=extract_one(self.make_lm(),tok,prompt,[0],token_position,
                    prefill_mode='chunked',prefill_chunk_size=chunk_size)
                self.assertTrue(torch.allclose(full[0],chunked[0],atol=1e-6,rtol=1e-6))
                self.assertEqual(info['selected_token_index'],info['input_token_count']-1)
                self.assertEqual(info['prefill_mode'],'chunked')

    def test_chunked_steering_hooks_fire_once_at_target_token_call(self):
        prompt='synthetic prompt';tok=self.make_tokenizer();a=' <<A>>';b=' <<B>>'
        from centaur_pipeline.steering import SAESteeringHook
        from centaur_pipeline.sae import SparseAutoencoder
        for token_position in ('prompt_last','opening_delimiter'):
            model=self.make_lm();sae=SparseAutoencoder(8,16,top_k=2)
            ids=tok(prompt,add_special_tokens=True).input_ids
            prefill_calls=math.ceil(len(ids)/4)
            expected=prefill_calls-1 if token_position=='prompt_last' else prefill_calls
            with SAESteeringHook(model,0,sae,[0],'amplify',0.0,token_index=-1,
                                 apply_on_call=expected) as hook:
                score=self.score(model,tok,prompt,a,b,'cpu',4096,
                    prefill_mode='chunked',prefill_chunk_size=4)
            hook.assert_applied_once(expected)
            self.assertGreaterEqual(hook.calls,score['prefill_forward_count']+1)
            self.assertEqual(hook.applied_calls,[expected])

    def test_nonzero_steering_matches_full_and_chunked_at_both_target_positions(self):
        from centaur_pipeline.activation import extract_one
        from centaur_pipeline.steering import SAESteeringHook
        from centaur_pipeline.sae import SparseAutoencoder
        tok=self.make_tokenizer(delimiter_anywhere=True)
        prompt='synthetic prompt across chunk boundaries';candidate_a=' <<A>>';candidate_b=' <<B>>'
        chunk_size=5
        for token_position in ('prompt_last','opening_delimiter'):
            runs={}
            for prefill_mode in ('full','chunked'):
                model=self.make_lm();sae=SparseAutoencoder(8,16,top_k=4)
                extracted,_=extract_one(model,tok,prompt,[0],token_position,
                    prefill_mode=prefill_mode,prefill_chunk_size=chunk_size)
                prompt_ids=tok(prompt,add_special_tokens=True).input_ids
                prefill_calls=(math.ceil(len(prompt_ids)/chunk_size) if prefill_mode=='chunked' else 1)
                expected_call=(prefill_calls-1 if token_position=='prompt_last' else prefill_calls)
                before=[];after=[]
                def capture(target):
                    seen={'n':0}
                    def hook(_module,_inputs,output):
                        call=seen['n'];seen['n']+=1
                        if call==expected_call:
                            hidden=output[0] if isinstance(output,tuple) else output
                            target.append(hidden[:,-1,:].detach().cpu())
                    return hook
                before_handle=model.model.layers[0].register_forward_hook(capture(before))
                try:
                    with SAESteeringHook(model,0,sae,list(range(16)),'ablate',1.0,
                                         token_index=-1,apply_on_call=expected_call) as steering_hook:
                        after_handle=model.model.layers[0].register_forward_hook(capture(after))
                        try:
                            score=self.score(model,tok,prompt,candidate_a,candidate_b,'cpu',4096,
                                prefill_mode=prefill_mode,prefill_chunk_size=chunk_size)
                        finally:
                            after_handle.remove()
                    steering_hook.assert_applied_once(expected_call)
                finally:
                    before_handle.remove()
                self.assertEqual(len(before),1);self.assertEqual(len(after),1)
                self.assertTrue(torch.allclose(before[0].squeeze(0),extracted[0],atol=1e-6,rtol=1e-6))
                self.assertGreater(float((after[0]-before[0]).abs().max()),1e-7)
                runs[prefill_mode]=(score,before[0],after[0],after[0]-before[0])
            full,chunked=runs['full'],runs['chunked']
            self.assertEqual(full[0]['branch_index'],chunked[0]['branch_index'])
            self.assertAlmostEqual(full[0]['branch_probability_a'],chunked[0]['branch_probability_a'],delta=1e-5)
            self.assertTrue(torch.allclose(full[1],chunked[1],atol=1e-6,rtol=1e-6))
            self.assertTrue(torch.allclose(full[2],chunked[2],atol=1e-6,rtol=1e-6))
            self.assertTrue(torch.allclose(full[3],chunked[3],atol=1e-6,rtol=1e-6))

    def test_opening_delimiter_extraction_matches_steering_delimiter_forward(self):
        from centaur_pipeline.activation import extract_one
        from centaur_pipeline.steering import SAESteeringHook
        from centaur_pipeline.sae import SparseAutoencoder
        tok=self.make_tokenizer(delimiter_anywhere=True);prompt='delimiter alignment prompt'
        model=self.make_lm()
        extracted,_=extract_one(model,tok,prompt,[0],'opening_delimiter')
        sae=SparseAutoencoder(8,16,top_k=4);observed=[]
        calls={'n':0}
        def capture(_module,_inputs,output):
            call=calls['n'];calls['n']+=1
            if call==1:
                hidden=output[0] if isinstance(output,tuple) else output
                observed.append(hidden[:,-1,:].detach().cpu())
        handle=model.model.layers[0].register_forward_hook(capture)
        try:
            with SAESteeringHook(model,0,sae,[0],'amplify',0.0,token_index=-1,apply_on_call=1) as hook:
                self.score(model,tok,prompt,' <<A>>',' <<B>>','cpu',4096)
            hook.assert_applied_once(1)
        finally:
            handle.remove()
        self.assertEqual(len(observed),1)
        self.assertTrue(torch.allclose(extracted[0],observed[0].squeeze(0),atol=1e-6,rtol=1e-6))

    def test_activation_inputs_use_embedding_device(self):
        from centaur_pipeline.activation import extract_one
        model=self.make_lm();tok=self.make_tokenizer()
        extract_one(model,tok,'device check',[0],'prompt_last')
        self.assertTrue(model.model.call_trace)
        self.assertTrue(all(call['input_device']==str(model.get_input_embeddings().weight.device)
                            for call in model.model.call_trace))

    def test_activation_resume_rejects_prefill_manifest_mismatch(self):
        from centaur_pipeline.activation import extract_dataset
        tok=self.make_tokenizer();row={'unique_prompt_id':'p1','split':'SAE Training','p':'context'}
        with tempfile.TemporaryDirectory() as d:
            kwargs=dict(rows=[row],layer_indices=[0],prompt_column='p',variant='full_prefix',
                split='SAE Training',token_position='prompt_last',output_dir=d,model_id='tiny',
                model_revision='r1',dtype='float32',device='cpu',input_data_fingerprint='abc')
            extract_dataset(self.make_lm(),tok,model_sharding='single',prefill_mode='full',**kwargs)
            manifest=Path(d)/'activation_run_shard_0.manifest.json'
            before=manifest.read_text()
            with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                extract_dataset(self.make_lm(),tok,model_sharding='single',prefill_mode='chunked',
                    prefill_chunk_size=2,**kwargs)
            self.assertEqual(manifest.read_text(),before)

    def test_zero_strength_hook_preserves_baseline_branch_probability(self):
        from centaur_pipeline.steering import SAESteeringHook
        from centaur_pipeline.sae import SparseAutoencoder
        tok=self.make_tokenizer();prompt='short prompt';a=' <<A>>';b=' <<B>>'
        baseline=self.score(self.make_lm(),tok,prompt,a,b,'cpu',4096)
        model=self.make_lm();sae=SparseAutoencoder(8,16,top_k=2)
        with SAESteeringHook(model,0,sae,[0],'amplify',0.0,token_index=-1,apply_on_call=1) as hook:
            steered=self.score(model,tok,prompt,a,b,'cpu',4096)
        hook.assert_applied_once(1)
        self.assertAlmostEqual(steered['branch_probability_a'],baseline['branch_probability_a'],places=7)
    def test_activation_position_and_hook_lifecycle(self):
        model=self.make_lm();tok=self.make_tokenizer();prompt='context You press'
        acts,meta=self.extract(model,tok,prompt,[0],'opening_delimiter',' <<','cpu')
        self.assertEqual(acts[0].shape,(8,));self.assertFalse(meta['human_choice_or_reward_in_input'])
        sae=self.SAE(8,16,top_k=3);x=acts[0].unsqueeze(0)
        unchanged=self.intervene(sae,x,[2],'zero_strength',0.0)
        self.assertTrue(torch.equal(x,unchanged))
        before=model(torch.tensor([[1,ord('x')+2]],dtype=torch.long)).last_hidden_state
        with self.SteeringHook(model,0,sae,[2],'ablate',1.0,token_index=-1):
            _=model(torch.tensor([[1,ord('x')+2]],dtype=torch.long))
        after=model(torch.tensor([[1,ord('x')+2]],dtype=torch.long)).last_hidden_state
        self.assertTrue(torch.allclose(before,after)) # hook is removed after context exit

    def test_steering_hook_can_apply_once_before_cached_candidate_scoring(self):
        model=self.make_lm();sae=self.SAE(8,16,top_k=3)
        ids=torch.tensor([[1,ord('x')+2,ord('y')+2]],dtype=torch.long)
        with self.SteeringHook(model,0,sae,[2],'ablate',1.0,token_index=-1,apply_on_call=0):
            _=model(ids,use_cache=True)
            after_first_cached_step=model(torch.tensor([[ord('z')+2]]),use_cache=True).last_hidden_state
        plain_cached_step=model(torch.tensor([[ord('z')+2]]),use_cache=True).last_hidden_state
        self.assertTrue(torch.allclose(after_first_cached_step,plain_cached_step))

    def test_delimiter_steering_changes_only_the_delimiter_step(self):
        # score_choice_pair: call 0 = prompt prefill, call 1 = shared " <<" step (gives branch logits).
        model=self.make_lm();tok=self.make_tokenizer(delimiter_anywhere=True);prompt='context You press'
        sae=self.SAE(8,16,top_k=8)
        calls=[]
        handle=model.model.layers[0].register_forward_hook(lambda _m,_i,o:calls.append(o[0].clone()))
        try:
            base=self.score(model,tok,prompt,' <<A>>',' <<B>>','cpu',4096);base_calls=calls[:];calls.clear()
            with self.SteeringHook(model,0,sae,list(range(16)),'ablate',1.0,token_index=-1,apply_on_call=1):
                steered=self.score(model,tok,prompt,' <<A>>',' <<B>>','cpu',4096)
        finally:handle.remove()
        self.assertEqual(base['branch_index'],1)                    # " <<" is the shared prefix
        self.assertTrue(torch.equal(calls[0],base_calls[0]))      # prompt prefill untouched
        self.assertEqual(calls[1].shape[1],1)                      # delimiter step is a single token
        self.assertNotAlmostEqual(steered['branch_logit_a'],base['branch_logit_a'],places=4)
        with self.SteeringHook(model,0,sae,[0],'zero_strength',0.0,token_index=-1,apply_on_call=1):
            zero=self.score(model,tok,prompt,' <<A>>',' <<B>>','cpu',4096)
        self.assertAlmostEqual(zero['branch_probability_a'],base['branch_probability_a'],places=7)

    def test_scalar_normalization_and_unit_norm_decoder_training(self):
        from centaur_pipeline.sae import train_sae
        torch.manual_seed(7);x=torch.randn(300,12)*torch.linspace(.1,10,12)+3
        xn,center,scale=self.normalize_fit(x)
        self.assertTrue(torch.all(scale==scale[0]))                       # one shared scale
        self.assertAlmostEqual(float(xn.pow(2).mean()),1.0,places=4)      # mean per-dim variance 1
        self.assertGreater(float(xn[:,-1].std()/xn[:,0].std()),50)        # relative dimension scales kept
        with tempfile.TemporaryDirectory() as d:
            torch.save(x[:240],Path(d)/'train.pt');torch.save(x[240:],Path(d)/'val.pt')
            report=train_sae(Path(d)/'train.pt',Path(d)/'val.pt',Path(d)/'sae',dictionary_size=24,top_k=4,epochs=3,batch_size=64)
            ckpt=torch.load(Path(d)/'sae'/'sae_checkpoint.pt',weights_only=False)
        norms=ckpt['model']['decoder.weight'].norm(dim=0)
        self.assertTrue(torch.allclose(norms,torch.ones_like(norms),atol=1e-5))
        self.assertIn('convention',ckpt['normalization']);self.assertTrue(np.isfinite(report['validation_metrics']['explained_variance']))

    def test_checkpoint_records_activation_source_hashes_and_feature_stats(self):
        from centaur_pipeline.sae import train_sae
        from centaur_pipeline.provenance import file_sha256
        torch.manual_seed(8);x=torch.randn(300,12)
        with tempfile.TemporaryDirectory() as d:
            torch.save(x[:240],Path(d)/'train.pt');torch.save(x[240:],Path(d)/'val.pt')
            train_sae(Path(d)/'train.pt',Path(d)/'val.pt',Path(d)/'sae',dictionary_size=24,top_k=4,epochs=2,batch_size=64,
                      layer=14,token_position='opening_delimiter',prompt_variant='full_prefix')
            ckpt=torch.load(Path(d)/'sae'/'sae_checkpoint.pt',weights_only=False);train_hash=file_sha256(Path(d)/'train.pt')
        c=ckpt['config']
        self.assertEqual((c['layer'],c['token_position'],c['prompt_variant']),(14,'opening_delimiter','full_prefix'))
        self.assertEqual(c['train_activation_sha256'],train_hash)
        # B-09: stats cover the whole outer SAE Training split (train + internal validation rows).
        st=ckpt['feature_stats'];self.assertEqual(st['max'].shape,(24,));self.assertEqual(st['rows'],300)
        self.assertEqual(st['split'],'SAE Training (train + internal validation)')
        self.assertEqual(st['fired_rows'].dtype,torch.long)
        self.assertTrue(torch.equal(st['fired_rows'],torch.round(st['frequency']*300).long()))
        fired=st['frequency']>0
        self.assertTrue(torch.all(st['p50'][fired]<=st['p99'][fired]+1e-6))
        self.assertTrue(torch.all(st['p99'][fired]<=st['max'][fired]+1e-6))
        self.assertTrue(torch.isnan(st['p50'][~fired]).all())

    def test_auxk_trains_dead_latents_only_on_residual_error(self):
        torch.manual_seed(9);sae=self.SAE(12,24,top_k=2,aux_k=4);x=torch.randn(32,12)
        self.assertTrue(torch.allclose(sae.encoder.weight,sae.decoder.weight.t()))      # tied init
        self.assertEqual(float(sae(x)['aux_loss']),0.0)                                    # no dead mask, no aux
        dead=torch.zeros(24,dtype=torch.bool);dead[:12]=True
        res=sae(x,dead_mask=dead);self.assertGreater(float(res['aux_loss']),0.0)
        self.assertAlmostEqual(float(res['loss']),float(res['reconstruction_loss']+res['aux_loss']/32),places=5)
        sae.zero_grad();(res['aux_loss']).backward()
        self.assertEqual(float(sae.encoder.weight.grad[12:].abs().sum()),0.0)              # alive rows get no aux grad

    def test_sae_fit_dictionary_and_zero_strength_reconstruction(self):
        torch.manual_seed(4);x=torch.randn(80,12);xn,center,scale=self.normalize_fit(x);sae=self.SAE(12,24,top_k=4)
        opt=torch.optim.Adam(sae.parameters(),lr=1e-2)
        for _ in range(3):
            opt.zero_grad();res=sae(xn);res['loss'].backward();opt.step()
        z=sae.encode(xn[:3]);recon=sae.decode(z)
        stepped=self.intervene(sae,x[:3],[1],'amplify',0.0,normalization_center=center,normalization_scale=scale)
        self.assertTrue(torch.allclose(stepped,x[:3],atol=1e-6))
        self.assertTrue(torch.isfinite(recon).all())

    def test_intervention_accepts_bf16_activations_with_float32_sae(self):
        # Minitaur runs in bf16 while SAE checkpoints are float32.
        torch.manual_seed(5);x=torch.randn(4,12);_,center,scale=self.normalize_fit(x);sae=self.SAE(12,24,top_k=4)
        xb=x.to(torch.bfloat16)
        self.assertEqual(next(sae.parameters()).device,xb.device)
        self.assertEqual(next(sae.parameters()).dtype,torch.float32)
        zero=self.intervene(sae,xb,[1],'amplify',0.0,normalization_center=center,normalization_scale=scale)
        self.assertEqual(zero.dtype,torch.bfloat16);self.assertTrue(torch.equal(zero,xb))
        ablated=self.intervene(sae,xb,list(range(24)),'ablate',1.0,normalization_center=center,normalization_scale=scale)
        self.assertEqual(ablated.dtype,torch.bfloat16);self.assertEqual(ablated.shape,xb.shape)
        self.assertTrue(torch.isfinite(ablated.float()).all());self.assertFalse(torch.equal(ablated,xb))
        recon=self.intervene(sae,xb,[1],'reconstruction_only',normalization_center=center,normalization_scale=scale)
        self.assertEqual(recon.dtype,torch.bfloat16)

class StatisticalAndManifestTests(unittest.TestCase):
    def test_activation_extraction_defaults_to_local_model_files(self):
        spec=importlib.util.spec_from_file_location('extract_activations_policy',ROOT/'scripts/extract_activations.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        parser=module.argparse.ArgumentParser();module.add_local_model_loading_options(parser)
        self.assertTrue(parser.parse_args([]).local_files_only)
        self.assertFalse(parser.parse_args(['--allow-network-model-download']).local_files_only)

    def test_gpu_pair_validation_supports_only_disjoint_supported_layouts(self):
        from centaur_pipeline.gpu_config import parse_gpu_ids,validate_gpu_configuration
        self.assertEqual(validate_gpu_configuration([0,1],'single',4),[(0,),(1,)])
        self.assertEqual(validate_gpu_configuration([0,1],'two-gpu',4),[(0,1)])
        self.assertEqual(validate_gpu_configuration([0,1,2,3],'two-gpu',4),[(0,1),(2,3)])
        for ids,mode in (([0,0],'single'),([0,1,2],'two-gpu'),([0,1,2,3,4,5],'two-gpu')):
            with self.assertRaises(ValueError):validate_gpu_configuration(ids,mode,8)
        with self.assertRaises(ValueError):parse_gpu_ids('0 x')
        with self.assertRaises(ValueError):validate_gpu_configuration([0,4],'single',4)

    def test_cognitive_parameter_recovery_and_expected_likelihood(self):
        result=recover_parameters(n=2500,seed=23)
        self.assertTrue(result['fit']['success'])
        self.assertLess(abs(result['fit']['alpha_information_bonus']-result['true']['alpha']),1.5)
        self.assertLess(abs(result['fit']['sigma_decision_noise_scale']-result['true']['sigma']),2.5)
        self.assertLess(abs(result['fit']['first_label_bias']-result['true']['first_label_bias']),1.5)
        p=choice_probability(np.array([0,0]),np.array([1,-1]),2,0,1)
        self.assertGreater(p[0],p[1])
    def test_manifest_mismatch_refuses_resume(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'run.json';m=make_run_manifest({'dtype':'bf16','seed':42},{'data':'abc'});write_or_validate_manifest(path,m)
            write_or_validate_manifest(path,m)
            with self.assertRaises(ValueError):write_or_validate_manifest(path,make_run_manifest({'dtype':'fp16','seed':42},{'data':'abc'}))
    def test_pipeline_run_lock_refuses_changed_config_and_unmanifested_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';path=root/'role_b_pipeline.manifest.json'
            write_or_validate_run_lock(path,{'prefill':'chunked','revision':'r1'},{'contexts':'abc'})
            write_or_validate_run_lock(path,{'prefill':'chunked','revision':'r1'},{'contexts':'abc'})
            with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                write_or_validate_run_lock(path,{'prefill':'full','revision':'r1'},{'contexts':'abc'})
            legacy=Path(d)/'legacy';legacy.mkdir();(legacy/'layer_selection.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'no manifest'):
                write_or_validate_run_lock(legacy/'role_b_pipeline.manifest.json',{}, {})
    def test_participant_bootstrap_and_fdr_are_bounded(self):
        from centaur_pipeline.behavior import bootstrap_mean_ci
        r=bootstrap_mean_ci([0.1,0.2,0.3,0.4],['a','a','b','b'],n_boot=100,seed=2)
        self.assertLessEqual(r['ci_low'],r['mean']);self.assertGreaterEqual(r['ci_high'],r['mean'])
        q=benjamini_hochberg([.001,.02,.5]);self.assertTrue(np.all((q>=0)&(q<=1)))
    def _c06_meta(self,n_groups=16,per=6,seed=0):
        import pandas as pd
        rng=np.random.default_rng(seed);rows=[]
        for split,prefix in (('Feature Discovery','d'),('Feature Validation','v')):
            for gi in range(n_groups):
                for h in (1,6):
                    for cond in ('Unequal Information','Equal Information'):
                        for _ in range(per):
                            rows.append({'split':split,'participant_group_id':f'{prefix}{gi}','horizon':h,'information_condition':cond,
                              'experiment_id':'e1','prompt_token_length':float(rng.integers(500,900)),
                              'reward_mean_difference':float(rng.normal()),'arm_a_original_label':'F','arm_b_original_label':'J',
                              'more_informative_arm':(str(rng.choice(['F','J'])) if cond=='Unequal Information' else '')})
        return pd.DataFrame(rows),rng
    def test_discovery_rejects_bad_inputs(self):
        from centaur_pipeline.discovery import discover_feature_associations
        meta,rng=self._c06_meta(n_groups=3,per=2);n=len(meta)
        meta['more_informative_arm_choice_probability']=rng.normal(size=n)
        with self.assertRaisesRegex(ValueError,'Missing outcome columns'):      # C-04
            discover_feature_associations(np.ones((n,1)),meta)
        meta['lower_observed_mean_arm_choice_probability']=rng.normal(size=n)
        with self.assertRaisesRegex(ValueError,'participant_group_id'):         # 그룹 없이 행 단위 검정 금지
            discover_feature_associations(np.ones((n,1)),meta.drop(columns='participant_group_id'))
        with self.assertRaises(TypeError):                                       # 예전 tuple 형식 금지
            discover_feature_associations(np.ones((n,1)),meta,outcomes=('more_informative_arm_choice_probability',))
        meta.loc[0,'split']='Final Steering Evaluation'
        with self.assertRaises(ValueError):discover_feature_associations(np.ones((n,1)),meta)
    def test_add_delta_r_signs(self):
        import pandas as pd
        from centaur_pipeline.discovery import add_delta_r
        m=add_delta_r(pd.DataFrame({'reward_mean_difference':[2.,2.,-3.],'more_informative_arm':['F','J',''],
                                    'arm_a_original_label':['F','F','F']}))
        np.testing.assert_allclose(m['directed_delta_r'].to_numpy(),[2.,-2.,np.nan])   # 덜 본 arm − 많이 본 arm
        np.testing.assert_allclose(m['random_delta_r'].to_numpy(),[-2.,-2.,-3.])       # −|rmd|
    def test_discovery_c06_horizon_split_bh_difference_and_validation(self):
        from centaur_pipeline.discovery import discover_feature_associations
        meta,rng=self._c06_meta();n=len(meta)
        f=rng.normal(size=(n,5));h6=(meta['horizon']==6).to_numpy();h1=~h6
        disc=(meta['split']=='Feature Discovery').to_numpy();unequal=(meta['information_condition']=='Unequal Information').to_numpy()
        y=(.8*f[:,0]*h6                                  # f0: H6에서만 → 후보, validation 통과
           +.8*f[:,1]                                    # f1: 두 horizon 모두 → BH는 통과, 차이 조건에서 탈락
           +.8*f[:,2]*np.where(disc,h6,h1)               # f2: validation에서 H1로 뒤집힘 → validation 탈락
           +rng.normal(scale=.5,size=n))                 # f3, f4: 잡음
        meta['more_informative_arm_choice_probability']=np.where(unequal,y,np.nan)
        meta['lower_observed_mean_arm_choice_probability']=rng.normal(size=n)
        out=discover_feature_associations(f,meta,n_boot=200)
        self.assertEqual(len(out),5*2);self.assertEqual({r['outcome'] for r in out},{'directed','random'})  # horizon은 outcome 아님
        d={r['feature_id']:r for r in out if r['outcome']=='directed'}
        self.assertTrue(d[0]['discovery_candidate']);self.assertGreater(d[0]['discovery_delta_ci_low'],0)
        self.assertTrue(d[0]['validation_passed'])
        self.assertTrue(d[1]['discovery_bh_passed']);self.assertFalse(d[1]['discovery_candidate'])
        self.assertNotIn('validation_r_h6',d[1])                                   # 후보 아니면 validation 계산 안 함
        self.assertTrue(d[2]['discovery_candidate']);self.assertFalse(d[2]['validation_passed'])
        for k in (3,4):self.assertFalse(d[k]['discovery_bh_passed']);self.assertNotIn('discovery_delta_ci_low',d[k])
        self.assertEqual(d[0]['discovery_n_h6'],16*6);self.assertEqual(d[0]['discovery_groups_h6'],16)   # [1,3]·H6·discovery 행만
        rnd=next(r for r in out if r['outcome']=='random')
        self.assertEqual(rnd['discovery_n_h6'],16*6)
    def test_cluster_robust_p_accounts_for_within_group_correlation(self):
        from scipy.stats import pearsonr
        from centaur_pipeline.discovery import _cluster_robust_corr
        rng=np.random.default_rng(1);G,per=12,40;g=np.repeat(np.arange(G),per)
        shared=rng.normal(size=G)
        x=shared[g]+rng.normal(scale=.3,size=G*per)
        y=.3*shared[g]+rng.normal(size=G)[g]+rng.normal(size=G*per)
        r,p,n_groups=_cluster_robust_corr((x-x.mean())[:,None],y-y.mean(),g.astype(str))
        self.assertEqual(n_groups,G)
        self.assertAlmostEqual(float(r[0]),float(pearsonr(x,y).statistic),places=10)
        self.assertGreater(float(p[0]),float(pearsonr(x,y).pvalue)*100)
        with self.assertRaises(ValueError):_cluster_robust_corr(x[:,None],y,np.array(['a']*len(y)))
    def test_holm_adjustment(self):
        from centaur_pipeline.discovery import holm
        np.testing.assert_allclose(holm([.01,.04,.03,.005]),[.03,.06,.06,.02])
        self.assertEqual(len(holm([])),0)
    def test_paired_behavior_summary_requires_final_split_and_keeps_proxy_note(self):
        from centaur_pipeline.behavior import summarize_paired_rows
        row={'split':'Final Steering Evaluation','participant_group_id':'p1','human_choice':'A',
          'arm_a_original_label':'A','arm_b_original_label':'B','baseline_probability':.4,
          'intervention_probability':.6,'horizon':6,'information_condition':'Equal Information','experiment_id':'exp1',
          'baseline_more_informative_probability':None,'more_informative_probability':None,
          'baseline_lower_mean_probability':.7,'lower_mean_probability':.8}
        result=summarize_paired_rows([row],n_boot=50,seed=2)
        self.assertEqual(result['n_contexts'],1)
        self.assertAlmostEqual(result['outcomes']['arm_a_probability']['paired_delta']['mean'],.2)
        self.assertIn('behavioral proxy',result['lower_observed_mean_probability_proxy_note'])
        row['split']='Feature Discovery'
        with self.assertRaises(ValueError):summarize_paired_rows([row],n_boot=20)
    def test_internal_sae_partition_keeps_participant_groups(self):
        import pandas as pd
        from centaur_pipeline.data_split import grouped_train_validation_indices
        meta=pd.DataFrame({'participant_group_id':[f'g{i}' for i in range(12) for _ in range(3)],
          'split':['SAE Training']*36,
          'full_prefix_prompt':[f'full-{i}' for i in range(36)],
          'game_local_prompt':[f'local-{i}' for i in range(36)],
          'game_local_with_instructions_prompt':[f'instructions-{i}' for i in range(36)]})
        tr,va=grouped_train_validation_indices(meta,.25,42)
        tr2,va2=grouped_train_validation_indices(meta,.25,42)
        self.assertEqual(va.tolist(),va2.tolist());self.assertEqual(tr.tolist(),tr2.tolist())
        self.assertFalse(set(meta.iloc[tr].participant_group_id)&set(meta.iloc[va].participant_group_id))
        with self.assertRaises(ValueError):grouped_train_validation_indices(meta.assign(split='Feature Validation'),.25,42)
    def test_feature_metadata_join_is_keyed_and_excludes_final_split(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            def write(name,rows):
                cols=list(rows[0]);
                with (d/name).open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
            write('activation.csv',[{'unique_prompt_id':'d1','participant_group_id':'g1','split':'Feature Discovery','experiment_id':'e1','horizon':'1','information_condition':'Unequal Information'},
              {'unique_prompt_id':'v1','participant_group_id':'g2','split':'Feature Validation','experiment_id':'e2','horizon':'6','information_condition':'Equal Information'},
              {'unique_prompt_id':'f1','participant_group_id':'g3','split':'Final Steering Evaluation','experiment_id':'e3','horizon':'6','information_condition':'Equal Information'}])
            write('contexts.csv',[{'unique_prompt_id':u,'participant_group_id':g,'split':s,'target_human_choice':'A','arm_a_original_label':'A','arm_b_original_label':'B',
              'reward_mean_difference':'1','information_difference':'-2','more_informative_arm':'A','lower_observed_mean_arm':'B','is_psych101_test':'False','is_psych101':'False','is_exact_test_provenance_transcript':'False'}
              for u,g,s in [('d1','g1','Feature Discovery'),('v1','g2','Feature Validation'),('f1','g3','Final Steering Evaluation')]])
            write('baseline.csv',[{'unique_prompt_id':u,'prompt_variant':'full_prefix','inference_status':'ok','split':s,'prompt_token_length':'10',
              'more_informative_arm_branch_probability':'.7','lower_observed_mean_arm_branch_probability':'.4','arm_a_branch_probability_restricted':'.6','arm_a_sequence_choice_probability':'.55'}
              for u,s in [('d1','Feature Discovery'),('v1','Feature Validation'),('f1','Final Steering Evaluation')]])
            output=d/'metadata_out.csv';script=ROOT/'scripts/build_feature_metadata.py'
            result=subprocess.run([sys.executable,str(script),'--activation-metadata',str(d/'activation.csv'),'--contexts',str(d/'contexts.csv'),
              '--baseline',str(d/'baseline.csv'),'--output',str(output)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            with output.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
            self.assertEqual({r['unique_prompt_id'] for r in rows},{'d1','v1'})
            self.assertEqual(rows[0]['more_informative_arm_choice_probability'],'.7')
            self.assertNotIn('full_prefix_prompt',rows[0])
    def test_result_shards_merge_only_when_run_fingerprints_match(self):
        from result_storage import RESULT_FIELDS
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);paths=[];mans=[]
            base={'experiment_fingerprint':'same','config_fingerprint':'x'}
            for j in range(2):
                p=d/f'shard{j}.csv';paths.append(p)
                with p.open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=RESULT_FIELDS);w.writeheader();r={k:'' for k in RESULT_FIELDS};r.update(unique_prompt_id=f'id{j}',prompt_variant='full_prefix',inference_status='ok');w.writerow(r)
                m=p.with_suffix(p.suffix+'.manifest.json');m.write_text(json.dumps(base));mans.append(m)
            out=d/'merged.csv';res=merge_result_shards(paths,out,mans);self.assertEqual(res['row_count'],2)
            with paths[1].open('a') as f:pass
    def test_merged_baseline_manifest_is_steering_compatible_and_non_overwriting(self):
        from centaur_pipeline.provenance import file_sha256,fingerprint
        from result_storage import RESULT_FIELDS
        spec=importlib.util.spec_from_file_location('test_steering_runner_for_merge',ROOT/'tests/test_steering_runner.py')
        steering_tests=importlib.util.module_from_spec(spec);spec.loader.exec_module(steering_tests)
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);contexts=d/'contexts.csv';contexts.write_text('unique_prompt_id,split\np1,Feature Validation\n')
            inputs={'contexts_csv_sha256':file_sha256(contexts),'filtered_ids_and_split_sha256':'split-hash'}
            paths=[];manifests=[];source_fingerprints=[]
            common={'model_id':'model','model_revision':'rev','dtype':'bfloat16','device':'cuda',
                'model_sharding':'two-gpu','prefill_mode':'chunked','prefill_chunk_size':128,
                'model_device_map':{'model.embed_tokens':'0'},'num_shards':2}
            for shard in range(2):
                config={**common,'shard_index':shard}
                manifest=make_run_manifest(config,inputs,run_id=f'run{shard}')
                manifest['experiment_fingerprint']=fingerprint({'config':common,'input_fingerprints':inputs})
                source_fingerprints.append(manifest['config_fingerprint'])
                path=d/f'shard{shard}.csv';paths.append(path)
                with path.open('w',newline='',encoding='utf-8') as f:
                    writer=csv.DictWriter(f,fieldnames=RESULT_FIELDS);writer.writeheader()
                    row={key:'' for key in RESULT_FIELDS};row.update(unique_prompt_id=f'p{shard}',
                        prompt_variant='full_prefix',split='Feature Validation',model_id='model',
                        model_revision='rev',dtype='bfloat16',config_fingerprint=manifest['config_fingerprint'])
                    writer.writerow(row)
                m=path.with_suffix(path.suffix+'.manifest.json');m.write_text(json.dumps(manifest));manifests.append(m)
            output=d/'baseline.csv'
            merge_result_shards(paths,output,manifests)
            merged_manifest_path=output.with_suffix(output.suffix+'.manifest.json')
            merged=json.loads(merged_manifest_path.read_text())
            self.assertEqual(merged['merged_source_config_fingerprints'],source_fingerprints)
            runner=steering_tests.load_runner()
            verified,_=runner.validate_baseline_manifest(output,inputs['contexts_csv_sha256'],{
                'model_id':'model','model_revision':'rev','dtype':'bfloat16','device':'cuda',
                'model_sharding':'two-gpu','prefill_mode':'chunked','prefill_chunk_size':128,
                'model_device_map':{'model.embed_tokens':'0'}})
            self.assertEqual(verified['manifest_fingerprint'],merged['manifest_fingerprint'])
            tampered=dict(merged);tampered['merged_source_config_fingerprints']=['untrusted']
            merged_manifest_path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError,'Merged baseline shard provenance'):
                runner.validate_baseline_manifest(output,inputs['contexts_csv_sha256'],{})
            merged_manifest_path.write_text(json.dumps(merged))
            original=output.read_bytes()
            with self.assertRaises(FileExistsError):merge_result_shards(paths,output,manifests)
            self.assertEqual(output.read_bytes(),original)

class WilsonFitValidationTests(unittest.TestCase):
    def test_equal_information_group_reports_alpha_as_not_identifiable(self):
        rng=np.random.default_rng(3);x=rng.choice([-8,-4,4,8],60).astype(float);y=(x>0).astype(float)
        fit=fit_wilson_model(x,np.zeros(60),y)
        self.assertIsNone(fit['alpha_information_bonus']);self.assertFalse(fit['alpha_identifiable'])
        self.assertTrue(fit['first_label_bias_fitted']);self.assertIsNotNone(fit['first_label_bias'])
        off=fit_wilson_model(x,np.zeros(60),y,fit_first_label_bias=False)
        self.assertIsNone(off['first_label_bias']);self.assertFalse(off['first_label_bias_fitted'])
        self.assertGreater(fit['sigma_decision_noise_scale'],0)
    def test_non_finite_covariates_are_rejected_and_degenerate_design_is_reported(self):
        y=np.array([1.,0.,1.,0.])
        with self.assertRaisesRegex(ValueError,'mean_difference contains missing or non-finite values'):
            fit_wilson_model([1.,np.nan,2.,3.],[1.,-1.,1.,-1.],y)
        fit=fit_wilson_model([0.]*4,[0.]*4,y)
        self.assertEqual(fit['identifiability_mode'],'reduced_composite')
        self.assertIsNone(fit['first_label_bias']);self.assertIsNone(fit['sigma_decision_noise_scale'])
        self.assertIsNotNone(fit['composite_intercept_over_sigma'])
        fixed=fit_wilson_model([0.]*4,[0.]*4,y,fit_first_label_bias=False)
        self.assertEqual(fixed['fit_status'],'fixed_predictor')
        self.assertIsNone(fixed['alpha_information_bonus']);self.assertFalse(fixed['sigma_identifiable'])

    def test_information_bonus_requires_independent_covariate_variation(self):
        x=np.tile(np.array([-2.,-1.,1.,2.]),30);info=x.copy()
        y=(x>0).astype(float)
        fit=fit_wilson_model(x,info,y)
        self.assertFalse(fit['alpha_identifiable'])
        self.assertIsNone(fit['alpha_information_bonus'])
        self.assertTrue(fit['first_label_bias_identifiable'])
        degenerate=fit_wilson_model(np.full(12,2.),np.tile([-1.,1.],6),np.tile([0.,1.],6))
        self.assertEqual(degenerate['fit_status'],'reduced_composite')
        self.assertIsNone(degenerate['sigma_decision_noise_scale'])
        self.assertIsNotNone(degenerate['alpha_over_sigma'])
        anchored=fit_wilson_model(np.full(12,2.),np.tile([-1.,1.],6),np.tile([0.,1.],6),fit_first_label_bias=False)
        self.assertEqual(anchored['identifiability_mode'],'full_scale')
        self.assertTrue(anchored['sigma_identifiable'])
        with self.assertRaisesRegex(ValueError,'expected probabilities must align, be finite'):
            fit_wilson_model([1.,-1.,2.,3.],[1.,-1.,1.,-1.],[1.,0.,1.,0.],expected_probabilities=[.5,np.nan,.5,.5])

    def run_fit_script(self,rows,*extra,prompt_overrides=None):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);src=d/'rows.csv';out=d/'fit.json'
            contexts=d/'contexts.csv';label_report=d/'label-order.json'
            rows=[{**r,'split':r.get('split','SAE Training')} for r in rows]
            context_rows=[]
            for r in rows:
                label_a=r.get('arm_a_original_label','A');label_b=r.get('arm_b_original_label','B')
                context_rows.append({'unique_prompt_id':r.get('unique_prompt_id'),
                    'split':r.get('split','SAE Training'),
                    'full_prefix_prompt':(prompt_overrides or {}).get(r.get('unique_prompt_id'),
                        f'The arms are labeled {label_a} and {label_b}.\nGame 1. There are 1 trials in this game.\nYou press') ,
                    'arm_a_original_label':label_a,'arm_b_original_label':label_b})
            with src.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            with contexts.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(context_rows[0]));w.writeheader();w.writerows(context_rows)
            from scripts.validate_arm_label_order import validate_contexts
            report=validate_contexts(contexts,'SAE Training');report['report_fingerprint']=fingerprint(report)
            label_report.write_text(json.dumps(report))
            args=[sys.executable,str(ROOT/'scripts/fit_wilson_model.py'),'--input',str(src),'--output',str(out),
                  '--contexts',str(contexts),'--label-order-report',str(label_report),'--split','SAE Training',*extra]
            res=subprocess.run(args,capture_output=True,text=True)
            return res,(json.loads(out.read_text()) if out.exists() else None)
    def synthetic_rows(self):
        rng=np.random.default_rng(11);rows=[]
        for i in range(400):
            cond='[1,3]' if i%2 else '[2,2]';dr=float(rng.choice([-8,-4,4,8]));di=float(rng.choice([-2,2])) if cond=='[1,3]' else 0.0
            p=1/(1+math.exp(-(dr-3*(di/2))/5));choice='A' if rng.random()<p else 'B'
            rows.append({'unique_prompt_id':f'p{i}','participant_group_id':'g1','horizon':'6','information_condition':cond,
                         'reward_mean_difference':str(dr),'information_difference':str(di),'target_human_choice':choice,
                         'arm_a_original_label':'A','arm_b_original_label':'B','arm_a_branch_probability_restricted':str(round(p,4))})
        return rows
    def test_fit_script_reports_equal_information_alpha_as_null(self):
        res,data=self.run_fit_script(self.synthetic_rows())
        self.assertEqual(res.returncode,0,res.stderr)
        by_cond={f['group_key']['information_condition']:f for f in data['fits']}
        self.assertIsNone(by_cond['[2,2]']['fit']['alpha_information_bonus'])
        # True bonus is +3 toward the arm with fewer samples; guards the n_A-n_B sign conversion.
        self.assertGreater(by_cond['[1,3]']['fit']['alpha_information_bonus'],0)
        # Default B = bias toward arm A (first-named label); no bias was simulated.
        self.assertEqual(data['bias_term'],'first_label');self.assertLess(abs(by_cond['[1,3]']['fit']['first_label_bias']),1.5)
        res,data=self.run_fit_script(self.synthetic_rows(),'--target','expected')
        self.assertEqual(res.returncode,0,res.stderr)
        res,data=self.run_fit_script(self.synthetic_rows(),'--bias-term','none')
        self.assertIsNone(data['fits'][0]['fit']['first_label_bias']);self.assertIn('not fitted',data['fits'][0]['notes'][-1])
        res,data=self.run_fit_script(self.synthetic_rows(),'--bias-term','side_column')
        self.assertNotEqual(res.returncode,0)          # the side option was removed: transcripts have no side position
    def test_first_label_bias_is_recovered(self):
        rng=np.random.default_rng(5);rows=[]
        for i in range(1500):
            dr=float(rng.choice([-8,-4,4,8]));di=float(rng.choice([-2,2]))
            p=1/(1+math.exp(-(dr-3*(di/2)+4)/5))          # +4 points toward arm A
            rows.append({'unique_prompt_id':f'p{i}','participant_group_id':'g1','horizon':'6','information_condition':'[1,3]',
                         'reward_mean_difference':str(dr),'information_difference':str(di),'target_human_choice':'A' if rng.random()<p else 'B',
                         'arm_a_original_label':'A','arm_b_original_label':'B'})
        res,data=self.run_fit_script(rows)
        self.assertEqual(res.returncode,0,res.stderr)
        self.assertTrue(2<data['fits'][0]['fit']['first_label_bias']<6)
    def test_first_label_bias_requires_matching_structural_prompt_order(self):
        rows=self.synthetic_rows()[:8]
        res,data=self.run_fit_script(rows,prompt_overrides={
            'p0':'The arms are labeled B and A.\nGame 1. Choose.'})
        self.assertNotEqual(res.returncode,0)
        self.assertIn('Label-order report',res.stderr)
        self.assertIsNone(data)
    def test_non_ab_arm_labels_are_supported_when_prompt_order_matches(self):
        rows=self.synthetic_rows()[:24]
        for row in rows:
            row['arm_a_original_label']='F';row['arm_b_original_label']='J'
            row['target_human_choice']='F' if row['target_human_choice']=='A' else 'J'
        res,data=self.run_fit_script(rows)
        self.assertEqual(res.returncode,0,res.stderr)
        self.assertEqual(data['label_order_validation']['status'],'PASS')
        self.assertEqual(data['label_order_validation']['fit_rows_checked'],len(rows))
    def test_optimizer_failure_is_distinct_from_unidentifiability(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        failed=SimpleNamespace(success=False,x=np.array([0.,0.,0.]),fun=4.0,message='synthetic failure')
        with patch('centaur_pipeline.cognitive.minimize',return_value=failed):
            result=fit_wilson_model([-2.,-1.,1.,2.],[-1.,1.,-1.,1.],[0.,1.,0.,1.])
        self.assertEqual(result['fit_status'],'optimizer_failed')
        self.assertFalse(result['optimizer_success'])
        self.assertTrue(result['alpha_identifiable'])
    def test_fit_script_rejects_missing_columns_and_values(self):
        rows=self.synthetic_rows()
        res,data=self.run_fit_script([{k:v for k,v in r.items() if k!='reward_mean_difference'} for r in rows])
        self.assertNotEqual(res.returncode,0);self.assertIn('missing required columns',res.stderr);self.assertIsNone(data)
        rows[5]['information_difference']='';rows[7]['reward_mean_difference']='nan'
        res,data=self.run_fit_script(rows)
        self.assertNotEqual(res.returncode,0);self.assertIn('2 invalid value',res.stderr);self.assertIsNone(data)
        rows=self.synthetic_rows();rows[0]['target_human_choice']='Z'
        res,data=self.run_fit_script(rows)
        self.assertNotEqual(res.returncode,0);self.assertIn('neither arm label',res.stderr)

if __name__=='__main__':unittest.main(verbosity=2)
