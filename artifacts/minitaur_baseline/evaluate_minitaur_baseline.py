#!/usr/bin/env python3
"""Frozen Minitaur choice scoring with KV-cache reuse and resumable CSV output.

Choice probabilities are research-defined here: (A) restricted softmax at the first
diverging candidate token and (B) normalized conditional sequence log probabilities.
The official Centaur evaluation script uses completion-only language-model loss; it
does not define this two-choice probability calculation.
"""
from __future__ import annotations
import argparse,csv,json,math,os,resource,sys,time,traceback,uuid
from datetime import datetime,timezone
from pathlib import Path
import torch
from choice_probability import first_divergence,sequence_choice_probabilities,restricted_softmax
from result_storage import RESULT_FIELDS,ResultSink,append_failure
from model_sharding import (
    build_two_gpu_device_map,
    validate_two_gpu_environment,
    model_input_device,
    model_output_device,
    reset_gpu_memory_stats,
    gpu_memory_report,
)
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT/'src'))
from centaur_pipeline.provenance import file_sha256,fingerprint,git_sha,make_run_manifest,write_or_validate_manifest

MODEL_ID='marcelbinz/Llama-3.1-Minitaur-8B'
REVISION='7e784a8933931f4e8a6954aa0d8dae5f5b0b764d'
VARIANTS={'full_prefix':'full_prefix_prompt','game_local':'game_local_prompt',
          'game_local_with_instructions':'game_local_with_instructions_prompt'}

class ContextFailure(RuntimeError): pass
class BoundaryMismatch(ContextFailure): pass
class ContextTooLong(ContextFailure): pass

def iter_selected_rows(path, split=None, experiments=None, shard_index=0, num_shards=1, limit=0):
    """Stream selected context rows so the 40k full-prefix dataset isn't held in RAM."""
    import hashlib
    experiments=set(experiments or [])
    yielded=0
    with Path(path).open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            if split and row.get('split')!=split:continue
            if experiments and row.get('experiment_id') not in experiments:continue
            if int.from_bytes(hashlib.sha256(row['unique_prompt_id'].encode()).digest()[:8],'big')%num_shards!=shard_index:continue
            yield row
            yielded+=1
            if limit and yielded>=limit:break

def _peak_rss_bytes():
    v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v if sys.platform=='darwin' else v*1024)

def _gpu_memory_bytes():
    return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None

def _token_ids(tokenizer,text):
    return tokenizer(text,add_special_tokens=False).input_ids

def validate_candidate_boundary(tokenizer,prompt,continuation):
    pids=tokenizer(prompt,add_special_tokens=True).input_ids
    cids=_token_ids(tokenizer,continuation)
    joined=tokenizer(prompt+continuation,add_special_tokens=True).input_ids
    if joined != pids+cids:
        raise BoundaryMismatch(f"joined tokenization differs from prefix+candidate; prompt={len(pids)} candidate={len(cids)} joined={len(joined)}")
    return pids,cids

def _legacy_cache(past):
    # Transformers 4.43.3 returns immutable legacy tuples. Convert Cache objects to
    # legacy tuples so two candidate branches can reuse the common prefix without mutation.
    if isinstance(past,tuple): return past
    if hasattr(past,'to_legacy_cache'): return past.to_legacy_cache()
    raise RuntimeError(f"Unsupported mutable KV cache type: {type(past).__name__}")

@torch.inference_mode()
def _forward_hidden_last(model,input_ids,past_key_values=None,attention_mask=None,position_ids=None):
    """Run a causal block and retain only the last hidden vector plus its cache."""
    kwargs={'input_ids':input_ids,'past_key_values':past_key_values,'use_cache':True,'return_dict':True}
    if attention_mask is not None:kwargs['attention_mask']=attention_mask
    if position_ids is not None:kwargs['position_ids']=position_ids
    out=model.model(**kwargs)
    past=_legacy_cache(out.past_key_values)
    final_hidden=out.last_hidden_state[:,-1,:]
    del out
    return final_hidden,past

@torch.inference_mode()
def _forward_last(model,input_ids,past_key_values=None,attention_mask=None,position_ids=None):
    """One causal step, materializing vocabulary logits only at the final position."""
    final_hidden,past=_forward_hidden_last(model,input_ids,past_key_values,attention_mask,position_ids)
    logits=model.lm_head(final_hidden.to(model.lm_head.weight.device)).squeeze(0).float()
    del final_hidden
    return logits,past

@torch.inference_mode()
def _prefill_prompt(model,prefix,device,prefill_mode='full',prefill_chunk_size=512):
    """Prefill a prompt; chunked mode limits transient hidden/attention memory.

    Each chunk receives the complete all-ones key mask through its final absolute
    position and explicit absolute position IDs. KV entries are retained across
    chunks. Only the final chunk's last hidden vector is projected to vocabulary
    logits; no chunk materializes a [chunk, vocab] logits tensor.
    """
    if prefill_mode=='full':
        return _forward_last(model,prefix,None)
    if prefill_mode!='chunked':raise ValueError("prefill_mode must be 'full' or 'chunked'")
    if prefill_chunk_size<1:raise ValueError('prefill_chunk_size must be at least 1')
    sequence_length=prefix.shape[1];past=None;logits=None
    for start in range(0,sequence_length,prefill_chunk_size):
        end=min(start+prefill_chunk_size,sequence_length)
        chunk_ids=prefix[:,start:end]
        positions=torch.arange(start,end,dtype=torch.long,device=device).unsqueeze(0)
        # There is no padding in an individual context. The mask spans all keys
        # seen so far, including the tokenizer-inserted BOS and prior chunks.
        attention_mask=torch.ones((1,end),dtype=torch.long,device=device)
        final_hidden,past=_forward_hidden_last(model,chunk_ids,past,attention_mask,positions)
        if end==sequence_length:
            logits=model.lm_head(final_hidden.to(model.lm_head.weight.device)).squeeze(0).float()
        del final_hidden,chunk_ids,positions,attention_mask
    if logits is None:raise RuntimeError('Prompt prefill produced no logits')
    return logits,past

@torch.inference_mode()
def score_choice_pair(model,tokenizer,prompt,candidate_a,candidate_b,device,max_input_tokens,
                      prefill_mode='full',prefill_chunk_size=512):
    """Shared prompt prefill + shared candidate prefix + separate cached suffixes.

    ``full`` preserves the original one-call prefill. ``chunked`` uses the same
    token sequence and untruncated KV cache while reducing prefill activation
    peaks. The probability definitions and candidate scoring are unchanged.
    """
    pids,ids_a=validate_candidate_boundary(tokenizer,prompt,candidate_a)
    pids_b,ids_b=validate_candidate_boundary(tokenizer,prompt,candidate_b)
    if pids!=pids_b: raise BoundaryMismatch('prefix token IDs differed across candidates')
    effective=max_input_tokens or getattr(model.config,'max_position_embeddings',None)
    needed=len(pids)+max(len(ids_a),len(ids_b))
    if effective and needed>effective: raise ContextTooLong(f"context plus continuation {needed} exceeds model limit {effective}; no truncation applied")
    prefix=torch.tensor([pids],dtype=torch.long,device=device)
    logits,past=_prefill_prompt(model,prefix,device,prefill_mode,prefill_chunk_size)
    prefill_forward_count=(math.ceil(len(pids)/prefill_chunk_size)
        if prefill_mode=='chunked' else 1)
    k=first_divergence(ids_a,ids_b)
    if k>=len(ids_a) or k>=len(ids_b): raise ContextFailure('candidate strings have no distinct branch token')
    sequence_logprob_a=logits.new_zeros(()); sequence_logprob_b=logits.new_zeros(())
    # Score the shared continuation prefix once and advance the common KV cache.
    for token_id in ids_a[:k]:
        lp=torch.log_softmax(logits,dim=-1)[token_id]
        sequence_logprob_a=sequence_logprob_a+lp; sequence_logprob_b=sequence_logprob_b+lp
        step=torch.tensor([[token_id]],dtype=torch.long,device=device)
        logits,past=_forward_last(model,step,past)
    token_a,token_b=ids_a[k],ids_b[k]
    branch_log_probs=torch.log_softmax(logits,dim=-1)
    branch_logit_a=logits[token_a]; branch_logit_b=logits[token_b]
    branch_prob_a,branch_prob_b=restricted_softmax(float(branch_logit_a.item()),float(branch_logit_b.item()))
    vocab_mass=float(torch.exp(branch_log_probs[token_a])+torch.exp(branch_log_probs[token_b]))
    sequence_logprob_a=sequence_logprob_a+branch_log_probs[token_a]
    sequence_logprob_b=sequence_logprob_b+branch_log_probs[token_b]

    def suffix_logprob(branch_id,remaining):
        total=logits.new_zeros(())
        if not remaining: return total
        first=torch.tensor([[branch_id]],dtype=torch.long,device=device)
        next_logits,branch_past=_forward_last(model,first,past)
        for j,token_id in enumerate(remaining):
            total=total+torch.log_softmax(next_logits,dim=-1)[token_id]
            if j+1<len(remaining):
                prev=torch.tensor([[token_id]],dtype=torch.long,device=device)
                next_logits,branch_past=_forward_last(model,prev,branch_past)
        return total
    sequence_logprob_a=sequence_logprob_a+suffix_logprob(token_a,ids_a[k+1:])
    sequence_logprob_b=sequence_logprob_b+suffix_logprob(token_b,ids_b[k+1:])
    seq_prob_a,seq_prob_b=sequence_choice_probabilities(float(sequence_logprob_a.item()),float(sequence_logprob_b.item()))
    return {'prompt_token_length':len(pids),'candidate_ids_a':ids_a,'candidate_ids_b':ids_b,'branch_index':k,
      'branch_token_a':token_a,'branch_token_b':token_b,'branch_token_count_a':len(ids_a),'branch_token_count_b':len(ids_b),
      'branch_logit_a':float(branch_logit_a.item()),'branch_logit_b':float(branch_logit_b.item()),
      'branch_probability_a':branch_prob_a,'branch_probability_b':branch_prob_b,'branch_vocabulary_mass':vocab_mass,
      'sequence_logprob_a':float(sequence_logprob_a.item()),'sequence_logprob_b':float(sequence_logprob_b.item()),
      'sequence_probability_a':seq_prob_a,'sequence_probability_b':seq_prob_b,
      'boundary_status':'stable_exact_concatenation','max_input_tokens':effective,
      'prefill_mode':prefill_mode,'prefill_chunk_size':prefill_chunk_size if prefill_mode=='chunked' else None,
      'prefill_forward_count':prefill_forward_count}

def _load_model(model_id,revision,device,dtype,local_files_only,attn,
                model_sharding='single'):
    try:
        from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig
    except ImportError as e:
        raise RuntimeError('Transformers is required for actual model loading; synthetic evaluator tests use a tiny PyTorch fixture.') from e
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision,use_fast=True,local_files_only=local_files_only)
    load_kwargs = dict(
        revision=revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
        attn_implementation=attn,
    )

    if model_sharding == 'two-gpu':
        validate_two_gpu_environment(dtype)

        config = AutoConfig.from_pretrained(
            model_id,
            revision=revision,
            local_files_only=local_files_only,
        )

        if config.model_type != 'llama':
            raise RuntimeError(
                'Two-GPU placement currently supports Llama models only.'
            )

        load_kwargs['device_map'] = build_two_gpu_device_map(
            config.num_hidden_layers
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_id, **load_kwargs
        )

    elif model_sharding == 'single':
        model = AutoModelForCausalLM.from_pretrained(
            model_id, **load_kwargs
        )
        model.to(device)

    else:
        raise ValueError(f'Unsupported sharding mode: {model_sharding}')

    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model,tok

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--contexts',type=Path,default=Path(__file__).with_name('pilot_contexts_v2.csv'))
    ap.add_argument('--output',type=Path,default=Path(__file__).with_name('baseline_pilot_results_v2.csv'))
    ap.add_argument('--model-id',default=MODEL_ID);ap.add_argument('--revision',default=REVISION)
    ap.add_argument('--device',default='cuda');ap.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16')
    ap.add_argument('--attn-implementation',default='sdpa');ap.add_argument('--variants',default=','.join(VARIANTS))
    ap.add_argument('--limit',type=int,default=0);ap.add_argument('--local-files-only',action='store_true');ap.add_argument('--load-only',action='store_true')
    ap.add_argument('--load-report',type=Path,default=None,help='Optional new path for the --load-only JSON report')
    ap.add_argument('--split',default=None,help='Optional exact dataset split filter')
    ap.add_argument('--experiment',action='append',default=[],help='Experiment ID filter; may be repeated')
    ap.add_argument('--shard-index',type=int,default=0);ap.add_argument('--num-shards',type=int,default=1)
    ap.add_argument('--chunk-size',type=int,default=16,help='Progress checkpoint/log interval; each result is already fsynced')
    ap.add_argument('--prefill-mode',choices=['full','chunked'],default='full',
      help='Prompt prefill implementation; full preserves the original path, chunked bounds transient prefill activations.')
    ap.add_argument('--prefill-chunk-size',type=int,default=512,
      help='Prompt tokens per chunk when --prefill-mode=chunked (default: 512).')
    ap.add_argument(
        '--model-sharding',
        choices=['single', 'two-gpu'],
        default='single',
        help='Model placement across one or two CUDA devices.'
    )
    a=ap.parse_args();device=a.device

    if a.model_sharding == 'two-gpu' and device != 'cuda':
        raise ValueError(
            'Two-GPU mode requires --device cuda.'
        )
    if a.prefill_chunk_size<1:raise ValueError('--prefill-chunk-size must be at least 1')
    if a.num_shards<1 or not 0<=a.shard_index<a.num_shards:raise ValueError('Require 0 <= shard-index < num-shards')
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but torch.cuda.is_available() is false; no model download attempted.')
    if device=='cuda' and not torch.cuda.is_bf16_supported() and a.dtype=='bfloat16':raise RuntimeError('CUDA device does not report BF16 support; explicitly choose --dtype float16 if approved for this run.')
    dtype=torch.bfloat16 if a.dtype=='bfloat16' else torch.float16
    started=time.time();model,tok=_load_model(
        a.model_id,a.revision,device,dtype,
        a.local_files_only,a.attn_implementation,
        model_sharding=a.model_sharding
    )

    actual_device_map = getattr(model, 'hf_device_map', None)

    if actual_device_map is not None:
        actual_device_map = {
            key: str(value)
            for key, value in actual_device_map.items()
        }

    input_device = (
        model_input_device(model)
        if a.model_sharding == 'two-gpu'
        else torch.device(device)
    )

    if a.model_sharding == 'two-gpu':
        active_gpu_indices = [0, 1]
    elif device.startswith('cuda'):
        active_gpu_indices = [
            input_device.index
            if input_device.index is not None
            else torch.cuda.current_device()
        ]
    else:
        active_gpu_indices = []

    print('Input device:', input_device, flush=True)
    print('Active GPU indices:', active_gpu_indices, flush=True)

    print('Model sharding:', a.model_sharding, flush=True)
    print('Device map:', actual_device_map, flush=True)
    if a.load_only:
        report={'model_id':a.model_id,'revision':a.revision,'dtype':a.dtype,'device':device,'architecture':model.config.architectures,
          'layers':model.config.num_hidden_layers,'hidden_size':model.config.hidden_size,'context_limit':getattr(model.config,'max_position_embeddings',None),
          'parameter_count':sum(p.numel() for p in model.parameters()),'frozen':all(not p.requires_grad for p in model.parameters()),
          'load_seconds':time.time()-started,'peak_gpu_memory_bytes':_gpu_memory_bytes(),
          'gpu_memory_peaks_by_device':gpu_memory_report(active_gpu_indices)}
        report_path=a.load_report or Path(__file__).with_name('model_loading_smoke.json')
        if report_path.exists():raise FileExistsError(f'Load report already exists; choose a new --load-report path: {report_path}')
        report_path.parent.mkdir(parents=True,exist_ok=True)
        report_path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2));return
    if not a.contexts.exists():raise FileNotFoundError(a.contexts)
    selected_ids=[];split_pairs=[]
    for rr in iter_selected_rows(a.contexts,a.split,a.experiment,a.shard_index,a.num_shards,a.limit):
        selected_ids.append(rr['unique_prompt_id']);split_pairs.append((rr['unique_prompt_id'],rr.get('split',''),rr.get('participant_group_id','')))
    planned=len(selected_ids)
    if planned==0:raise ValueError('No contexts matched the requested split/experiment/shard filters; refusing to write results.')
    variants=[v.strip() for v in a.variants.split(',') if v.strip()]
    if any(v not in VARIANTS for v in variants):raise ValueError(f'Unsupported variants: {variants}')
    sink=ResultSink(a.output,RESULT_FIELDS);failed_path=a.output.with_name(a.output.stem+'_failed.csv')
    run_id=str(uuid.uuid4());metadata_path=a.output.with_name(a.output.stem+'_run.json')
    run_config={'model_id':a.model_id,'model_revision':a.revision,'dtype':a.dtype,'device':device,
      'attention_implementation':a.attn_implementation,'prompt_variants':variants,'split_filter':a.split,
      'experiment_filter':a.experiment,'limit':a.limit,'shard_index':a.shard_index,'num_shards':a.num_shards,
      'prefill_mode':a.prefill_mode,'prefill_chunk_size':a.prefill_chunk_size if a.prefill_mode=='chunked' else None,
      'model_sharding':a.model_sharding,
      'model_device_map':actual_device_map,
      'context_limit':getattr(model.config,'max_position_embeddings',None),'max_input_tokens_policy':'no_truncation_fail',
      'prompt_policy':'candidate boundary requires exact tokenize(prompt+continuation)==tokenize(prompt)+tokenize(continuation)'}
    base_split_pairs=[(rr['unique_prompt_id'],rr.get('split',''),rr.get('participant_group_id',''))
      for rr in iter_selected_rows(a.contexts,a.split,a.experiment,0,1,a.limit)]
    dataset_fingerprint=file_sha256(a.contexts);split_fingerprint=fingerprint(base_split_pairs)
    input_fingerprints={'contexts_csv_sha256':dataset_fingerprint,'filtered_ids_and_split_sha256':split_fingerprint}
    manifest=make_run_manifest(run_config,input_fingerprints,run_id=run_id)
    # A shard-independent fingerprint permits only compatible disjoint shards to merge.
    merge_config={k:v for k,v in run_config.items() if k!='shard_index'}
    manifest['experiment_fingerprint']=fingerprint({'config':merge_config,'input_fingerprints':input_fingerprints})
    manifest_path=a.output.with_suffix(a.output.suffix+'.manifest.json')
    if a.output.exists() and a.output.stat().st_size and not manifest_path.exists():
        with a.output.open(encoding='utf-8',newline='') as f:
            has_rows=next(csv.DictReader(f),None) is not None
        if has_rows:raise ValueError(f"Existing results lack a configuration manifest: {a.output}; use a fresh output path to avoid mixing runs.")
    write_or_validate_manifest(manifest_path,manifest)
    metadata={'run_id':run_id,'model_id':a.model_id,'model_revision':a.revision,'dtype':a.dtype,'device':device,
      'attention_implementation':a.attn_implementation,'contexts_file':str(a.contexts),'requested_variants':variants,
      'planned_contexts':planned,'context_limit':getattr(model.config,'max_position_embeddings',None),
      'prefill_mode':a.prefill_mode,'prefill_chunk_size':a.prefill_chunk_size if a.prefill_mode=='chunked' else None,
      'model_sharding':a.model_sharding,
      'model_device_map':actual_device_map,
      'shard_index':a.shard_index,'num_shards':a.num_shards,'config_fingerprint':manifest['config_fingerprint'],
      'start_utc':datetime.now(timezone.utc).isoformat(),'resume_completed_rows':len(sink.completed),'status':'running'}
    metadata_path.write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    run_gpu_peaks = gpu_memory_report(active_gpu_indices)
    stop=False
    try:
        for n,r in enumerate(iter_selected_rows(a.contexts,a.split,a.experiment,a.shard_index,a.num_shards,a.limit),1):
            for variant in variants:
                key=(r['unique_prompt_id'],variant)
                if key in sink.completed:continue
                started_context=time.time()
                try:
                    if active_gpu_indices:
                        reset_gpu_memory_stats(active_gpu_indices)
                    scores=score_choice_pair(model,tok,r[VARIANTS[variant]],r['candidate_continuation_arm_a'],r['candidate_continuation_arm_b'],input_device,model.config.max_position_embeddings,
                      prefill_mode=a.prefill_mode,prefill_chunk_size=a.prefill_chunk_size)
                    context_gpu_peaks = gpu_memory_report(active_gpu_indices)

                    for gpu_name, stats in context_gpu_peaks.items():
                        previous = run_gpu_peaks.setdefault(gpu_name, {})

                        for metric, value in stats.items():
                            previous[metric] = max(
                                previous.get(metric, 0), value
                            )

                    label_a=r['arm_a_original_label'];label_b=r['arm_b_original_label'];human=r['target_human_choice']
                    choose_a=scores['branch_probability_a']>=scores['branch_probability_b']
                    choose_seq_a=scores['sequence_probability_a']>=scores['sequence_probability_b']
                    target_is_a=human==label_a
                    info=r.get('more_informative_arm') or '';low=r.get('lower_observed_mean_arm') or ''
                    row={'unique_prompt_id':r['unique_prompt_id'],'experiment_id':r['experiment_id'],'participant_group_id':r['participant_group_id'],
                      'split':r['split'],'horizon':r['horizon'],'information_condition':r['information_condition'],'human_choice':human,
                      'minitaur_choice':label_a if choose_a else label_b,'minitaur_choice_branch':label_a if choose_a else label_b,
                      'minitaur_choice_sequence':label_a if choose_seq_a else label_b,'arm_a_original_label':label_a,'arm_b_original_label':label_b,
                      'arm_a_logit_at_branch':scores['branch_logit_a'],'arm_b_logit_at_branch':scores['branch_logit_b'],
                      'arm_a_branch_probability_restricted':scores['branch_probability_a'],'arm_b_branch_probability_restricted':scores['branch_probability_b'],
                      'choice_branch_vocabulary_mass':scores['branch_vocabulary_mass'],'choice_branch_token_index':scores['branch_index'],
                      'choice_branch_arm_a_token_id':scores['branch_token_a'],'choice_branch_arm_b_token_id':scores['branch_token_b'],
                      'choice_branch_token_count_a':scores['branch_token_count_a'],'choice_branch_token_count_b':scores['branch_token_count_b'],
                      'arm_a_sequence_logprob':scores['sequence_logprob_a'],'arm_b_sequence_logprob':scores['sequence_logprob_b'],
                      'arm_a_sequence_choice_probability':scores['sequence_probability_a'],'arm_b_sequence_choice_probability':scores['sequence_probability_b'],
                      'human_choice_branch_probability':scores['branch_probability_a'] if target_is_a else scores['branch_probability_b'],
                      'human_choice_branch_nll':-math.log(max(scores['branch_probability_a'] if target_is_a else scores['branch_probability_b'],1e-300)),
                      'human_choice_sequence_probability':scores['sequence_probability_a'] if target_is_a else scores['sequence_probability_b'],
                      'human_choice_sequence_nll':-math.log(max(scores['sequence_probability_a'] if target_is_a else scores['sequence_probability_b'],1e-300)),
                      'more_informative_arm':info,'more_informative_arm_branch_probability':scores['branch_probability_a'] if info==label_a else (scores['branch_probability_b'] if info==label_b else ''),
                      'more_informative_arm_sequence_probability':scores['sequence_probability_a'] if info==label_a else (scores['sequence_probability_b'] if info==label_b else ''),
                      'lower_observed_mean_arm':low,'lower_observed_mean_arm_branch_probability':scores['branch_probability_a'] if low==label_a else (scores['branch_probability_b'] if low==label_b else ''),
                      'lower_observed_mean_arm_sequence_probability':scores['sequence_probability_a'] if low==label_a else (scores['sequence_probability_b'] if low==label_b else ''),
                      'prompt_variant':variant,'prompt_token_length':scores['prompt_token_length'],'max_input_tokens':scores['max_input_tokens'],
                      'arm_a_continuation_token_ids':json.dumps(scores['candidate_ids_a']),'arm_b_continuation_token_ids':json.dumps(scores['candidate_ids_b']),
                      'boundary_status':scores['boundary_status'],'model_id':a.model_id,'model_revision':a.revision,'dtype':a.dtype,'device':device,
                      'attention_implementation':a.attn_implementation,'run_id':run_id,'config_fingerprint':manifest['config_fingerprint'],
                      'dataset_fingerprint':dataset_fingerprint,'split_fingerprint':split_fingerprint,'git_commit_sha':git_sha(PROJECT_ROOT),
                      'inference_seconds':time.time()-started_context,'peak_rss_bytes':_peak_rss_bytes(),'peak_gpu_memory_bytes':max(
                        (v['peak_allocated_bytes'] for v in context_gpu_peaks.values()),
                        default=None
                      ),'inference_status':'ok'}
                    sink.write(row)
                except Exception as e:
                    append_failure(failed_path,{'unique_prompt_id':r['unique_prompt_id'],'prompt_variant':variant,'error_type':type(e).__name__,
                      'error_message':str(e),'model_id':a.model_id,'model_revision':a.revision,'dtype':a.dtype,'device':device,
                      'timestamp_utc':datetime.now(timezone.utc).isoformat()})
                    print(f"FAILED {r['unique_prompt_id']} [{variant}]: {type(e).__name__}: {e}",file=sys.stderr,flush=True)
                    if isinstance(e,torch.cuda.OutOfMemoryError) or ('out of memory' in str(e).lower()):
                        if torch.cuda.is_available():torch.cuda.empty_cache()
                        metadata['status']='stopped_after_oom';stop=True;break
            if stop:break
            if n%max(1,a.chunk_size)==0:print(f"processed {n}/{planned} contexts; saved {len(sink.completed)} variant rows",flush=True)
    finally:
        for gpu_name, stats in gpu_memory_report(active_gpu_indices).items():
            previous = run_gpu_peaks.setdefault(gpu_name, {})
            for metric, value in stats.items():
                previous[metric] = max(previous.get(metric, 0), value)

        metadata['gpu_memory_peaks_by_device'] = run_gpu_peaks
        metadata['peak_gpu_memory_bytes_definition'] = (
            'Maximum allocated bytes on any individual active GPU'
        )
        metadata['input_device'] = str(input_device)
        metadata['active_gpu_indices'] = active_gpu_indices

        sink.close();metadata['end_utc']=datetime.now(timezone.utc).isoformat();metadata['elapsed_seconds']=time.time()-started
        if metadata['status']=='running':metadata['status']='completed_or_context_failures'
        metadata['completed_variant_rows']=len(sink.completed);metadata['failed_context_log']=str(failed_path)
        metadata_path.write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
