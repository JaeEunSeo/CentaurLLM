"""Append-only result storage with schema validation, deduplication, and resume keys."""
import csv,os,json,fcntl,hashlib
from pathlib import Path

RESULT_FIELDS=['unique_prompt_id','experiment_id','participant_group_id','split','horizon','information_condition',
 'human_choice','minitaur_choice','minitaur_choice_branch','minitaur_choice_sequence',
 'arm_a_original_label','arm_b_original_label','arm_a_logit_at_branch','arm_b_logit_at_branch',
 'arm_a_branch_probability_restricted','arm_b_branch_probability_restricted','choice_branch_vocabulary_mass',
 'choice_branch_token_index','choice_branch_arm_a_token_id','choice_branch_arm_b_token_id','choice_branch_token_count_a','choice_branch_token_count_b',
 'arm_a_sequence_logprob','arm_b_sequence_logprob','arm_a_sequence_choice_probability','arm_b_sequence_choice_probability',
 'human_choice_branch_probability','human_choice_branch_nll','human_choice_sequence_probability','human_choice_sequence_nll',
 'more_informative_arm','more_informative_arm_branch_probability','more_informative_arm_sequence_probability',
 'lower_observed_mean_arm','lower_observed_mean_arm_branch_probability','lower_observed_mean_arm_sequence_probability',
 'prompt_variant','prompt_token_length','max_input_tokens','arm_a_continuation_token_ids','arm_b_continuation_token_ids',
 'boundary_status','model_id','model_revision','dtype','device','attention_implementation','run_id','config_fingerprint',
 'dataset_fingerprint','split_fingerprint','git_commit_sha','inference_seconds','peak_rss_bytes','peak_gpu_memory_bytes','inference_status']
FAIL_FIELDS=['unique_prompt_id','prompt_variant','error_type','error_message','model_id','model_revision','dtype','device','timestamp_utc']

def _fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,default=str).encode()).hexdigest()

class ResultSink:
    def __init__(self,path,fields=RESULT_FIELDS):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.fields=list(fields)
        self.lock_handle=self.path.with_suffix(self.path.suffix+'.lock').open('a+',encoding='utf-8')
        try:fcntl.flock(self.lock_handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock_handle.close();raise RuntimeError(f"Another writer holds the result lock for {self.path}; use independent shard outputs.")
        self.completed=set()
        try:
            if self.path.exists() and self.path.stat().st_size:
                with self.path.open(encoding='utf-8',newline='') as f:
                    reader=csv.DictReader(f)
                    if reader.fieldnames!=self.fields:
                        raise ValueError(f"Existing result file schema differs: {self.path}; use a new --output path. Existing data was not changed.")
                    for r in reader:
                        if r.get('inference_status')=='ok':self.completed.add((r['unique_prompt_id'],r['prompt_variant']))
            new=not self.path.exists() or self.path.stat().st_size==0
            self.file=self.path.open('a',encoding='utf-8',newline='')
            self.writer=csv.DictWriter(self.file,fieldnames=self.fields,extrasaction='ignore')
            if new:self.writer.writeheader();self.flush()
        except Exception:
            fcntl.flock(self.lock_handle.fileno(),fcntl.LOCK_UN);self.lock_handle.close();raise
    def write(self,row):
        key=(str(row['unique_prompt_id']),str(row['prompt_variant']))
        if key in self.completed:return False
        self.writer.writerow(row);self.completed.add(key);self.flush();return True
    def flush(self):self.file.flush();os.fsync(self.file.fileno())
    def close(self):
        self.file.close();fcntl.flock(self.lock_handle.fileno(),fcntl.LOCK_UN);self.lock_handle.close()

def append_failure(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);new=not path.exists() or path.stat().st_size==0
    with path.open('a',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FAIL_FIELDS)
        if new:w.writeheader()
        w.writerow(row);f.flush();os.fsync(f.fileno())

def merge_result_shards(input_paths,output_path,manifest_paths=None):
    """Merge independent CSV shards without silently mixing runs or duplicate contexts."""
    paths=[Path(p) for p in input_paths]
    if not paths:raise ValueError("At least one shard is required")
    manifests=[Path(p) for p in manifest_paths] if manifest_paths else [p.with_suffix(p.suffix+'.manifest.json') for p in paths]
    if len(manifests)!=len(paths):raise ValueError("Each shard must have exactly one matching manifest")
    loaded=[]
    for m in manifests:
        if not m.exists():raise FileNotFoundError(f"Missing shard run manifest: {m}")
        loaded.append(json.loads(m.read_text(encoding='utf-8')))
    # The experiment fingerprint excludes shard coordinates, so manifests must agree.
    fingerprints={x.get('experiment_fingerprint') for x in loaded}
    if None in fingerprints or len(fingerprints)!=1:raise ValueError("Shard run configurations differ; refusing merge")
    has_config=[isinstance(x.get('config'),dict) for x in loaded]
    if any(has_config) and not all(has_config):raise ValueError("Cannot mix manifests with and without execution configs")
    if all(has_config):
        shard_counts={int(x['config'].get('num_shards',1)) for x in loaded}
        shard_indices={int(x['config'].get('shard_index',0)) for x in loaded}
        if len(shard_counts)!=1:raise ValueError("Shard counts differ; refusing merge")
        expected=next(iter(shard_counts))
        if shard_indices!=set(range(expected)):raise ValueError(f"Incomplete shard set: got {sorted(shard_indices)}, expected 0..{expected-1}")
        if len(loaded)!=expected:raise ValueError(f"Expected {expected} shard manifests, got {len(loaded)}")
    else:
        shard_indices=set()
    if all('config' in x for x in loaded):
        normalized_configs=[{k:v for k,v in x['config'].items() if k!='shard_index'} for x in loaded]
        if any(config!=normalized_configs[0] for config in normalized_configs[1:]):
            raise ValueError("Shard manifests have inconsistent common configurations")
        input_sets=[x.get('input_fingerprints') for x in loaded]
        if any(value!=input_sets[0] for value in input_sets[1:]):
            raise ValueError("Shard manifests have different input fingerprints")
        for x in loaded:
            if x.get('config_fingerprint')!=_fingerprint(x['config']):
                raise ValueError("Shard manifest configuration fingerprint is invalid")
            signed={key:x.get(key) for key in ('schema_version','config','config_fingerprint','input_fingerprints','git_commit','synthetic_mode')}
            if x.get('manifest_fingerprint')!=_fingerprint(signed):
                raise ValueError("Shard manifest fingerprint is invalid")
            expected_experiment=_fingerprint({'config':normalized_configs[0],
                'input_fingerprints':x.get('input_fingerprints',{})})
            if x.get('experiment_fingerprint')!=expected_experiment:
                raise ValueError("Shard experiment fingerprint is invalid")
    rows=[];seen=set();fields=None
    for index,path in enumerate(paths):
        with path.open(encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f)
            if fields is None:fields=reader.fieldnames
            elif reader.fieldnames!=fields:raise ValueError(f"Shard schema mismatch: {path}")
            if 'config' in loaded[index] and 'config_fingerprint' not in (reader.fieldnames or []):
                raise ValueError(f"Manifested shard CSV lacks row config fingerprints: {path}")
            for row in reader:
                if 'config' in loaded[index] and 'config_fingerprint' in row:
                    if row['config_fingerprint']!=loaded[index].get('config_fingerprint'):
                        raise ValueError(f"Row configuration fingerprint does not match shard manifest: {path}")
                key=(row.get('unique_prompt_id'),row.get('prompt_variant'))
                if key in seen:raise ValueError(f"Duplicate result key across shards: {key}")
                seen.add(key);rows.append(row)
    out=Path(output_path)
    manifest_out=out.with_suffix(out.suffix+'.manifest.json')
    merge_out=out.with_suffix(out.suffix+'.merge.json')
    if out.exists() or manifest_out.exists() or merge_out.exists():
        raise FileExistsError(f"Merge destination already exists; choose a fresh output path to preserve prior results: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(out.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    os.replace(tmp,out)
    merged={"experiment_fingerprint":next(iter(fingerprints)),"source_shards":[str(x) for x in paths],"row_count":len(rows),
      "unique_context_variant_keys":len(seen),"duplicate_keys":0,"merged_output":str(out)}
    if all('config' in x for x in loaded):
        common=dict(normalized_configs[0]);common['merged_shard_indices']=sorted(shard_indices)
        source=loaded[0]
        manifest={"schema_version":source.get('schema_version',1),"config":common,
          "config_fingerprint":_fingerprint(common),
          "input_fingerprints":source.get('input_fingerprints',{}),"git_commit":source.get('git_commit'),
          "runtime":source.get('runtime',{}),"run_id":None,"synthetic_mode":source.get('synthetic_mode',False),
          "experiment_fingerprint":next(iter(fingerprints)),
          "source_experiment_config":normalized_configs[0],
          "merged_source_config_fingerprints":[x.get('config_fingerprint') for x in loaded],
          "source_manifests":[str(x) for x in manifests]}
        # Match make_run_manifest's immutable fields; merge provenance is supplemental.
        signed={k:manifest[k] for k in ('schema_version','config','config_fingerprint','input_fingerprints','git_commit','synthetic_mode')}
        manifest['manifest_fingerprint']=_fingerprint(signed)
        merge_signed={k:manifest[k] for k in ('manifest_fingerprint','experiment_fingerprint','source_experiment_config',
            'merged_source_config_fingerprints','source_manifests')}
        manifest['merge_manifest_fingerprint']=_fingerprint(merge_signed)
        temp_manifest=manifest_out.with_suffix(manifest_out.suffix+'.tmp')
        temp_manifest.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        os.replace(temp_manifest,manifest_out)
    merge_tmp=merge_out.with_suffix(merge_out.suffix+'.tmp')
    merge_tmp.write_text(json.dumps(merged,indent=2)+'\n',encoding='utf-8')
    os.replace(merge_tmp,merge_out)
    return merged
