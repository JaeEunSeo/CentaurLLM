"""Append-only result storage with schema validation, deduplication, and resume keys."""
import csv,os,json,fcntl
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
    loaded=[]
    for m in manifests:
        if not m.exists():raise FileNotFoundError(f"Missing shard run manifest: {m}")
        loaded.append(json.loads(m.read_text(encoding='utf-8')))
    # The experiment fingerprint excludes shard coordinates, so manifests must agree.
    fingerprints={x.get('experiment_fingerprint') for x in loaded}
    if None in fingerprints or len(fingerprints)!=1:raise ValueError("Shard run configurations differ; refusing merge")
    shard_counts={int(x.get('config',{}).get('num_shards',1)) for x in loaded}
    shard_indices={int(x.get('config',{}).get('shard_index',0)) for x in loaded}
    if len(shard_counts)!=1:raise ValueError("Shard counts differ; refusing merge")
    expected=next(iter(shard_counts))
    if shard_indices!=set(range(expected)):raise ValueError(f"Incomplete shard set: got {sorted(shard_indices)}, expected 0..{expected-1}")
    rows=[];seen=set();fields=None
    for path in paths:
        with path.open(encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f)
            if fields is None:fields=reader.fieldnames
            elif reader.fieldnames!=fields:raise ValueError(f"Shard schema mismatch: {path}")
            for row in reader:
                key=(row.get('unique_prompt_id'),row.get('prompt_variant'))
                if key in seen:raise ValueError(f"Duplicate result key across shards: {key}")
                seen.add(key);rows.append(row)
    out=Path(output_path);out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(out.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    os.replace(tmp,out)
    merged={"experiment_fingerprint":next(iter(fingerprints)),"source_shards":[str(x) for x in paths],"row_count":len(rows),
      "unique_context_variant_keys":len(seen),"duplicate_keys":0,"merged_output":str(out)}
    out.with_suffix(out.suffix+'.merge.json').write_text(json.dumps(merged,indent=2)+'\n',encoding='utf-8')
    return merged
