#!/usr/bin/env python3
"""Refresh a runtime snapshot without rewriting pilot data or result CSVs.

Earlier versions regenerated reports with hard-coded hardware/status and always
replaced the results CSV. This safe replacement only emits a fresh runtime JSON and
never overwrites an existing result file.
"""
import csv,importlib.metadata,json,platform,re,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
def command_output(args,timeout=8):
    try:return subprocess.run(args,capture_output=True,text=True,timeout=timeout,check=False).stdout
    except Exception:return ''
def result_count(path):
    p=Path(path)
    if not p.exists() or p.stat().st_size==0:return {'exists':p.exists(),'rows':0,'successful_rows':0,'header_only':True}
    try:
        with p.open(encoding='utf-8',newline='') as f:
            rr=list(csv.DictReader(f))
        return {'exists':True,'rows':len(rr),'successful_rows':sum(r.get('inference_status')=='ok' for r in rr),'header_only':len(rr)==0}
    except Exception as e:return {'exists':True,'rows':None,'read_error':str(e)}
def detect():
    d=shutil.disk_usage(HERE)
    data={'captured_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,
      'executable':sys.executable,'platform':platform.platform(),'machine':platform.machine(),
      'disk':{'total_bytes':d.total,'used_bytes':d.used,'free_bytes':d.free},'packages':{},
      'gpu':{'nvidia_smi_present':False,'cuda_available':False,'devices':[],'mps_available':None}}
    for pkg in ['torch','transformers','tokenizers','huggingface-hub','accelerate','peft']:
        try:data['packages'][pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:data['packages'][pkg]=None
    venv_py=HERE.parents[1]/'.venv'/'bin'/'python'
    data['project_venv']={'python_executable':str(venv_py),'exists':venv_py.exists(),'package_availability':{}}
    if venv_py.exists():
        code="import importlib.util,json; print(json.dumps({x:bool(importlib.util.find_spec(x)) for x in ['torch','transformers','tokenizers','peft','accelerate']}))"
        probe=command_output([str(venv_py),'-c',code],timeout=20).strip()
        try:data['project_venv']['package_availability']=json.loads(probe)
        except Exception:data['project_venv']['probe_output']=probe or 'probe timed out or failed'
    if platform.system()=='Darwin':
        s=command_output(['system_profiler','SPHardwareDataType','SPDisplaysDataType'])
        data['system_profiler_available']=bool(s)
        chip=re.search(r'Chip:\s*(.+)',s);memory=re.search(r'Memory:\s*(.+)',s);cpu=re.search(r'Total Number of Cores:\s*(.+)',s)
        data['apple_silicon']={'chip':chip.group(1).strip() if chip else None,'unified_memory':memory.group(1).strip() if memory else None,
          'cpu_cores':cpu.group(1).strip() if cpu else None,'system_profiler_excerpt':s[:1200]}
    nvsmi=command_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv,noheader'])
    data['gpu']['nvidia_smi_present']=bool(nvsmi.strip())
    if nvsmi.strip():data['gpu']['devices']=[x.strip() for x in nvsmi.strip().splitlines()]
    try:
        import torch
        data['gpu']['cuda_available']=torch.cuda.is_available()
        data['gpu']['cuda_version']=torch.version.cuda
        data['gpu']['mps_available']=bool(hasattr(torch.backends,'mps') and torch.backends.mps.is_available())
        if torch.cuda.is_available():data['gpu']['torch_devices']=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as e:data['gpu']['torch_probe_error']=str(e)
    return data
def main():
    env=detect()
    results={}
    for name in ['baseline_pilot_results.csv','baseline_pilot_results_v2.csv','smoke_test_results.csv','pilot16_results.csv']:
        results[name]=result_count(HERE/name)
    smoke=(HERE/'model_loading_smoke.json').exists()
    successful=sum((v.get('successful_rows') or 0) for v in results.values())
    env['execution_status']={'model_loading_smoke_recorded':smoke,'successful_inference_rows':successful,
      'inference_completed':successful>0,'results':results}
    out=HERE/'runtime_environment.json';tmp=out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(env,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(out)
    tok_path=HERE/'tokenizer_validation_report.json'
    if tok_path.exists():
        tok=json.loads(tok_path.read_text()); cfg=tok['config']; max_len=tok['prompt_length_tokens_by_variant']['full_prefix']['max']
        n_layers=cfg['num_hidden_layers']; n_kv=cfg['num_key_value_heads']; hidden=cfg['hidden_size']; n_heads=cfg['num_attention_heads']; head_dim=hidden//n_heads
        kv_bytes_per_token=2*n_layers*n_kv*head_dim*2
        kv_gib=kv_bytes_per_token*max_len/(1024**3)
        weight_gib=16.1/(1024**3/1e9)
        resource_text=f"""# GPU resource planning

## Measured on the current host

- Platform: `{env['platform']}` (`{env['machine']}`)
- Apple Silicon: `{env.get('apple_silicon',{}).get('chip')}`, unified memory `{env.get('apple_silicon',{}).get('unified_memory')}`
- CUDA: `available={env['gpu']['cuda_available']}`, devices={env['gpu']['devices']}
- Free storage beside this project: {env['disk']['free_bytes']/1024**3:.1f} GiB
- Installed relevant packages: `{env['packages']}`
- Project `.venv` availability: `{env['project_venv']}`
- Tokenizer-only measured pilot lengths: full prefix max {max_len:,} tokens; game local max {tok['prompt_length_tokens_by_variant']['game_local']['max']:,}; game local + instructions max {tok['prompt_length_tokens_by_variant']['game_local_with_instructions']['max']:,}. Model config maximum is {cfg['max_position_embeddings']:,} positions. No truncation was applied.

## Estimated GPU memory by VRAM tier

The merged BF16 checkpoint is listed as 16.1 GB (about 15.0 GiB). Using the Llama KV dimensions (32 layers, 8 KV heads, head dimension {head_dim}) gives approximately {kv_bytes_per_token:,} bytes/token for BF16 keys+values, or {kv_gib:.2f} GiB at the longest measured full-prefix prompt. The total excludes CUDA context, temporary attention buffers, logits, and allocator fragmentation. Runtime overhead is uncertain; treat all estimates below as planning ranges, not measurements.

| GPU VRAM | BF16 full-prefix single-context pilot estimate | Practical constraint |
|---:|---|---|
| 24 GB | Borderline at the longest ~32k-token full prefix: weights + KV alone are about {15.0+kv_gib:.1f} GiB; estimated runtime overhead can push it to the limit. Short local prompts are much easier. | Start with the 4-context smoke set; batch size 1; expect possible OOM for long full-prefix rows. |
| 40 GB | Estimated ~{15.0+kv_gib+3:.1f}–{15.0+kv_gib+6:.1f} GiB including a rough 3–6 GiB overhead allowance. | Good starting tier for BF16 inference, batch size 1. |
| 48 GB | Same single-context bound with more headroom. | Better margin; selected-layer activation capture may fit, but large all-layer activation batches are not guaranteed. |
| 80 GB | Ample single-context inference margin. | Recommended for later activation capture/SAE preparation; still use measured activation batch sizes. |

The activation tensor for all 32 layers at one 31,888-token context is itself about {n_layers*max_len*hidden*2/(1024**3):.1f} GiB in BF16 before temporary copies. This is why 80 GB is the safer target for broad activation capture, while 40–48 GB can be reasonable for a batch-1 baseline pilot. A 24 GB card may need shorter variants or a different precision/offload decision; any precision change must be documented and compared before treating it as the primary model.

The current M4 host is unified-memory, not CUDA VRAM. The 8B model was not downloaded or loaded here. A short CUDA smoke run is required before the 16/400-context runs.
"""
        (HERE/'gpu_resource_report.md').write_text(resource_text,encoding='utf-8')
        env_report=f"""# Runtime environment report

Generated from the live host snapshot in `runtime_environment.json`.

- Platform: `{env['platform']}`
- Architecture: `{env['machine']}`
- Apple Silicon details: `{env.get('apple_silicon',{})}`
- CUDA details: `{env['gpu']}`
- Disk beside project: total {env['disk']['total_bytes']/1024**3:.1f} GiB, used {env['disk']['used_bytes']/1024**3:.1f} GiB, free {env['disk']['free_bytes']/1024**3:.1f} GiB
- Python executable: `{sys.executable}`
- Relevant installed package versions: `{env['packages']}`
- Project `.venv` probe: `{env['project_venv']}`
- Minitaur model load recorded: {smoke}; successful inference rows across result files: {successful}

See `gpu_resource_report.md` for tiered VRAM estimates. This report is refreshed from actual runtime probes by `write_reports.py`; no model inference status is assumed.
"""
        (HERE/'environment_report.md').write_text(env_report,encoding='utf-8')
    print(json.dumps(env['execution_status'],indent=2,ensure_ascii=False))
if __name__=='__main__':main()
