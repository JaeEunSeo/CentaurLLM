#!/usr/bin/env python3
"""Combine activation chunks for exactly one named split; checks IDs and alignment."""
import argparse,csv,json
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True,type=Path);p.add_argument('--layer',required=True,type=int);p.add_argument('--split',required=True);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
requested_splits={x.strip() for x in a.split.split(',') if x.strip()}
if not requested_splits:raise SystemExit('--split must name at least one split')
ledger_files=sorted(a.input_dir.glob('activation_run_shard_*.jsonl'))
if not ledger_files:raise SystemExit('No activation chunk ledgers found; run extract_activations.py first')
xs=[];meta=[];seen=set()
for ledger in ledger_files:
    shard=ledger.stem.split('_')[-1]
    for line in ledger.read_text(encoding='utf-8').splitlines():
        entry=json.loads(line);ids=entry['unique_prompt_ids'];ms=entry['metadata']
        tensor_path=a.input_dir/f"layer_{a.layer}_shard_{shard}_chunk_{entry['chunk_index']:05d}.pt"
        if not tensor_path.exists():raise FileNotFoundError(f"Missing activation chunk: {tensor_path}")
        tensor=torch.load(tensor_path,map_location='cpu',weights_only=True)
        if len(tensor)!=len(ms) or ids!=[m['unique_prompt_id'] for m in ms]:raise ValueError(f"Activation metadata alignment error: {tensor_path}")
        for i,m in enumerate(ms):
            if m.get('split') not in requested_splits:continue
            uid=m['unique_prompt_id']
            if uid in seen:raise ValueError(f"Duplicate activation ID across shards: {uid}")
            seen.add(uid);xs.append(tensor[i].float());meta.append(m)
if not xs:raise SystemExit(f'No activations for split {a.split}')
a.output.parent.mkdir(parents=True,exist_ok=True)
tmp=a.output.with_suffix(a.output.suffix+'.tmp')
torch.save(torch.stack(xs),tmp);tmp.replace(a.output)
mp=a.output.with_name(a.output.stem+'_metadata.csv')
fields=sorted({k for r in meta for k in r})
with mp.open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(meta)
print(json.dumps({'rows':len(xs),'input_dim':int(xs[0].numel()),'splits':sorted(requested_splits),'layer':a.layer,'tensor':str(a.output),'metadata':str(mp)},indent=2))
