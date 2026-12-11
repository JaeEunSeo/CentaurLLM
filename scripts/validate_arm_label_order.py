#!/usr/bin/env python3
"""Create an aggregate, content-hash-bound report of structural arm label order."""
from __future__ import annotations
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.label_order import inspect_arm_label_order
from centaur_pipeline.provenance import file_sha256, fingerprint


def validate_contexts(contexts_path, split):
    with Path(contexts_path).open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        required={'unique_prompt_id','split','full_prefix_prompt','arm_a_original_label','arm_b_original_label'}
        missing=required-set(reader.fieldnames or [])
        if missing:raise ValueError(f"Context file lacks label-order columns: {sorted(missing)}")
        rows=[r for r in reader if r.get('split')==split]
    if not rows:raise ValueError(f"No contexts found for split {split!r}")
    ids=[r['unique_prompt_id'] for r in rows]
    if any(not uid for uid in ids) or len(ids)!=len(set(ids)):
        raise ValueError("Context IDs are missing or duplicated in the requested split")
    statuses=Counter();pairs=Counter()
    for r in rows:
        result=inspect_arm_label_order(r.get('full_prefix_prompt'),r.get('arm_a_original_label'),r.get('arm_b_original_label'))
        statuses[result['status']]+=1
        if result['status']=='validated':pairs[(result['first_label'],result['second_label'])]+=1
    return {"schema_version":1,"split":split,"contexts_sha256":file_sha256(contexts_path),
        "n_rows":len(rows),"status_counts":dict(sorted(statuses.items())),
        "validated_label_pair_counts":[{"first":a,"second":b,"n":n} for (a,b),n in sorted(pairs.items())],
        "status":"PASS" if statuses==Counter({"validated":len(rows)}) else "FAIL"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contexts',required=True,type=Path)
    p.add_argument('--split',required=True)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():raise SystemExit(f"Validation report already exists; refusing to overwrite: {a.output}")
    report=validate_contexts(a.contexts,a.split)
    report['report_fingerprint']=fingerprint(report)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({"status":report['status'],"n_rows":report['n_rows'],"status_counts":report['status_counts'],
        "contexts_sha256":report['contexts_sha256']}))
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
