#!/usr/bin/env python3
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'artifacts/minitaur_baseline'))
from result_storage import merge_result_shards
p=argparse.ArgumentParser();p.add_argument('--inputs',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--manifests',nargs='*');a=p.parse_args()
print(merge_result_shards(a.inputs,a.output,a.manifests))
