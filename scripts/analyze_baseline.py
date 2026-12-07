#!/usr/bin/env python3
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.baseline_analysis import analyze_file
p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--output',default='outputs/baseline_summary.json');a=p.parse_args()
print(analyze_file(a.input,a.output))
