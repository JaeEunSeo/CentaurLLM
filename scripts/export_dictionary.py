#!/usr/bin/env python3
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.dictionary import export_dictionary
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--layer',type=int);a=p.parse_args()
print(export_dictionary(a.checkpoint,a.output_dir,feature_metadata={'layer':a.layer}))
