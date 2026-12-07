#!/usr/bin/env python3
"""Extract prompt-only residual activations from a local frozen causal LM."""
import argparse,csv,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.activation import extract_dataset
VARIANT_COLUMNS={'full_prefix':'full_prefix_prompt','game_local':'game_local_prompt','game_local_with_instructions':'game_local_with_instructions_prompt'}
p=argparse.ArgumentParser();p.add_argument('--contexts',required=True,type=Path);p.add_argument('--model-id',default='marcelbinz/Llama-3.1-Minitaur-8B');p.add_argument('--revision',default='7e784a8933931f4e8a6954aa0d8dae5f5b0b764d')
p.add_argument('--layers',required=True,help='Comma-separated 0-based layer IDs; negative indexes allowed');p.add_argument('--prompt-variant',choices=VARIANT_COLUMNS,required=True);p.add_argument('--split',required=True);p.add_argument('--token-position',choices=['prompt_last','opening_delimiter'],default='opening_delimiter')
p.add_argument('--device',default='cuda');p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16');p.add_argument('--output-dir',required=True);p.add_argument('--chunk-size',type=int,default=128);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
if a.num_shards<1 or not 0<=a.shard_index<a.num_shards:raise SystemExit('Invalid shard coordinates')
with a.contexts.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
if not rows:raise SystemExit('Input CSV is empty; refusing to create activation outputs')
import hashlib
rows=[r for r in rows if int.from_bytes(hashlib.sha256(r['unique_prompt_id'].encode()).digest()[:8],'big')%a.num_shards==a.shard_index]
if not rows:raise SystemExit('No contexts in this shard')
dtype=torch.bfloat16 if a.dtype=='bfloat16' else torch.float16
tokenizer=AutoTokenizer.from_pretrained(a.model_id,revision=a.revision,local_files_only=True,use_fast=True)
model=AutoModelForCausalLM.from_pretrained(a.model_id,revision=a.revision,local_files_only=True,torch_dtype=dtype,low_cpu_mem_usage=True,attn_implementation='sdpa').to(a.device).eval()
for param in model.parameters():param.requires_grad_(False)
layers=[int(x) for x in a.layers.split(',') if x.strip()]
n,report=extract_dataset(model,tokenizer,rows,layers,VARIANT_COLUMNS[a.prompt_variant],a.prompt_variant,a.split,a.token_position,a.output_dir,str(a.shard_index),a.chunk_size,a.model_id,a.revision,a.dtype,a.seed)
print({'selected_rows':n,**report})
