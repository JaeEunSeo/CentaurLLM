#!/usr/bin/env python3
"""Encode residual activations [N, hidden] into SAE latents [N, F] with the checkpoint's own normalization.

discover_features.py must receive this output, not the raw residual tensor.
"""
import argparse,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.sae import SparseAutoencoder

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--activations',required=True,type=Path)
p.add_argument('--output',required=True,type=Path);p.add_argument('--device',default='cpu');a=p.parse_args()
ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=ckpt['config']
sae=SparseAutoencoder(cfg['input_dim'],cfg['dictionary_size'],top_k=cfg['top_k'],l1_coefficient=cfg['l1_coefficient'])
sae.load_state_dict(ckpt['model']);sae.to(a.device).eval()
x=torch.load(a.activations,map_location='cpu',weights_only=True).float()
if x.ndim!=2 or x.shape[1]!=cfg['input_dim']:raise ValueError(f"Expected [N, {cfg['input_dim']}] activations, got {tuple(x.shape)}")
center,scale=ckpt['normalization']['center'],ckpt['normalization']['scale']
with torch.inference_mode():
    z=torch.cat([sae.encode(((b-center)/scale).to(a.device)).cpu() for b in x.split(4096)])
torch.save(z,a.output)
print({'rows':len(z),'latent_dim':z.shape[1],'mean_l0':float((z>0).sum(1).float().mean()),'output':str(a.output)})
