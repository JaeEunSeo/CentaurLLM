#!/usr/bin/env python3
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from centaur_pipeline.sae import train_sae
p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--validation',required=True);p.add_argument('--output-dir',required=True)
p.add_argument('--expansion-factor',type=int,choices=[2,4,8],default=4);p.add_argument('--dictionary-size',type=int);p.add_argument('--top-k',type=int,default=32)
p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=1024);p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true')
# Where the activations came from; saved in the checkpoint and checked by evaluate_steering.py.
p.add_argument('--layer',type=int,required=True);p.add_argument('--token-position',choices=['opening_delimiter','prompt_last'],required=True);p.add_argument('--prompt-variant',required=True)
p.add_argument('--aux-k',type=int,help='AuxK latents (default input_dim/2; 0 disables)');p.add_argument('--aux-coefficient',type=float,default=1/32)
p.add_argument('--dead-rows',type=int,help='Rows without firing before a latent counts as dead (default: one epoch)');a=p.parse_args()
print(train_sae(a.train,a.validation,a.output_dir,a.expansion_factor,a.dictionary_size,a.top_k,epochs=a.epochs,batch_size=a.batch_size,learning_rate=a.lr,seed=a.seed,device=a.device,resume=a.resume,
                layer=a.layer,token_position=a.token_position,prompt_variant=a.prompt_variant,aux_k=a.aux_k,aux_coefficient=a.aux_coefficient,dead_rows=a.dead_rows))
