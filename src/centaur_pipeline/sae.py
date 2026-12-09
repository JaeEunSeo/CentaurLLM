"""Small, resumable Top-K or L1 sparse autoencoder implementation."""
from __future__ import annotations
import json, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .provenance import file_sha256,make_run_manifest,write_or_validate_manifest

class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, dictionary_size: int, top_k: int | None = None, l1_coefficient: float = 0.0,
                 aux_k: int | None = None, aux_coefficient: float = 1/32):
        super().__init__()
        if input_dim < 1 or dictionary_size < 1: raise ValueError("input_dim and dictionary_size must be positive")
        if top_k is not None and not 1 <= top_k <= dictionary_size: raise ValueError("top_k must be in [1, dictionary_size]")
        self.input_dim, self.dictionary_size, self.top_k, self.l1_coefficient = input_dim, dictionary_size, top_k, float(l1_coefficient)
        # AuxK (Gao et al. 2024): dead latents reconstruct the main residual error; k_aux defaults to input_dim/2.
        self.aux_k = input_dim // 2 if aux_k is None else int(aux_k); self.aux_coefficient = float(aux_coefficient)
        self.encoder = nn.Linear(input_dim, dictionary_size)
        self.decoder = nn.Linear(dictionary_size, input_dim, bias=False)
        nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))
        self.normalize_decoder()
        with torch.no_grad():  # encoder starts as the decoder transpose (Gao et al. 2024)
            self.encoder.weight.copy_(self.decoder.weight.t()); self.encoder.bias.zero_()
    @torch.no_grad()
    def normalize_decoder(self):
        """Keep every feature's decoder column at unit L2 norm (decoder.weight is [input_dim, dictionary_size])."""
        w=self.decoder.weight; w.div_(w.norm(dim=0,keepdim=True).clamp_min(1e-8))
    @torch.no_grad()
    def remove_parallel_decoder_grad(self):
        """Project out the gradient component along each decoder column so steps mostly rotate, not rescale, features."""
        w=self.decoder.weight; g=w.grad
        if g is not None: g.sub_((g*w).sum(dim=0,keepdim=True)*w)
    @staticmethod
    def _keep_top(pre, k):
        values, indices = torch.topk(pre, k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, indices, values)
    def encode(self, x):
        z = F.relu(self.encoder(x))
        return z if self.top_k is None else self._keep_top(z, self.top_k)
    def decode(self, z): return self.decoder(z)
    def forward(self, x, dead_mask=None):
        """`dead_mask` [dictionary_size] bool marks latents trained by the AuxK loss (training only)."""
        pre=F.relu(self.encoder(x)); z=pre if self.top_k is None else self._keep_top(pre,self.top_k); x_hat=self.decode(z)
        l2=(x_hat-x).pow(2).mean()
        sparse=z.abs().mean() if self.top_k is None else z.count_nonzero(dim=-1).float().mean()
        aux=l2.new_zeros(())
        if dead_mask is not None and self.top_k is not None and self.aux_k>0 and bool(dead_mask.any()):
            z_aux=self._keep_top(pre.masked_fill(~dead_mask,0.),min(self.aux_k,int(dead_mask.sum())))
            aux=(self.decode(z_aux)-(x-x_hat).detach()).pow(2).mean()
        loss=l2 + self.l1_coefficient*sparse if self.top_k is None else l2 + self.aux_coefficient*aux
        return {"loss":loss,"reconstruction_loss":l2,"sparsity_loss":sparse,"aux_loss":aux,"latent":z,"reconstruction":x_hat}

NORMALIZATION_CONVENTION="per-dimension center, one shared scalar scale (mean per-dimension variance 1)"
DECODER_NORM="unit L2 norm per feature column"
FEATURE_STAT_QUANTILES=(0.5,0.9,0.99)

@torch.no_grad()
def feature_activation_stats(model, x, batch_size=2048, device=None, column_chunk=1024):
    """Per-feature activation statistics over the given rows, in normalized SAE latent units.

    `max` and `p50/p90/p99` are taken over the rows where the feature fired (z>0); a
    feature that never fired has frequency 0, max 0 and NaN quantiles. In residual
    units a latent value v moves the residual by `normalization.scale * v * decoder column`.
    """
    device=device or next(model.parameters()).device
    z=torch.cat([model.encode(b.to(device)).cpu() for b in x.split(batch_size)])
    fired=z>0; out={"frequency":fired.float().mean(0),"fired_rows":fired.sum(0),"max":z.max(0).values}
    pos=z.masked_fill(~fired,float("nan")); qs=torch.tensor(FEATURE_STAT_QUANTILES)
    q=torch.cat([torch.nanquantile(pos[:,i:i+column_chunk],qs,dim=0) for i in range(0,z.shape[1],column_chunk)],dim=1)
    for j,qv in enumerate(FEATURE_STAT_QUANTILES): out[f"p{int(round(qv*100))}"]=q[j]
    return {**out,"rows":len(z),"units":"normalized SAE latent; residual delta = normalization.scale * value * decoder column",
            "quantiles_over":"rows where the feature fired (z>0); NaN if it never fired"}

def normalize_fit(x: torch.Tensor):
    """Center per dimension, then divide by one shared scalar.

    A shared scale keeps the residual stream's geometry, so a decoder column is the
    feature's raw residual direction. `scale` is stored as a [hidden] vector holding
    that one value so existing (x-center)/scale and scale*delta code broadcasts.
    """
    center=x.mean(dim=0); xc=x-center
    scale=torch.full_like(center,float(xc.pow(2).mean().sqrt().clamp_min(1e-6)))
    return xc/scale, center, scale

def metrics(model, x, batch_size=2048, device=None):
    device=device or next(model.parameters()).device
    with torch.inference_mode():
        center=x.mean(0);denom=0.;sse=0.;rows=0;l0=0.;active=None;sumz=None;maxz=None
        for batch in x.split(batch_size):
            xb=batch.to(device);r=model(xb);z=r["latent"]
            sse+=float((r["reconstruction"]-xb).pow(2).sum());denom+=float((xb-center.to(device)).pow(2).sum());rows+=len(xb)
            l0+=float((z>0).sum());act=(z>0).sum(0);zs=z.sum(0);mx=z.max(0).values
            active=act if active is None else active+act;sumz=zs if sumz is None else sumz+zs;maxz=mx if maxz is None else torch.maximum(maxz,mx)
        freq=active/rows;mean=sumz/rows
        return {"reconstruction_mse":sse/(rows*x.shape[1]),"explained_variance":1-sse/max(denom,1e-12),
          "mean_l0":l0/rows,"feature_activation_frequency":freq.cpu().tolist(),
          "dead_features":int((freq==0).sum()),"feature_mean_activation":mean.cpu().tolist(),"feature_max_activation":maxz.cpu().tolist()}

def train_sae(train_path, validation_path, output_dir, expansion_factor=4, dictionary_size=None,
              top_k=32, l1_coefficient=0.0, epochs=20, batch_size=1024, learning_rate=1e-3,
              seed=42, device="cpu", resume=False, layer=None, token_position=None, prompt_variant=None,
              aux_k=None, aux_coefficient=1/32, dead_rows=None):
    """Train on a tensor file only; missing inputs fail and never fabricate activations.

    `layer`/`token_position`/`prompt_variant` say where the activations were extracted; they
    are stored in the checkpoint config so steering can refuse a mismatched SAE. For AuxK a
    latent is dead once it has not fired for `dead_rows` training rows (default: one epoch).
    """
    train_path, validation_path = Path(train_path), Path(validation_path)
    if not train_path.exists() or not validation_path.exists(): raise FileNotFoundError("Both real train and validation activation tensors are required")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    train=torch.load(train_path,map_location="cpu",weights_only=True).float(); val=torch.load(validation_path,map_location="cpu",weights_only=True).float()
    if train.ndim != 2 or val.ndim != 2 or train.shape[1] != val.shape[1]: raise ValueError("Expected compatible [rows, hidden_dim] activation matrices")
    train_n, center, scale=normalize_fit(train); val_n=(val-center)/scale
    dsize=dictionary_size or train.shape[1]*expansion_factor
    model=SparseAutoencoder(train.shape[1],dsize,top_k=top_k,l1_coefficient=l1_coefficient,aux_k=aux_k,aux_coefficient=aux_coefficient).to(device)
    dead_rows=int(dead_rows or len(train))
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True); checkpoint=out/"sae_checkpoint.pt"; start_epoch=0
    hashes={"train_activation_sha256":file_sha256(train_path),"validation_activation_sha256":file_sha256(validation_path)}
    source={"layer":layer,"token_position":token_position,"prompt_variant":prompt_variant}
    training_config={"input_dim":train.shape[1],"dictionary_size":dsize,"top_k":top_k,"l1_coefficient":l1_coefficient,
      "expansion_factor":dsize/train.shape[1],"normalization":NORMALIZATION_CONVENTION,"decoder_norm":DECODER_NORM,
      "encoder_init":"decoder transpose","aux_k":model.aux_k,"aux_coefficient":aux_coefficient,"dead_rows":dead_rows,
      **source,"epochs":epochs,"batch_size":batch_size,"learning_rate":learning_rate,"seed":seed,"device":device}
    manifest=make_run_manifest(training_config,hashes)
    manifest_path=out/"sae_run_manifest.json"
    if checkpoint.exists() and not manifest_path.exists():raise ValueError("Existing SAE checkpoint has no run manifest; use a new output directory")
    write_or_validate_manifest(manifest_path,manifest)
    opt=torch.optim.Adam(model.parameters(),lr=learning_rate)
    if resume and checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        if state["config"]["input_dim"]!=train.shape[1] or state["config"]["dictionary_size"]!=dsize: raise ValueError("Resume checkpoint architecture mismatch")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);start_epoch=state["epoch"]+1
    rows_since_fired=torch.zeros(dsize,dtype=torch.long,device=device)
    if resume and checkpoint.exists() and "rows_since_fired" in state: rows_since_fired=state["rows_since_fired"].to(device)
    ckpt_config={"input_dim":train.shape[1],"dictionary_size":dsize,"top_k":top_k,"l1_coefficient":l1_coefficient,
                 "expansion_factor":dsize/train.shape[1],"decoder_norm":DECODER_NORM,"aux_k":model.aux_k,
                 "aux_coefficient":aux_coefficient,"seed":seed,**source,**hashes}
    def save(state):
        tmp=checkpoint.with_suffix(checkpoint.suffix+".tmp");torch.save(state,tmp);tmp.replace(checkpoint)
    history=[]
    for epoch in range(start_epoch,epochs):
        model.train(); order=torch.randperm(len(train_n)); losses=[]; aux_losses=[]
        for ids in order.split(batch_size):
            xb=train_n[ids].to(device);opt.zero_grad(set_to_none=True)
            result=model(xb,dead_mask=rows_since_fired>=dead_rows);result["loss"].backward()
            model.remove_parallel_decoder_grad();opt.step();model.normalize_decoder()
            rows_since_fired+=len(xb);rows_since_fired[(result["latent"]>0).any(0)]=0
            losses.append(float(result["loss"].detach()));aux_losses.append(float(result["aux_loss"].detach()))
        model.eval();val_metrics=metrics(model,val_n,batch_size,device)
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"train_aux_loss":float(np.mean(aux_losses)),
          "train_dead_features":int((rows_since_fired>=dead_rows).sum()),"validation_mse":val_metrics["reconstruction_mse"],
          "validation_explained_variance":val_metrics["explained_variance"],"validation_mean_l0":val_metrics["mean_l0"],"validation_dead_features":val_metrics["dead_features"]})
        save({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"config":ckpt_config,
          "normalization":{"center":center,"scale":scale,"convention":NORMALIZATION_CONVENTION},
          "rows_since_fired":rows_since_fired.cpu(),"run_manifest_fingerprint":manifest["manifest_fingerprint"]})
    # Per-feature activation scale for steering strengths and matched controls. Uses every
    # outer SAE Training row (train + internal validation): rare features fire on too few
    # internal-validation rows for a stable max, and no other split is touched.
    model.eval(); state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    state["feature_stats"]={"split":"SAE Training (train + internal validation)",
                            **feature_activation_stats(model,torch.cat([train_n,val_n]),batch_size,device)}
    save(state)
    report={"status":"synthetic_or_real_input_sae_trained","checkpoint":str(checkpoint),"train_rows":len(train),"validation_rows":len(val),
      "config":training_config,"run_manifest_fingerprint":manifest["manifest_fingerprint"],
      "validation_metrics":metrics(model,val_n,batch_size,device),"history":history}
    (out/"training_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
