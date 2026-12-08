"""Export the learned SAE decoder dictionary separately from metadata."""
import json
from pathlib import Path
import torch

def export_dictionary(checkpoint_path, output_dir, top_contexts=None, feature_metadata=None):
    ckpt_path=Path(checkpoint_path)
    if not ckpt_path.exists(): raise FileNotFoundError(f"SAE checkpoint required: {ckpt_path}")
    ckpt=torch.load(ckpt_path,map_location="cpu",weights_only=False)
    state=ckpt["model"]
    # nn.Linear(dictionary_size, input_dim): each row in weight.T is a feature direction.
    decoder=state["decoder.weight"].detach().cpu().T.contiguous()
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    tensor_path=out/"decoder_directions.pt";torch.save(decoder,tensor_path)
    enc_bias=state["encoder.bias"].detach().cpu(); enc_weight=state["encoder.weight"].detach().cpu()
    ids=list(range(decoder.shape[0])); freq=(feature_metadata or {}).get("activation_frequency",[None]*len(ids))
    means=(feature_metadata or {}).get("mean_activation",[None]*len(ids)); maxima=(feature_metadata or {}).get("max_activation",[None]*len(ids))
    dead=(feature_metadata or {}).get("dead_features",[])
    metadata={"schema_version":1,"feature_count":len(ids),"input_dim":int(decoder.shape[1]),"layer":(feature_metadata or {}).get("layer"),
      "sae_checkpoint":str(ckpt_path),"sae_checkpoint_sha256":__import__('hashlib').sha256(ckpt_path.read_bytes()).hexdigest(),
      "decoder_tensor_file":tensor_path.name,"decoder_convention":"rows of decoder_directions.pt are unit-norm SAE feature decoder vectors; normalization uses one shared scalar scale, so each row is also the feature direction in raw residual space",
      "encoder_bias_available":True,"top_activating_contexts":top_contexts or {},"features":[]}
    for i in ids:
        norm=float(decoder[i].norm())
        metadata["features"].append({"feature_id":i,"decoder_l2_norm":norm,"activation_frequency":freq[i] if i<len(freq) else None,
          "mean_activation":means[i] if i<len(means) else None,"max_activation":maxima[i] if i<len(maxima) else None,
          "is_dead":i in dead,"encoder_bias":float(enc_bias[i]),"encoder_weight_l2_norm":float(enc_weight[i].norm())})
    (out/"feature_dictionary.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return metadata
