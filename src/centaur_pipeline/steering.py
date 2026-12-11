"""SAE latent interventions implemented as residual-stream forward hooks."""
from __future__ import annotations
import torch

RANDOM_DIRECTION_NORM_ATOL = 1e-4

def random_unit_direction(dim, seed):
    """Seeded unit vector in residual space (float64 on CPU, so it is identical on any device)."""
    gen=torch.Generator().manual_seed(int(seed))
    v=torch.randn(int(dim),generator=gen,dtype=torch.float64)
    return v/v.norm()

def _random_direction_with_matched_realized_norm(x, target_norm, direction):
    """Match the post-cast residual norm while keeping the seeded direction fixed.

    Low-precision rounding can erase much of a small additive change. Search a
    scalar along the same direction, measuring every candidate after casting
    back to ``x.dtype``. If the dtype cannot represent a close match, fail
    closed rather than emit a mislabeled norm-matched control.
    """
    flat = x.reshape(-1, x.shape[-1])
    base = flat.to(torch.float64)
    desired = target_norm.reshape(-1, 1).to(device=base.device, dtype=torch.float64)
    direction = direction.reshape(1, -1).to(device=base.device, dtype=torch.float64)
    zero_rows = desired.squeeze(-1) == 0
    if torch.all(zero_rows):
        return x

    def candidate_at(scale):
        candidate = (base + desired * scale * direction).to(dtype=x.dtype)
        actual = (candidate.to(torch.float64) - base).norm(dim=-1, keepdim=True)
        return candidate, actual

    low = torch.zeros_like(desired)
    high = torch.ones_like(desired)
    _, high_norm = candidate_at(high)
    # A row whose initial direction is rounded away needs a larger pre-cast
    # displacement. This only adjusts the control, never the target activation.
    for _ in range(12):
        need_expand = (high_norm < desired) & ~zero_rows.unsqueeze(-1)
        if not torch.any(need_expand):
            break
        high = torch.where(need_expand, high * 2, high)
        _, high_norm = candidate_at(high)
    if torch.any((high_norm < desired - RANDOM_DIRECTION_NORM_ATOL) & ~zero_rows.unsqueeze(-1)):
        raise RuntimeError("Random-direction norm matching could not bracket the target after dtype casting")

    for _ in range(40):
        mid = (low + high) / 2
        _, mid_norm = candidate_at(mid)
        below = (mid_norm < desired) & ~zero_rows.unsqueeze(-1)
        low = torch.where(below, mid, low)
        high = torch.where((~below) & ~zero_rows.unsqueeze(-1), mid, high)

    low_candidate, low_norm = candidate_at(low)
    high_candidate, high_norm = candidate_at(high)
    use_low = (desired - low_norm).abs() <= (desired - high_norm).abs()
    matched = torch.where(use_low, low_candidate, high_candidate)
    matched_norm = torch.where(use_low, low_norm, high_norm)
    matched = torch.where(zero_rows.unsqueeze(-1), flat, matched)
    mismatch = (matched_norm - desired).abs().squeeze(-1)
    if torch.any(mismatch > RANDOM_DIRECTION_NORM_ATOL):
        bad = torch.nonzero(mismatch > RANDOM_DIRECTION_NORM_ATOL).flatten().tolist()
        errors = mismatch[bad].tolist()
        raise RuntimeError(
            "Random-direction realized residual norm differs from target by more "
            f"than {RANDOM_DIRECTION_NORM_ATOL:g} after {x.dtype} casting "
            f"(rows={bad}, absolute_errors={errors})"
        )
    return matched.reshape(x.shape)

def intervene_latent(sae, x, feature_ids, mode="amplify", strength=0.0, clamp_value=None, replacement=None,
                     normalization_center=None, normalization_scale=None, add_reference=None,
                     target_mode=None, direction_seed=None):
    """Modify chosen SAE latents and add decoder delta to original activation.

    Reconstruction error is preserved by h' = h + D(z' - z), after converting
    normalized SAE coordinates back into residual units with the saved scale.
    `strength` for amplify/suppress is a multiplicative factor, so a latent that
    is 0 in a context (top-k inactive) stays 0. `add` instead sets
    z'_i = z_i + strength * add_reference_i, where add_reference holds one
    held-out activation scale per target feature (e.g. its max or p99 from the
    checkpoint's feature_stats); it moves the residual even where the feature is
    off. clamp_floor sets z'_i = max(z_i, c_i): `clamp_value` is one value for
    all target features or one per feature (e.g. strength * max from feature_stats).

    `random_direction` is the same-size control for a target intervention: it computes
    the target's residual change with `target_mode` (and the other arguments), then
    replaces it, row by row, with a seeded random unit direction of the same L2 norm.

    The SAE math runs in the SAE's own dtype/device (float32 checkpoints) and
    the result is cast back to the activation's dtype (e.g. bf16 Minitaur
    hidden states), so mixed-precision models do not hit a dtype mismatch.
    """
    if mode in {"none","zero_strength"}:
        if strength!=0:raise ValueError("none/zero_strength control requires strength=0")
        return x
    if mode=="random_direction":
        if target_mode in {None,"random_direction","reconstruction_only","none","zero_strength"}:
            raise ValueError("random_direction needs the target's intervention mode as target_mode")
        if direction_seed is None:raise ValueError("random_direction requires direction_seed")
        target=intervene_latent(sae,x,feature_ids,target_mode,strength,clamp_value,replacement,
                                normalization_center,normalization_scale,add_reference)
        flat=x.reshape(-1,x.shape[-1]).double()
        # Intended pre-cast intervention norm is not the scientific target:
        # use the target's actual residual change after its own dtype cast.
        target_norm=(target.reshape(-1,x.shape[-1]).double()-flat).norm(dim=-1,keepdim=True)
        u=random_unit_direction(x.shape[-1],direction_seed).to(flat.device)
        return _random_direction_with_matched_realized_norm(x,target_norm,u)
    orig_shape=x.shape;orig_dtype=x.dtype
    param=next(sae.parameters());h=x.reshape(-1,x.shape[-1]).to(device=param.device,dtype=param.dtype)
    center=torch.zeros(h.shape[-1],device=h.device,dtype=h.dtype) if normalization_center is None else normalization_center.to(h)
    scale=torch.ones(h.shape[-1],device=h.device,dtype=h.dtype) if normalization_scale is None else normalization_scale.to(h)
    xn=(h-center)/scale;z=sae.encode(xn)
    if mode=="reconstruction_only":  # splice-in check: whole residual replaced by the SAE reconstruction; no feature IDs
        return (center+scale*sae.decode(z)).reshape(orig_shape).to(device=x.device,dtype=orig_dtype)
    znew=z.clone(); ids=torch.as_tensor(feature_ids,dtype=torch.long,device=z.device)
    if ids.numel()==0:raise ValueError("At least one target feature is required")
    if torch.any(ids<0) or torch.any(ids>=z.shape[-1]):raise IndexError("Feature ID is out of bounds")
    if mode=="amplify":znew[:,ids]=z[:,ids]*(1.0+float(strength))
    elif mode=="suppress":znew[:,ids]=z[:,ids]*(1.0-float(strength))
    elif mode=="add":
        if add_reference is None:raise ValueError("add requires add_reference (per-feature activation scale)")
        ref=torch.as_tensor(add_reference,device=z.device,dtype=z.dtype).reshape(-1)
        if ref.numel()!=ids.numel():raise ValueError("add_reference needs one value per target feature")
        if not torch.all(torch.isfinite(ref)) or torch.any(ref<=0):raise ValueError("add_reference values must be finite and positive")
        znew[:,ids]=z[:,ids]+float(strength)*ref
    elif mode in {"ablate","suppress_to_zero"}:znew[:,ids]=0
    elif mode=="clamp_floor":
        if clamp_value is None:raise ValueError("clamp_floor requires clamp_value (one value or one per feature)")
        c=torch.as_tensor(clamp_value,device=z.device,dtype=z.dtype).reshape(-1)
        if c.numel()==1:c=c.expand(ids.numel())
        if c.numel()!=ids.numel():raise ValueError("clamp_value needs one value or one value per target feature")
        if not torch.all(torch.isfinite(c)):raise ValueError("clamp_value must be finite")
        znew[:,ids]=torch.maximum(z[:,ids],c)
    elif mode=="replace":
        if replacement is None:raise ValueError("replace requires replacement latent values")
        znew[:,ids]=torch.as_tensor(replacement,device=z.device,dtype=z.dtype)
    else:raise ValueError(f"Unknown intervention mode: {mode}")
    delta=scale*(sae.decode(znew)-sae.decode(z))
    # Add the delta in the original precision so untouched coordinates of x are
    # returned bit-for-bit (no float32 round-trip on the unmodified residual).
    return x+delta.reshape(orig_shape).to(device=x.device,dtype=orig_dtype)

class SAESteeringHook:
    """Intervene at `token_index` of the layer output.

    `apply_on_call=None` intervenes on every forward pass. An integer n intervenes
    only on the n-th (0-based) call through the selected decoder block. Call
    numbers are supplied by the runner from the prompt chunk count and token
    branch position, then checked after scoring.
    """
    def __init__(self,model,layer_index,sae,feature_ids,mode="amplify",strength=0.0,token_index=-1,apply_on_call=None,**kwargs):
        if apply_on_call is not None and apply_on_call<0:raise ValueError("apply_on_call must be None or >= 0")
        self.model=model;self.layer_index=layer_index;self.sae=sae;self.feature_ids=feature_ids
        self.mode=mode;self.strength=strength;self.token_index=token_index;self.apply_on_call=apply_on_call
        self.calls=0;self.applied=False;self.applied_calls=[];self.kwargs=kwargs;self.handle=None
        self.last_delta_l2=None   # mean L2 norm of the residual change at the intervened position
    def __enter__(self):
        blocks=getattr(getattr(self.model,"model",None),"layers",None)
        if blocks is None:raise TypeError("Model must expose model.model.layers")
        if not 0<=self.layer_index<len(blocks):raise IndexError("layer_index out of range")
        def hook(_module,_inputs,output):
            call=self.calls;self.calls+=1
            if self.apply_on_call is not None and call!=self.apply_on_call:return output
            hidden=output[0] if isinstance(output,tuple) else output
            idx=self.token_index if self.token_index>=0 else hidden.shape[1]+self.token_index
            if not 0<=idx<hidden.shape[1]:raise IndexError("token_index out of range for this forward pass")
            changed=hidden.clone();changed[:,idx,:]=intervene_latent(self.sae,hidden[:,idx,:],self.feature_ids,
                self.mode,self.strength,**self.kwargs)
            self.last_delta_l2=float((changed[:,idx,:].float()-hidden[:,idx,:].float()).norm(dim=-1).mean())
            self.applied=True;self.applied_calls.append(call)
            return (changed,*output[1:]) if isinstance(output,tuple) else changed
        self.handle=blocks[self.layer_index].register_forward_hook(hook);return self
    def __exit__(self,exc_type,exc,tb):
        if self.handle is not None:self.handle.remove();self.handle=None
        return False

    def assert_applied_once(self, expected_call):
        if self.applied_calls != [expected_call]:
            raise RuntimeError(f"Steering hook must apply exactly once at call {expected_call}; "
                               f"observed {self.applied_calls} across {self.calls} calls")
