"""models.py - RETFound / ViT-L / CNN backbones + 20 grouped MLP heads for MuReD.

Pipeline: encoder -> pooled features [B, D] -> GroupedMLPHeads -> raw logits [B, 20].
Adaptation methods: 'frozen' (heads only), 'lora', 'dora' (PEFT on q_proj/v_proj
only), 'full_ft'.

Typical use:
    model = build_model('retfound', 'lora', weights_path='/kaggle/input/.../RETFound.pth')
    set_grad_checkpointing(model, True)
    groups = param_groups(model, head_lr=1e-3, adapter_lr=5e-4, weight_decay=0.05)
    opt = torch.optim.AdamW(groups)
"""
from __future__ import annotations

import math
import os
import types
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from torch.utils.checkpoint import checkpoint

N_LABELS = 20
METHODS = ("frozen", "lora", "dora", "full_ft")

# Checkpoint key prefixes dropped before the strict load. RETFound's released file is the full
# MAE (encoder + decoder), so the decoder and mask token are expected and ignored; any other
# unexpected key still raises.
_HEAD_PREFIXES = ("head.",)
_MAE_PREFIXES = ("head.", "decoder_", "mask_token")

# name -> timm model id, kind, needs local weights file, default prefixes to drop
_BACKBONES: Dict[str, dict] = {
    "retfound": dict(timm="vit_large_patch16_224", kind="vit", local_only=True, drop=_MAE_PREFIXES),
    "vit_l_mae_in1k": dict(timm="vit_large_patch16_224.mae", kind="vit", local_only=False, drop=_MAE_PREFIXES),
    "densenet161": dict(timm="densenet161.tv_in1k", kind="cnn", local_only=False, drop=_HEAD_PREFIXES),
    "resnet50": dict(timm="resnet50.tv_in1k", kind="cnn", local_only=False, drop=_HEAD_PREFIXES),
}


# --------------------------------------------------------------------------- heads
class GroupedMLPHeads(nn.Module):
    """n_labels independent MLP heads Linear(D,h) -> GELU -> Dropout -> Linear(h,1).

    Parameters are stacked: w1 [L,D,h], b1 [L,h], w2 [L,h,1], b2 [L,1]; the forward
    pass is two einsums. Init matches nn.Linear (U(-1/sqrt(fan_in), 1/sqrt(fan_in))
    for weights and biases, independently per head). Returns float32 logits [B, L].
    """

    def __init__(self, D: int, n_labels: int = N_LABELS, hidden: int = 128, p: float = 0.1):
        super().__init__()
        self.D, self.n_labels, self.hidden = D, n_labels, hidden
        self.w1 = nn.Parameter(torch.empty(n_labels, D, hidden))
        self.b1 = nn.Parameter(torch.empty(n_labels, hidden))
        self.w2 = nn.Parameter(torch.empty(n_labels, hidden, 1))
        self.b2 = nn.Parameter(torch.empty(n_labels, 1))
        self.act = nn.GELU()
        self.drop = nn.Dropout(p)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # kaiming_uniform_(a=sqrt(5)) in nn.Linear gives bound = 1/sqrt(fan_in)
        bound1, bound2 = 1.0 / math.sqrt(self.D), 1.0 / math.sqrt(self.hidden)
        nn.init.uniform_(self.w1, -bound1, bound1)
        nn.init.uniform_(self.b1, -bound1, bound1)
        nn.init.uniform_(self.w2, -bound2, bound2)
        nn.init.uniform_(self.b2, -bound2, bound2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 2 and x.shape[1] == self.D, f"expected [B,{self.D}], got {tuple(x.shape)}"
        x = x.to(self.w1.dtype)
        h = torch.einsum("bd,ldh->blh", x, self.w1) + self.b1        # [B,L,h]
        h = self.drop(self.act(h))
        out = torch.einsum("blh,lho->blo", h, self.w2) + self.b2     # [B,L,1]
        out = out.squeeze(-1).float()
        assert out.shape == (x.shape[0], self.n_labels), tuple(out.shape)
        return out


# ------------------------------------------------------------------ backbone loading
def _create_encoder(timm_name: str, pretrained: bool) -> nn.Module:
    """Create a timm encoder without classifier. ViTs keep the final `norm` layer
    (global_pool='token' so timm does not move it into fc_norm)."""
    if "vit" in timm_name:
        return timm.create_model(timm_name, pretrained=pretrained, num_classes=0, global_pool="token")
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=0)


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # MAE checkpoints often pickle an argparse.Namespace under 'args'; this is your own file.
        return torch.load(path, map_location="cpu", weights_only=False)


def _load_weights_strict(model: nn.Module, path: str, drop_prefixes: Sequence[str]) -> None:
    """Load a checkpoint (optionally under 'model'/'state_dict'), drop classifier keys,
    print missing/unexpected keys, raise on unexpected (and on missing keys other than
    the final `norm.*`)."""
    ckpt = _torch_load(path)
    sd = ckpt
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                sd = ckpt[key]
                break
    assert isinstance(sd, dict), f"unrecognised checkpoint structure in {path}"
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    prefixes = tuple(drop_prefixes)
    dropped = [k for k in sd if prefixes and k.startswith(prefixes)]
    sd = {k: v for k, v in sd.items() if k not in set(dropped)}
    res = model.load_state_dict(sd, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    print(f"[load_backbone] {os.path.basename(path)}: {len(sd)} tensors loaded, "
          f"dropped {len(dropped)} {dropped[:4]}, missing {len(missing)} {missing[:10]}, "
          f"unexpected {len(unexpected)} {unexpected[:10]}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint ({len(unexpected)}): {unexpected[:20]}. "
                           f"If they are keys you want to ignore, pass them via drop_prefixes.")
    bad_missing = [k for k in missing if not k.startswith("norm.")]
    if bad_missing:
        raise RuntimeError(f"Missing keys not covered by the checkpoint ({len(bad_missing)}): {bad_missing[:20]}")
    if missing:
        warnings.warn(f"final norm not in checkpoint, left at its initialisation: {missing}")


def load_backbone(name: str, weights_path: Optional[str] = None, *, random_init: bool = False,
                  drop_prefixes: Optional[Sequence[str]] = None) -> Tuple[nn.Module, int, str]:
    """Return (encoder, feature_dim, kind) with kind in {'vit','cnn'}.

    'retfound' requires weights_path (state dict, maybe under key 'model'); the other
    names download ImageNet weights via timm unless a local weights_path is given.
    random_init=True skips all weights (tests / smoke runs only).
    drop_prefixes: checkpoint keys to ignore; default per backbone (ViTs: head.*, decoder_*,
    mask_token; CNNs: head.*). Everything else unexpected raises.
    """
    if name not in _BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {sorted(_BACKBONES)}")
    spec = _BACKBONES[name]
    if drop_prefixes is None:
        drop_prefixes = spec["drop"]
    if spec["local_only"] and weights_path is None and not random_init:
        raise ValueError(f"{name} needs weights_path (RETFound checkpoint file)")
    use_hub = (not spec["local_only"]) and weights_path is None and not random_init
    enc = _create_encoder(spec["timm"], pretrained=use_hub)
    if weights_path is not None and not random_init:
        _load_weights_strict(enc, weights_path, drop_prefixes)
    return enc, int(enc.num_features), spec["kind"]


# ------------------------------------------------------------------------ qkv split
def _split_attn_forward(self, x, attn_mask=None, is_causal=False):
    """Attention forward using separate q/k/v projections (replaces timm's fused qkv)."""
    B, N, C = x.shape
    H = self.num_heads
    q = self.q_proj(x).reshape(B, N, H, -1).transpose(1, 2)
    k = self.k_proj(x).reshape(B, N, H, -1).transpose(1, 2)
    v = self.v_proj(x).reshape(B, N, H, -1).transpose(1, 2)
    q_norm, k_norm = getattr(self, "q_norm", None), getattr(self, "k_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    if k_norm is not None:
        k = k_norm(k)
    p = float(getattr(self.attn_drop, "p", 0.0)) if self.training else 0.0
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=p, is_causal=is_causal)
    x = x.transpose(1, 2).reshape(B, N, -1)
    norm = getattr(self, "norm", None)
    if norm is not None:
        x = norm(x)
    x = self.proj(x)
    return self.proj_drop(x)


@torch.no_grad()
def split_qkv(vit: nn.Module, atol: float = 1e-5, verify: bool = True, seed: int = 0) -> nn.Module:
    """Replace every block's fused `qkv` Linear by q_proj/k_proj/v_proj (weights and biases
    copied from the slices) and patch the attention forward. Idempotent.

    verify: compares vit.forward_features before/after on a random input and asserts
    max |diff| < atol. The comparison runs in float64 (module cast there and back
    losslessly) so the bound tests the slicing logic, not float32 rounding noise.
    """
    blocks = list(vit.blocks)
    if all(hasattr(b.attn, "q_proj") for b in blocks):
        return vit
    assert not any(hasattr(b.attn, "q_proj") for b in blocks), "partially split model"

    def run64(x: torch.Tensor) -> torch.Tensor:
        dt = next(vit.parameters()).dtype
        vit.double()
        try:
            return vit.forward_features(x.double()).clone()
        finally:
            vit.to(dt)

    if verify:
        was_training = vit.training
        vit.eval()
        dev = next(vit.parameters()).device
        size = getattr(vit.patch_embed, "img_size", (224, 224))
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(2, 3, *size, generator=gen).to(dev)
        ref = run64(x)

    for blk in blocks:
        attn = blk.attn
        W, b = attn.qkv.weight, attn.qkv.bias
        C = attn.qkv.in_features
        assert attn.qkv.out_features == 3 * C and W.shape == (3 * C, C)
        for i, nm in enumerate(("q_proj", "k_proj", "v_proj")):
            lin = nn.Linear(C, C, bias=b is not None, device=W.device, dtype=W.dtype)
            lin.weight.copy_(W[i * C:(i + 1) * C])
            if b is not None:
                lin.bias.copy_(b[i * C:(i + 1) * C])
            setattr(attn, nm, lin)
        del attn.qkv
        attn.forward = types.MethodType(_split_attn_forward, attn)

    if verify:
        out = run64(x)
        assert out.shape == ref.shape
        diff = (out - ref).abs().max().item()
        assert diff < atol, f"split_qkv changed the output: max abs diff {diff:.3e} >= {atol:.0e}"
        vit.train(was_training)
        print(f"[split_qkv] {len(blocks)} blocks split, max abs diff {diff:.2e}")
    return vit


# ------------------------------------------------------------------ classifier model
class Classifier(nn.Module):
    """encoder + GroupedMLPHeads. forward(x) -> logits [B, n_labels]."""

    def __init__(self, encoder: nn.Module, heads: GroupedMLPHeads, kind: str, backbone: str, method: str):
        super().__init__()
        assert kind in ("vit", "cnn") and method in METHODS
        self.encoder, self.heads = encoder, heads
        self.kind, self.backbone, self.method = kind, backbone, method
        self.feat_dim = heads.D

    def train(self, mode: bool = True):
        super().train(mode)
        if self.method == "frozen":
            self.encoder.eval()  # frozen encoder never changes (BN stats / dropout)
        return self

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "vit":
            tokens = self.encoder.forward_features(x)                    # [B, P+N, D], after final norm
            P = getattr(self.encoder, "num_prefix_tokens", 1)
            return tokens[:, P:].float().mean(dim=1)                     # mean of patch tokens
        fmap = self.encoder.forward_features(x)                          # [B, D, h, w]
        return fmap.float().mean(dim=(2, 3))                             # global average pool

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled float32 features [B, D] (no grad for the frozen method)."""
        assert x.ndim == 4 and x.shape[1] == 3, f"expected [B,3,H,W], got {tuple(x.shape)}"
        if self.method == "frozen":
            with torch.no_grad():
                feats = self._encode(x)
        else:
            feats = self._encode(x)
        assert feats.shape == (x.shape[0], self.feat_dim), tuple(feats.shape)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heads(self.forward_features(x))

    def param_report(self) -> Dict[str, float]:
        """total / trainable / fraction plus adapter (trainable encoder params: LoRA A/B and
        DoRA magnitudes, or the whole encoder for full_ft) and head counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        adapter = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        head = sum(p.numel() for p in self.heads.parameters() if p.requires_grad)
        assert adapter + head == trainable
        return dict(total=total, trainable=trainable, fraction=trainable / total, adapter=adapter, head=head)


def build_model(backbone: str, method: str, lora_r: int = 16, lora_alpha: int = 32,
                lora_dropout: float = 0.1, *, weights_path: Optional[str] = None,
                n_labels: int = N_LABELS, head_hidden: int = 128, head_dropout: float = 0.1,
                seed: Optional[int] = 0, verify_split: bool = True, random_init: bool = False,
                drop_prefixes: Optional[Sequence[str]] = None) -> Classifier:
    """Build backbone + heads and apply the adaptation method. Returned on CPU, train mode.

    seed: torch.manual_seed before head and adapter initialisation (None = leave RNG alone).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    enc, D, kind = load_backbone(backbone, weights_path, random_init=random_init, drop_prefixes=drop_prefixes)
    if method in ("lora", "dora") and kind != "vit":
        raise ValueError(f"{method} targets q_proj/v_proj and needs a ViT backbone, got {backbone}")

    if method in ("lora", "dora"):
        split_qkv(enc, verify=verify_split)
    for p in enc.parameters():
        p.requires_grad = method == "full_ft"

    if seed is not None:
        torch.manual_seed(seed)
    heads = GroupedMLPHeads(D, n_labels, head_hidden, head_dropout)

    if method in ("lora", "dora"):
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         target_modules=["q_proj", "v_proj"], bias="none", use_dora=(method == "dora"))
        enc = inject_adapter_in_model(cfg, enc)
        bad = [n for n, p in enc.named_parameters() if p.requires_grad and "lora_" not in n]
        assert not bad, f"non-adapter encoder params are trainable: {bad[:5]}"
        assert any(p.requires_grad for p in enc.parameters()), "no adapter parameters were created"
    if method == "frozen":
        enc.eval()

    model = Classifier(enc, heads, kind, backbone, method)
    rep = model.param_report()
    print(f"[build_model] {backbone}/{method}: total {rep['total']:,} trainable {rep['trainable']:,} "
          f"({100 * rep['fraction']:.2f}%) adapter {rep['adapter']:,} head {rep['head']:,}")
    return model


# ------------------------------------------------------------- gradient checkpointing
def _ckpt_block_forward(self, *args, **kwargs):
    if self._gc_enabled and torch.is_grad_enabled():
        return checkpoint(self._gc_orig_forward, *args, use_reentrant=False, **kwargs)
    return self._gc_orig_forward(*args, **kwargs)


def set_grad_checkpointing(model: Classifier, enable: bool = True) -> None:
    """Per-block activation checkpointing for ViTs (non-reentrant, so it also works when the
    block input does not require grad, e.g. frozen patch embedding + LoRA). Own
    implementation instead of timm's flag, which may use reentrant checkpointing.
    CNNs are ignored (BatchNorm statistics would be updated twice on recompute)."""
    if model.kind != "vit":
        if enable:
            warnings.warn("set_grad_checkpointing is only implemented for ViT backbones; ignored")
        return
    model.encoder.set_grad_checkpointing(False)  # make sure timm's own mechanism stays off
    for blk in model.encoder.blocks:
        if not hasattr(blk, "_gc_orig_forward"):
            blk._gc_orig_forward = blk.forward
            blk.forward = types.MethodType(_ckpt_block_forward, blk)
        blk._gc_enabled = bool(enable)


# ------------------------------------------------------------------- optimiser groups
def _no_decay(name: str, p: torch.Tensor) -> bool:
    leaf = name.split(".")[-1]
    return (p.ndim <= 1 or leaf == "bias" or leaf in ("b1", "b2", "cls_token", "pos_embed")
            or "lora_magnitude_vector" in name)


def param_groups(model: Classifier, head_lr: float, adapter_lr: float, weight_decay: float) -> List[dict]:
    """AdamW groups over trainable params: heads at head_lr, trainable encoder params
    (adapters / full_ft encoder) at adapter_lr; no weight decay on biases, norms,
    cls_token/pos_embed and DoRA magnitudes. Each group has a 'name' key."""
    buckets: Dict[str, List[torch.Tensor]] = {k: [] for k in
                                              ("head_decay", "head_no_decay", "adapter_decay", "adapter_no_decay")}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        which = "head" if n.startswith("heads.") else "adapter"
        buckets[f"{which}_{'no_decay' if _no_decay(n, p) else 'decay'}"].append(p)
    lrs = {"head": head_lr, "adapter": adapter_lr}
    groups = [dict(params=ps, lr=lrs[k.split("_")[0]], weight_decay=0.0 if "no_decay" in k else weight_decay, name=k)
              for k, ps in buckets.items() if ps]
    n_grouped = sum(p.numel() for g in groups for p in g["params"])
    assert n_grouped == model.param_report()["trainable"], "param_groups lost or duplicated parameters"
    return groups


# ------------------------------------------------------------------- save / load
def _persist_names(model: Classifier) -> List[str]:
    """Trainable params, plus encoder buffers for full_ft (e.g. BatchNorm running stats)."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if model.method == "full_ft":
        trainable |= {n for n, _ in model.named_buffers() if n.startswith("encoder.")}
    return sorted(trainable)


def save_trainable(model: Classifier, path: str) -> None:
    """Save only adapter + head weights (atomic write)."""
    sd = model.state_dict()
    names = _persist_names(model)
    state = {n: sd[n].detach().cpu().clone() for n in names}
    meta = dict(backbone=model.backbone, method=model.method, n_tensors=len(state), version=1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(dict(state=state, meta=meta), tmp)
    os.replace(tmp, path)


def load_trainable(model: Classifier, path: str) -> None:
    """Load weights written by save_trainable into a model built with the same config."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    meta, state = blob["meta"], blob["state"]
    if (meta["backbone"], meta["method"]) != (model.backbone, model.method):
        raise ValueError(f"checkpoint is {meta['backbone']}/{meta['method']}, "
                         f"model is {model.backbone}/{model.method}")
    expected = set(_persist_names(model))
    if expected != set(state):
        raise ValueError(f"key mismatch: missing {sorted(expected - set(state))[:5]}, "
                         f"unexpected {sorted(set(state) - expected)[:5]}")
    res = model.load_state_dict(state, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
