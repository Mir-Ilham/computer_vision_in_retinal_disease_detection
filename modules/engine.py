"""engine.py - resumable per-fold training / OOF prediction for the RETFound PEFT study.

Public API
----------
make_run_id(config)                          -> deterministic readable id, e.g. retfound_lora_bce_lr2e-4_s0
run_fold(config, fold, out_root)             -> trains one fold, writes out_root/<run_id>/fold<k>/...
run_experiment(configs, folds, out_root, time_budget_hours)

Config keys (defaults in DEFAULTS)
----------------------------------
required : backbone, method ('frozen' | 'lora' | 'dora' | 'full' ...), loss, cache_dir, folds_path,
           lr (adapter / encoder LR; not needed for method='frozen', where head_lr is used)
optional : loss_hp (dict passed to build_loss, e.g. {"eps": 2}, {"tau": 0.5}; lp_ros also takes
           "ratio"), head_lr=1e-3, weight_decay=0.05, epochs=30, warmup_epochs=3, patience=5,
           batch_size=32, micro_batch (<= batch_size, divides it; gradient accumulation fills the rest),
           seed=0, grad_clip=1.0 (None disables), amp=True, grad_ckpt (auto: ViT + non-frozen),
           lora_r/lora_alpha/lora_dropout, head_hidden/head_dropout, weights_path, features_path
           (frozen only), build_kwargs (extra kwargs for models.build_model), num_workers=2,
           mp_context, mmap=False, smoke_subset (int: use a tiny seeded subset of each split),
           keep_last=False, verbose=True, tag (free text appended to run_id).

Output per fold (out_root/<run_id>/fold<k>/): config.json, history.csv, best_trainable.pt,
oof_logits.npy [n_test, 20] float32, oof_idx.npy [n_test] int64 (global image index, ascending),
stats.json (written last = "fold finished" marker). While running: last.pt (deleted at the end).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import nn

import metrics as M

warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*before.*optimizer.step.*")

N_LABELS = 20

DEFAULTS: Dict[str, Any] = dict(
    method="lora", loss="bce", loss_hp={}, lr=None, head_lr=1e-3, weight_decay=0.05,
    epochs=30, warmup_epochs=3, patience=5, batch_size=32, micro_batch=32, eval_batch_size=None,
    seed=0, grad_clip=1.0, amp=True, grad_ckpt=None, lora_r=16, lora_alpha=32, lora_dropout=0.1,
    head_hidden=128, head_dropout=0.1, weights_path=None, features_path=None, build_kwargs={},
    num_workers=2, mp_context=None, mmap=False, smoke_subset=None, keep_last=False, verbose=True,
    tag=None,
)
# keys whose change makes a resume invalid (micro_batch / workers / paths may change after an OOM)
HPARAM_KEYS = ("backbone", "method", "loss", "loss_hp", "lr", "head_lr", "weight_decay", "epochs",
               "warmup_epochs", "patience", "batch_size", "seed", "grad_clip", "lora_r", "lora_alpha",
               "lora_dropout", "head_hidden", "head_dropout", "smoke_subset")
_DONE_FILES = ("oof_logits.npy", "oof_idx.npy", "history.csv", "config.json", "best_trainable.pt",
               "stats.json")


def _log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- config / run id
def _merge(config: Dict[str, Any]) -> Dict[str, Any]:
    """Defaults + user config, validated."""
    cfg = {**DEFAULTS, **config}
    for k in ("backbone", "method", "loss", "cache_dir", "folds_path"):
        if cfg.get(k) in (None, ""):
            raise ValueError(f"config is missing required key '{k}'")
    if cfg["method"] != "frozen" and cfg["lr"] is None:
        raise ValueError("config needs 'lr' (adapter/encoder learning rate) unless method == 'frozen'")
    cfg["loss_hp"] = dict(cfg["loss_hp"] or {})
    if cfg["micro_batch"] is None or cfg["micro_batch"] > cfg["batch_size"]:
        cfg["micro_batch"] = cfg["batch_size"]
    if cfg["batch_size"] % cfg["micro_batch"] != 0:
        raise ValueError(f"micro_batch {cfg['micro_batch']} must divide batch_size {cfg['batch_size']}")
    return cfg


def _sci(x: float) -> str:
    """2e-4 -> '2e-4', 1.5e-4 -> '1.5e-4'."""
    x = float(x)
    return "0" if x == 0 else np.format_float_scientific(x, trim="-", exp_digits=1)


def _plain(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return format(v, "g") if isinstance(v, float) else str(v)


def make_run_id(config: Dict[str, Any]) -> str:
    """Deterministic, readable run id (fold is NOT part of it; folds are sub-directories).

    <backbone>_<method>_<loss[-hp...]>_lr<lr>_s<seed>[_hlr<head_lr>][_r<lora_r>][_<tag>]
    e.g. retfound_lora_bce_lr2e-4_s0, retfound_dora_poly1-eps2_lr1e-4_s0, retfound_frozen_bce_lr1e-3_s0
    (for method 'frozen' the lr shown is the head LR).
    """
    cfg = _merge_light(config)
    loss = cfg["loss"] + "".join(f"-{k}{_plain(v)}" for k, v in sorted(cfg["loss_hp"].items()))
    lr = cfg["head_lr"] if cfg["method"] == "frozen" else cfg["lr"]
    parts = [str(cfg["backbone"]), str(cfg["method"]), loss, f"lr{_sci(lr)}", f"s{cfg['seed']}"]
    if cfg["method"] != "frozen" and float(cfg["head_lr"]) != DEFAULTS["head_lr"]:
        parts.append(f"hlr{_sci(cfg['head_lr'])}")
    if cfg["method"] in ("lora", "dora") and int(cfg["lora_r"]) != DEFAULTS["lora_r"]:
        parts.append(f"r{int(cfg['lora_r'])}")
    if cfg.get("tag"):
        parts.append(str(cfg["tag"]))
    return re.sub(r"[^A-Za-z0-9._+-]", "-", "_".join(parts))


def _merge_light(config: Dict[str, Any]) -> Dict[str, Any]:
    """Like _merge but without requiring cache_dir/folds_path (id only needs the run identity)."""
    cfg = {**DEFAULTS, **config}
    cfg["loss_hp"] = dict(cfg["loss_hp"] or {})
    if cfg["method"] != "frozen" and cfg["lr"] is None:
        raise ValueError("config needs 'lr' unless method == 'frozen'")
    return cfg


def _json_safe(o: Any) -> Any:
    return json.loads(json.dumps(o, default=str))


def _hparams(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return _json_safe({k: cfg.get(k) for k in HPARAM_KEYS})


# --------------------------------------------------------------------------- atomic IO
def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_np_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _write_history(path: Path, rows: List[Dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _is_done(fold_dir: Path) -> bool:
    return all((fold_dir / f).exists() for f in _DONE_FILES)


# --------------------------------------------------------------------------- components
class _HeadsOnly(nn.Module):
    """Frozen-encoder case: the model is just the grouped heads applied to cached features [B, D]."""

    kind = "frozen"

    def __init__(self, heads: nn.Module):
        super().__init__()
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 2, f"expected cached features [B, D], got {tuple(x.shape)}"
        return self.heads(x)


@dataclass
class _Parts:
    model: nn.Module
    loss_fn: nn.Module
    groups: List[dict]
    make_train_loader: Callable[[int], Any]
    val_loader: Any
    test_loader: Any
    labels: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    save_best: Callable[[Path], None]
    load_best: Callable[[Path], None]
    extra_stats: Dict[str, Any]


def _subsample(idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, size=n, replace=False))


def _build_parts(cfg: Dict[str, Any], fold: int) -> _Parts:
    """Data, loaders, loss, model and optimiser groups for one fold (imports project modules lazily)."""
    import data as data_mod
    import losses as losses_mod
    import models as models_mod

    seed = int(cfg["seed"])
    frozen = cfg["method"] == "frozen"
    images, labels, _ids = data_mod.load_cache(cfg["cache_dir"], mmap=bool(cfg["mmap"]))
    labels = np.asarray(labels, dtype=np.float32)
    n_img = labels.shape[0]
    assert labels.shape == (n_img, N_LABELS) and images.shape[0] == n_img, (images.shape, labels.shape)

    train_idx, val_idx, test_idx = [np.asarray(a, dtype=np.int64)
                                    for a in data_mod.load_folds(cfg["folds_path"], fold)]
    if cfg["smoke_subset"]:
        n = int(cfg["smoke_subset"])
        train_idx = _subsample(train_idx, n, seed)
        val_idx = _subsample(val_idx, max(n // 4, 8), seed)
        test_idx = _subsample(test_idx, max(n // 4, 8), seed)
    for a, b in ((train_idx, val_idx), (train_idx, test_idx), (val_idx, test_idx)):
        assert np.intersect1d(a, b).size == 0, "train/val/test index sets overlap"
    assert max(train_idx.max(), val_idx.max(), test_idx.max()) < n_img

    counts, _priors, _posw = data_mod.label_stats(labels, train_idx)  # training portion only

    # ---- datasets / features
    if frozen:
        fpath = cfg["features_path"] or str(Path(cfg["cache_dir"]) / f"features_{cfg['backbone']}.npy")
        feats = np.load(fpath, mmap_mode="r")
        assert feats.ndim == 3 and feats.shape[0] == n_img, f"features {feats.shape} vs {n_img} images"
        feat_dim = int(feats.shape[-1])

        def make_ds(idx: np.ndarray, train: bool):
            return data_mod.FeatureDataset(feats, labels, idx, train=train, seed=seed)
    else:
        def make_ds(idx: np.ndarray, train: bool):
            return data_mod.RetinaDataset(images, labels, idx, train=train, seed=seed)

    mb = int(cfg["micro_batch"])
    eval_bs = int(cfg["eval_batch_size"] or 2 * mb)
    nw = 0 if frozen else int(cfg["num_workers"])
    common = dict(num_workers=nw, mp_context=cfg["mp_context"])

    # ---- loss and (for lp_ros) extended sampling set
    loss_name = cfg["loss"]
    hp = dict(cfg["loss_hp"])
    sampler_indices = None
    if loss_name == "lp_ros":
        ratio = float(hp.pop("ratio", 0.1))
        # lp_ros_indices takes the FULL label array plus the global training indices.
        ext = np.asarray(losses_mod.lp_ros_indices(labels, train_idx, ratio=ratio, seed=seed),
                         dtype=np.int64)
        assert ext.ndim == 1 and len(ext) >= len(train_idx) and np.isin(ext, train_idx).all(), \
            "lp_ros_indices must return global indices that all belong to the training split"
        sampler_indices = ext.tolist()
        loss_name = "bce"
    loss_fn = losses_mod.build_loss(loss_name, labels[train_idx], **hp)
    n_train_samples = len(sampler_indices) if sampler_indices is not None else len(train_idx)
    drop_last = n_train_samples > mb  # never drop everything; avoids size-1 BatchNorm batches

    train_ds = make_ds(train_idx, True)

    def make_train_loader(epoch: int):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        return data_mod.make_loader(train_ds, mb, True, sampler_indices=sampler_indices,
                                    seed=seed + 10007 * epoch, drop_last=drop_last, **common)

    val_loader = data_mod.make_loader(make_ds(val_idx, False), eval_bs, False, seed=seed,
                                      drop_last=False, **common)
    test_loader = data_mod.make_loader(make_ds(test_idx, False), eval_bs, False, seed=seed,
                                       drop_last=False, **common)

    # ---- model + optimiser groups
    if frozen:
        torch.manual_seed(seed)
        heads = models_mod.GroupedMLPHeads(feat_dim, N_LABELS, int(cfg["head_hidden"]),
                                           float(cfg["head_dropout"]))
        model: nn.Module = _HeadsOnly(heads)
        groups = [{"params": list(model.parameters()), "lr": float(cfg["head_lr"]),
                   "weight_decay": float(cfg["weight_decay"])}]

        def save_best(p: Path) -> None:
            _atomic_torch_save(model.state_dict(), p)

        def load_best(p: Path) -> None:
            model.load_state_dict(torch.load(p, map_location="cpu"))
    else:
        model = models_mod.build_model(
            cfg["backbone"], cfg["method"], lora_r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg["lora_dropout"]), weights_path=cfg["weights_path"], n_labels=N_LABELS,
            head_hidden=int(cfg["head_hidden"]), head_dropout=float(cfg["head_dropout"]), seed=seed,
            **dict(cfg["build_kwargs"]))
        use_ckpt = cfg["grad_ckpt"] if cfg["grad_ckpt"] is not None else getattr(model, "kind", "") == "vit"
        if use_ckpt:
            models_mod.set_grad_checkpointing(model, True)
        groups = models_mod.param_groups(model, float(cfg["head_lr"]), float(cfg["lr"]),
                                         float(cfg["weight_decay"]))

        def save_best(p: Path) -> None:
            models_mod.save_trainable(model, str(p))

        def load_best(p: Path) -> None:
            models_mod.load_trainable(model, str(p))

    in_groups = {id(p) for g in groups for p in g["params"]}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert in_groups == trainable and len(trainable) > 0, "optimiser groups must cover exactly the trainable params"

    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total_p = sum(p.numel() for p in model.parameters())
    extra = dict(trainable_params=int(n_train_p), total_params=int(n_total_p),
                 n_train=int(len(train_idx)), n_val=int(len(val_idx)), n_test=int(len(test_idx)),
                 n_train_samples_per_epoch=int(n_train_samples), train_counts=counts.tolist())
    return _Parts(model, loss_fn, groups, make_train_loader, val_loader, test_loader, labels,
                  train_idx, val_idx, test_idx, save_best, load_best, extra)


# --------------------------------------------------------------------------- train / eval
def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unpack(batch: Any):
    """(x, y, global_idx) with shape assertions."""
    x, y, gi = batch
    assert y.ndim == 2 and y.shape[1] == N_LABELS and x.shape[0] == y.shape[0] == len(gi), \
        f"bad batch shapes x{tuple(x.shape)} y{tuple(y.shape)} idx{len(gi)}"
    assert x.ndim in (2, 4), f"x must be [B,D] features or [B,3,H,W] images, got {tuple(x.shape)}"
    if x.ndim == 4:
        assert x.shape[1] == 3, f"expected 3 channels, got {tuple(x.shape)}"
    return x, y, gi


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _lr_lambda(warmup_steps: int, total_steps: int, min_ratio: float = 0.0) -> Callable[[int], float]:
    """Per-optimiser-step multiplier: linear warmup, then cosine decay to ``min_ratio``."""
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return fn


def _train_one_epoch(model: nn.Module, loader: Any, loss_fn: nn.Module, optimizer: torch.optim.Optimizer,
                     scheduler: Any, scaler: Any, device: torch.device, accum: int,
                     grad_clip: Optional[float], use_amp: bool) -> float:
    """One epoch with gradient accumulation (``accum`` micro-batches per optimiser step).

    The loss of each micro-batch is divided by the size of its accumulation group, so a last,
    shorter group still averages correctly. Returns the mean training loss per sample.
    """
    model.train()
    n_batches = len(loader)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    seen = 0
    for i, batch in enumerate(loader):
        x, y, _ = _unpack(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()
        group_size = min(accum, n_batches - (i // accum) * accum)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        assert logits.shape == y.shape, f"logits {tuple(logits.shape)} vs targets {tuple(y.shape)}"
        loss = loss_fn(logits.float(), y)  # loss in fp32
        scaler.scale(loss / group_size).backward()
        total += loss.detach() * x.shape[0]
        seen += x.shape[0]
        if (i + 1) % accum == 0 or i == n_batches - 1:
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
    mean_loss = float(total.item() / max(seen, 1))
    if not math.isfinite(mean_loss):
        raise FloatingPointError("non-finite training loss")
    return mean_loss


@torch.no_grad()
def _predict(model: nn.Module, loader: Any, device: torch.device, use_amp: bool):
    """Eval-mode logits [N, 20] float32 and the global image indices [N] in loader order."""
    model.eval()
    outs, idxs = [], []
    for batch in loader:
        x, _, gi = _unpack(batch)
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            lg = model(x)
        assert lg.ndim == 2 and lg.shape == (x.shape[0], N_LABELS), f"bad logits {tuple(lg.shape)}"
        outs.append(lg.float().cpu())
        idxs.append(torch.as_tensor(gi).cpu())
    logits = torch.cat(outs).numpy().astype(np.float32)
    idx = torch.cat(idxs).numpy().astype(np.int64)
    if not np.isfinite(logits).all():
        raise FloatingPointError("non-finite logits at evaluation")
    return logits, idx


def _model_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Trainable parameters + buffers (BatchNorm stats) only; the frozen backbone is not stored."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}


def _load_model_state(model: nn.Module, sd: Dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(sd, strict=False)
    keep = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    assert not unexpected, f"unexpected keys in checkpoint: {unexpected[:3]}"
    assert not (set(missing) & keep), f"checkpoint lacks trainable keys: {sorted(set(missing) & keep)[:3]}"


def _val_score(val: float) -> float:
    return val if math.isfinite(val) else -1.0


# --------------------------------------------------------------------------- run_fold
def run_fold(config: Dict[str, Any], fold: int, out_root: Any) -> Dict[str, Any]:
    """Train + evaluate one fold; resumable and skipped when finished. Returns the stats dict
    (plus ``status`` in {'done', 'skipped'})."""
    cfg = _merge(config)
    run_id = make_run_id(cfg)
    fold_dir = Path(out_root) / run_id / f"fold{fold}"
    if _is_done(fold_dir):
        stats = json.loads((fold_dir / "stats.json").read_text())
        stats["status"] = "skipped"
        return stats
    fold_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = fold_dir / "last.pt", fold_dir / "best_trainable.pt"

    # config.json (refuse to resume with different hyper-parameters)
    cfg_path = fold_dir / "config.json"
    if cfg_path.exists() and last_path.exists():
        old = json.loads(cfg_path.read_text()).get("hparams")
        if old != _hparams(cfg):
            raise ValueError(f"{cfg_path} has different hyper-parameters than the current config; "
                             f"delete {fold_dir} to restart or restore the old config.")
    _atomic_write_text(cfg_path, json.dumps(
        {"run_id": run_id, "fold": fold, "hparams": _hparams(cfg), "config": _json_safe(cfg)}, indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    verbose = bool(cfg["verbose"])
    _seed_everything(int(cfg["seed"]))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    parts = _build_parts(cfg, fold)
    model = parts.model.to(device)
    loss_fn = parts.loss_fn.to(device)
    optimizer = torch.optim.AdamW(parts.groups, lr=float(cfg["head_lr"]),
                                  weight_decay=float(cfg["weight_decay"]))
    accum = int(cfg["batch_size"]) // int(cfg["micro_batch"])
    n_batches = len(parts.make_train_loader(0))
    steps_per_epoch = math.ceil(n_batches / accum)
    epochs = int(cfg["epochs"])
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(round(float(cfg["warmup_epochs"]) * steps_per_epoch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(warmup_steps, total_steps))
    scaler = _make_scaler(use_amp)
    if verbose:
        _log(f"[{run_id} fold{fold}] device={device.type} amp={use_amp} trainable="
             f"{parts.extra_stats['trainable_params']:,}/{parts.extra_stats['total_params']:,} "
             f"train={parts.extra_stats['n_train']} (x{n_batches} micro-batches, accum={accum}) "
             f"val={parts.extra_stats['n_val']} test={parts.extra_stats['n_test']}")

    # ---- state (fresh or resumed)
    state: Dict[str, Any] = dict(epoch=-1, history=[], best_ap=-float("inf"), best_epoch=-1,
                                 bad_epochs=0, stopped=False, peak_mem_mb=0.0, n_resumes=0)
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        _load_model_state(model, ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng_cpu"])
        if ck.get("rng_cuda") is not None and device.type == "cuda":
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        state = {k: ck[k] for k in state}
        state["n_resumes"] += 1
        del ck  # free the CPU copy of the optimiser/model state
        if state["best_epoch"] >= 0 and not best_path.exists():
            raise FileNotFoundError(f"{best_path} missing although last.pt records a best epoch")
        if verbose:
            _log(f"[{run_id} fold{fold}] resuming after epoch {state['epoch'] + 1}/{epochs} "
                 f"(best val AP {state['best_ap']:.4f} @ epoch {state['best_epoch'] + 1})")

    # ---- training loop
    for epoch in range(state["epoch"] + 1, epochs):
        if state["stopped"]:
            break
        t0 = time.time()
        train_loss = _train_one_epoch(model, parts.make_train_loader(epoch), loss_fn, optimizer, scheduler,
                                      scaler, device, accum, cfg["grad_clip"], use_amp)
        t1 = time.time()
        v_logits, v_idx = _predict(model, parts.val_loader, device, use_amp)
        v_y = parts.labels[v_idx]
        val_ap = M.mean_disease_ap(v_logits, v_y)
        val_loss = float(loss_fn(torch.from_numpy(v_logits).to(device), torch.from_numpy(v_y).to(device)).item())
        t2 = time.time()

        score = _val_score(val_ap)
        improved = score > state["best_ap"]
        if improved:
            state.update(best_ap=score, best_epoch=epoch, bad_epochs=0)
            parts.save_best(best_path)  # written before last.pt (see module notes)
        else:
            state["bad_epochs"] += 1
        state["stopped"] = state["bad_epochs"] >= int(cfg["patience"]) or epoch == epochs - 1
        if device.type == "cuda":
            state["peak_mem_mb"] = max(state["peak_mem_mb"], torch.cuda.max_memory_allocated() / 2**20)
        row: Dict[str, Any] = dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss, val_ap=val_ap,
                                   best=int(improved), bad_epochs=state["bad_epochs"],
                                   train_sec=t1 - t0, val_sec=t2 - t1, epoch_sec=t2 - t0,
                                   peak_mem_mb=state["peak_mem_mb"])
        for gi_, g in enumerate(optimizer.param_groups):
            row[f"lr_g{gi_}"] = g["lr"]
        state["history"].append(row)
        state["epoch"] = epoch
        _write_history(fold_dir / "history.csv", state["history"])
        _atomic_torch_save(dict(
            epoch=state["epoch"], history=state["history"], best_ap=state["best_ap"],
            best_epoch=state["best_epoch"], bad_epochs=state["bad_epochs"], stopped=state["stopped"],
            peak_mem_mb=state["peak_mem_mb"], n_resumes=state["n_resumes"],
            model=_model_state(model), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(), rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None), last_path)
        if verbose:
            _log(f"[{run_id} fold{fold}] ep {epoch + 1:>2}/{epochs} loss {train_loss:.4f} val_loss "
                 f"{val_loss:.4f} val_AP {val_ap:.4f} best {state['best_ap']:.4f}@{state['best_epoch'] + 1} "
                 f"bad {state['bad_epochs']}/{cfg['patience']} {t2 - t0:.1f}s"
                 + (f" peak {state['peak_mem_mb']:.0f}MB" if device.type == "cuda" else ""))

    assert state["best_epoch"] >= 0 and best_path.exists(), "no best checkpoint was written"
    del optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- best weights -> test fold
    parts.load_best(best_path)
    model.to(device)
    v_logits, v_idx = _predict(model, parts.val_loader, device, use_amp)
    reloaded_ap = M.mean_disease_ap(v_logits, parts.labels[v_idx])
    if abs(_val_score(reloaded_ap) - state["best_ap"]) > 2e-3:
        _log(f"[{run_id} fold{fold}] WARNING: reloaded best checkpoint gives val AP {reloaded_ap:.4f} "
             f"but {state['best_ap']:.4f} was recorded; check save_trainable/load_trainable.")
    t_logits, t_idx = _predict(model, parts.test_loader, device, use_amp)
    order = np.argsort(t_idx, kind="stable")
    t_idx, t_logits = t_idx[order], t_logits[order]
    assert np.array_equal(t_idx, np.sort(parts.test_idx)), "test predictions do not cover the test fold exactly once"
    assert t_logits.shape == (len(parts.test_idx), N_LABELS)
    _atomic_np_save(fold_dir / "oof_logits.npy", t_logits)
    _atomic_np_save(fold_dir / "oof_idx.npy", t_idx)

    hist = state["history"]
    peak = state["peak_mem_mb"]
    if device.type == "cuda":
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
    stats = dict(
        run_id=run_id, fold=int(fold), device=device.type, amp=use_amp, **parts.extra_stats,
        peak_gpu_mem_mb=float(peak), sec_per_epoch=float(np.mean([r["epoch_sec"] for r in hist])),
        epochs_run=len(hist), best_epoch=state["best_epoch"] + 1, best_val_ap=float(state["best_ap"]),
        best_val_ap_reloaded=float(reloaded_ap), early_stopped=bool(len(hist) < epochs),
        best_inner_val_ap=float(state["best_ap"]),
        total_train_sec=float(sum(r["epoch_sec"] for r in hist)), n_resumes=state["n_resumes"],
        accum_steps=accum, steps_per_epoch=steps_per_epoch)
    if verbose:
        _log(f"[{run_id} fold{fold}] trainable params {stats['trainable_params']:,}; peak GPU "
             f"{stats['peak_gpu_mem_mb']:.0f} MB; {stats['sec_per_epoch']:.1f} s/epoch; best epoch "
             f"{stats['best_epoch']} (val AP {stats['best_val_ap']:.4f})")
    _atomic_write_text(fold_dir / "stats.json", json.dumps(stats, indent=2))  # marks the fold as finished
    if not cfg["keep_last"] and last_path.exists():
        last_path.unlink()
    stats["status"] = "done"
    return stats


# --------------------------------------------------------------------------- run_experiment
def run_experiment(configs: Sequence[Dict[str, Any]], folds: Sequence[int], out_root: Any,
                   time_budget_hours: Optional[float] = None, safety_margin_minutes: float = 10.0,
                   epoch_log: bool = True, raise_on_error: bool = False) -> List[Dict[str, Any]]:
    """Run every (config, fold) pair in order; finished folds are skipped.

    Before starting a fold it estimates the fold's duration (previous fold of the same run, else the
    longest fold seen in this call) and stops starting new folds when ``elapsed + estimate +
    safety_margin`` would exceed the budget. Prints one progress line per fold. Returns one result
    dict per (config, fold) visited (status: done | skipped | failed | not_started).
    """
    t_start = time.time()
    budget = None if time_budget_hours is None else float(time_budget_hours) * 3600.0
    margin = safety_margin_minutes * 60.0
    total = len(configs) * len(folds)
    results: List[Dict[str, Any]] = []
    fold_secs: Dict[str, float] = {}
    n = 0
    out_of_budget = False
    for config in configs:
        cfg = {**config, "verbose": epoch_log and config.get("verbose", True)}
        run_id = make_run_id(cfg)
        for fold in folds:
            n += 1
            tag = f"[{n}/{total}] {run_id} fold{fold}"
            fold_dir = Path(out_root) / run_id / f"fold{fold}"
            if _is_done(fold_dir):
                st = json.loads((fold_dir / "stats.json").read_text())
                _log(f"{tag}: skipped (finished) best_ep {st['best_epoch']} val_AP {st['best_val_ap']:.4f}")
                results.append({**st, "status": "skipped"})
                continue
            elapsed = time.time() - t_start
            est = fold_secs.get(run_id, max(fold_secs.values(), default=0.0))
            if out_of_budget or (budget is not None and elapsed + est + margin > budget):
                out_of_budget = True
                _log(f"{tag}: NOT started - budget {time_budget_hours}h nearly used "
                     f"({elapsed / 3600:.2f}h elapsed, next fold ~{est / 60:.0f} min)")
                results.append(dict(run_id=run_id, fold=fold, status="not_started"))
                continue
            t0 = time.time()
            try:
                st = run_fold(cfg, fold, out_root)
            except Exception as e:  # keep the queue going; resumable on the next call
                if raise_on_error or isinstance(e, KeyboardInterrupt):
                    raise
                traceback.print_exc()
                _log(f"{tag}: FAILED ({type(e).__name__}: {e})")
                results.append(dict(run_id=run_id, fold=fold, status="failed", error=repr(e)))
                continue
            dur = time.time() - t0
            fold_secs[run_id] = max(fold_secs.get(run_id, 0.0), dur)
            _log(f"{tag}: {st['status']} best_ep {st['best_epoch']} val_AP {st['best_val_ap']:.4f} | "
                 f"{st['sec_per_epoch']:.1f}s/ep | peak {st['peak_gpu_mem_mb']:.0f}MB | trainable "
                 f"{st['trainable_params']:,} | fold {dur / 60:.1f} min | total "
                 f"{(time.time() - t_start) / 3600:.2f}h" + (f"/{time_budget_hours}h" if budget else ""))
            results.append(st)
    return results


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Run folds for one or more configs (resumable).")
    ap.add_argument("--config", required=True, help="JSON file: one config dict or a list of dicts")
    ap.add_argument("--folds", default="0,1,2,3,4", help="comma separated fold ids")
    ap.add_argument("--out", default="runs", help="output root (runs/<run_id>/fold<k>/)")
    ap.add_argument("--budget-hours", type=float, default=None)
    args = ap.parse_args(argv)
    configs = json.loads(Path(args.config).read_text())
    configs = configs if isinstance(configs, list) else [configs]
    run_experiment(configs, [int(f) for f in args.folds.split(",")], args.out, args.budget_hours)


if __name__ == "__main__":
    main()
