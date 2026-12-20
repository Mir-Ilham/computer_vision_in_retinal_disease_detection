"""losses.py -- long-tailed multi-label losses, post-hoc logit adjustment and LP-ROS for MuReD.

Public API
----------
build_loss(name, train_labels, **hp) -> callable(logits, targets) -> scalar
    name in {'bce', 'wbce', 'asl', 'poly1', 'la'}.  Priors / pos_weight come from
    ``train_labels`` only.  Logits are cast to float32 inside every loss.
posthoc_adjust(logits, priors, tau) -> logits - tau * log(pi / (1 - pi))   (evaluation-time)
lp_ros_indices(train_labels, train_idx, ratio=0.1, seed=0) -> extended index array
lp_ros_report(...) -> prints/returns the rare-label copies added by LP-ROS

Assumptions
-----------
* Labels are a binary {0,1} matrix [N, 20]; logits and targets are [B, 20].
* Every loss is averaged over all B*20 entries ("mean over all entries").
* hp names (unknown names raise TypeError, so typos cannot pass silently):
    bce   : none
    wbce  : clip=50.0
    asl   : gamma_neg=4.0, gamma_pos=0.0, margin=0.05, num_eps=1e-8
    poly1 : eps=1.0          (the Poly-1 coefficient, eps in {1, 2})
    la    : tau=1.0          (tau in {0.5, 1})
* wbce: pos_weight_c = N_neg/N_pos, clipped from above at ``clip`` only (a class with
  N_pos > N_neg, e.g. a very common label, therefore gets a weight < 1); N_pos = 0 is
  treated as N_pos = 1 before clipping.
* Priors pi_c = N_pos/N are clipped to [1e-6, 1-1e-6] before taking log-odds.
* LP-ROS is not a loss: train with 'bce' on the extended index list (see lp_ros_indices);
  build_loss('lp_ros', ...) raises so that the oversampling cannot be forgotten.

Run ``python losses.py`` for the tests (synthetic MuReD-like labels), or
``python losses.py --labels labels.npy --folds folds.json --fold 0`` to also print the
LP-ROS rare-label copies on a real fold.  ``pytest losses.py`` works as well.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LABELS", "RARE_LABELS", "LOSS_NAMES", "build_loss", "class_priors", "pos_weights",
    "posthoc_adjust", "lp_ros_indices", "lp_ros_report",
]

LABELS = ["DR", "NORMAL", "ODC", "OTHER", "MH", "DN", "ARMD", "TSLN", "MYA", "BRVO",
          "ODP", "CNV", "RS", "ODE", "CRVO", "LS", "CSR", "HTR", "ASR", "CRS"]
RARE_LABELS = LABELS[10:]
LOSS_NAMES = ("bce", "wbce", "asl", "poly1", "la")
PRIOR_EPS = 1e-6

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence[float]]


# --------------------------------------------------------------------------- statistics
def _binary_matrix(train_labels: ArrayLike) -> np.ndarray:
    """Validate a [N, C] binary label matrix and return it as float64."""
    y = np.asarray(train_labels)
    assert y.ndim == 2 and y.shape[0] > 0 and y.shape[1] > 0, f"labels must be [N,C], got {y.shape}"
    assert np.isin(y, (0, 1)).all(), "labels must be binary (0/1)"
    return y.astype(np.float64)


def class_priors(train_labels: ArrayLike) -> np.ndarray:
    """Per-class positive rate pi_c = N_pos/N, float64 [C] (unclipped)."""
    y = _binary_matrix(train_labels)
    return y.mean(axis=0)


def pos_weights(train_labels: ArrayLike, clip: float = 50.0) -> np.ndarray:
    """pos_weight_c = N_neg/N_pos (N_pos=0 treated as 1), clipped above at ``clip``; float64 [C]."""
    y = _binary_matrix(train_labels)
    n_pos = y.sum(axis=0)
    n_neg = y.shape[0] - n_pos
    pw = np.minimum(n_neg / np.maximum(n_pos, 1.0), float(clip))
    assert pw.shape == (y.shape[1],)
    return pw


def _log_odds(priors: ArrayLike) -> np.ndarray:
    """log(pi/(1-pi)) with pi clipped to [PRIOR_EPS, 1-PRIOR_EPS]; float64 [C]."""
    p = np.clip(np.asarray(priors, dtype=np.float64), PRIOR_EPS, 1.0 - PRIOR_EPS)
    return np.log(p / (1.0 - p))


def posthoc_adjust(logits: ArrayLike, priors: ArrayLike, tau: float = 1.0) -> ArrayLike:
    """Evaluation-time logit adjustment: ``logits - tau * log(pi/(1-pi))``.

    Meant for a model trained with a prior-agnostic loss (e.g. BCE); do NOT apply it to a model
    trained with the 'la' loss.  ``logits`` is [..., C] (numpy or torch, returned as the same
    type/dtype/device), ``priors`` is [C] and must come from the training portion only.
    """
    pri = np.asarray(priors, dtype=np.float64)
    assert pri.ndim == 1, f"priors must be [C], got {pri.shape}"
    assert logits.shape[-1] == pri.shape[0], f"logits {tuple(logits.shape)} vs priors {pri.shape}"
    off = float(tau) * _log_odds(pri)
    if isinstance(logits, torch.Tensor):
        return logits - torch.as_tensor(off, dtype=logits.dtype, device=logits.device)
    return np.asarray(logits) - off.astype(np.asarray(logits).dtype, copy=False)


# --------------------------------------------------------------------------- losses
class _ElementwiseLoss(nn.Module):
    """Base class: validates shapes, casts to float32, ``forward`` = mean over all entries."""

    def __init__(self, n_classes: int):
        super().__init__()
        self.n_classes = int(n_classes)

    def _loss(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def elementwise(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Unreduced loss [B, C] (float32)."""
        assert logits.ndim == 2 and logits.shape[1] == self.n_classes, \
            f"logits must be [B,{self.n_classes}], got {tuple(logits.shape)}"
        assert targets.shape == logits.shape, \
            f"targets {tuple(targets.shape)} != logits {tuple(logits.shape)}"
        z, y = logits.float(), targets.float()
        out = self._loss(z, y)
        assert out.shape == z.shape
        return out

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.elementwise(logits, targets).mean()


class BCELoss(_ElementwiseLoss):
    """Plain binary cross-entropy on logits."""

    def _loss(self, z, y):
        return F.binary_cross_entropy_with_logits(z, y, reduction="none")


class WeightedBCELoss(_ElementwiseLoss):
    """BCE whose positive term of class c is multiplied by pos_weight[c]."""

    def __init__(self, pos_weight: ArrayLike):
        pw = torch.as_tensor(np.asarray(pos_weight), dtype=torch.float32)
        assert pw.ndim == 1
        super().__init__(pw.numel())
        self.register_buffer("pos_weight", pw, persistent=False)

    def _loss(self, z, y):
        pw = self.pos_weight.to(z.device)
        return F.binary_cross_entropy_with_logits(z, y, pos_weight=pw, reduction="none")


class ASLoss(_ElementwiseLoss):
    """Asymmetric loss (Ridnik et al. 2021) with probability shifting.

    L = -[ y (1-p)^gp log p + (1-y) p_m^gn log(1-p_m) ],  p_m = max(p - margin, 0).
    log p and (for margin=0) log(1-p) use logsigmoid, so very confident errors keep a
    gradient (the original clamp(eps) form zeroes it); ``num_eps`` only guards the
    margin>0 log and the focusing-weight bases.  gamma=0 and margin=0 gives exactly BCE.
    """

    def __init__(self, n_classes: int, gamma_neg: float = 4.0, gamma_pos: float = 0.0,
                 margin: float = 0.05, num_eps: float = 1e-8):
        super().__init__(n_classes)
        self.gamma_neg, self.gamma_pos = float(gamma_neg), float(gamma_pos)
        self.margin, self.num_eps = float(margin), float(num_eps)

    def _loss(self, z, y):
        eps = self.num_eps
        log_p = F.logsigmoid(z)
        p, q = torch.sigmoid(z), torch.sigmoid(-z)           # q = 1 - p, computed stably
        if self.margin > 0:
            p_m = (p - self.margin).clamp(min=0.0)
            log_1mp = torch.log((1.0 - p_m).clamp(min=eps))
        else:
            p_m = p
            log_1mp = F.logsigmoid(-z)
        pos = y * log_p
        if self.gamma_pos > 0:
            pos = pos * q.clamp(min=eps).pow(self.gamma_pos)
        neg = (1.0 - y) * log_1mp
        if self.gamma_neg > 0:
            neg = neg * p_m.clamp(min=eps).pow(self.gamma_neg)
        return -(pos + neg)


class Poly1Loss(_ElementwiseLoss):
    """Poly-1 (Leng et al. 2022), per entry: BCE + eps * (1 - p_t), p_t = y p + (1-y)(1-p)."""

    def __init__(self, n_classes: int, eps: float = 1.0):
        super().__init__(n_classes)
        self.eps = float(eps)

    def _loss(self, z, y):
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        p = torch.sigmoid(z)
        p_t = y * p + (1.0 - y) * (1.0 - p)
        return bce + self.eps * (1.0 - p_t)


class LogitAdjustedLoss(_ElementwiseLoss):
    """Loss-based logit adjustment (Menon et al. 2021) for multi-label.

    BCE(z + tau * log(pi/(1-pi)), y); the model's raw logits z are used at inference.
    """

    def __init__(self, priors: ArrayLike, tau: float = 1.0):
        pri = np.asarray(priors, dtype=np.float64)
        assert pri.ndim == 1
        super().__init__(pri.size)
        self.tau = float(tau)
        self.register_buffer("offset", torch.as_tensor(self.tau * _log_odds(pri), dtype=torch.float32),
                             persistent=False)

    def _loss(self, z, y):
        return F.binary_cross_entropy_with_logits(z + self.offset.to(z.device), y, reduction="none")


_HP_DEFAULTS: Dict[str, Dict[str, float]] = {
    "bce": {},
    "wbce": {"clip": 50.0},
    "asl": {"gamma_neg": 4.0, "gamma_pos": 0.0, "margin": 0.05, "num_eps": 1e-8},
    "poly1": {"eps": 1.0},
    "la": {"tau": 1.0},
}


def build_loss(name: str, train_labels: ArrayLike, **hp) -> nn.Module:
    """Return a callable ``loss(logits[B,C], targets[B,C]) -> scalar`` (an nn.Module, so ``.to(dev)``
    is optional: buffers follow the logits' device).  Statistics use ``train_labels`` only.
    The returned object also has ``.elementwise(logits, targets)`` -> [B, C], ``.name``, ``.hp``.
    """
    if name == "lp_ros":
        raise ValueError("'lp_ros' is not a loss: train with loss='bce' on lp_ros_indices(...)")
    if name not in _HP_DEFAULTS:
        raise ValueError(f"unknown loss '{name}', expected one of {LOSS_NAMES}")
    unknown = set(hp) - set(_HP_DEFAULTS[name])
    if unknown:
        raise TypeError(f"loss '{name}' got unexpected hyper-parameters {sorted(unknown)}; "
                        f"allowed: {sorted(_HP_DEFAULTS[name])}")
    h = {**_HP_DEFAULTS[name], **hp}
    y = _binary_matrix(train_labels)
    c = y.shape[1]

    if name == "bce":
        loss = BCELoss(c)
    elif name == "wbce":
        assert h["clip"] > 0, "clip must be positive"
        loss = WeightedBCELoss(pos_weights(y, clip=h["clip"]))
    elif name == "asl":
        assert h["gamma_neg"] >= 0 and h["gamma_pos"] >= 0 and 0 <= h["margin"] < 1 and h["num_eps"] > 0
        loss = ASLoss(c, **h)
    elif name == "poly1":
        assert h["eps"] >= 0, "poly1 eps must be >= 0"
        loss = Poly1Loss(c, eps=h["eps"])
    else:  # 'la'
        assert h["tau"] >= 0, "tau must be >= 0"
        loss = LogitAdjustedLoss(class_priors(y), tau=h["tau"])
    loss.name, loss.hp = name, h
    return loss


# --------------------------------------------------------------------------- LP-ROS
def lp_ros_indices(train_labels: ArrayLike, train_idx: Sequence[int], ratio: float = 0.1,
                   seed: int = 0) -> np.ndarray:
    """Label-Powerset Random OverSampling (Charte et al.): return the extended training indices.

    Design choices (documented on purpose):
    * ``train_labels`` is the label matrix [N, C] that ``train_idx`` indexes into (the full
      dataset matrix, or the training portion with ``train_idx = arange(len)``).  Only the rows
      ``train_labels[train_idx]`` are ever read, so nothing outside the training portion
      (outer test fold, inner validation split) influences the result.
    * Each unique label combination (row of the binary matrix) is one powerset class; its size is
      the number of train_idx rows with that combination.
    * Minority combinations = those whose count is strictly below the MEAN count over the unique
      combinations present in train_idx.
    * n_add = ceil(ratio * len(train_idx)) duplicates (float noise rounded at 1e-9).  Each
      duplicate is drawn as: a minority combination uniformly at random (every combination equally
      likely regardless of its size), then one member of that combination uniformly at random.
      Sampling is with replacement, so a sample can be duplicated several times.
    * Duplicates come only from train_idx; the result is ``train_idx`` followed by the n_add
      duplicates (int64).  Deterministic for a given ``seed`` (numpy default_rng).
    * Raises ValueError if every combination has the same count (no minority exists).
    Use with a plain BCE loss; the augmentation pipeline is applied per draw, so duplicates
    differ after augmentation.
    """
    labels = np.asarray(train_labels)
    assert labels.ndim == 2, f"train_labels must be [N,C], got {labels.shape}"
    idx = np.asarray(train_idx, dtype=np.int64).reshape(-1)
    assert idx.size > 0 and idx.min() >= 0 and idx.max() < labels.shape[0], "train_idx out of range"
    assert np.unique(idx).size == idx.size, "train_idx must not contain duplicates"
    assert ratio >= 0, "ratio must be >= 0"
    n_add = math.ceil(round(ratio * idx.size, 9))
    if n_add == 0:
        return idx.copy()

    combos = (labels[idx] > 0).astype(np.uint8)
    _, inverse, counts = np.unique(combos, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    assert inverse.shape == idx.shape and counts.sum() == idx.size
    minority = np.flatnonzero(counts < counts.mean())
    if minority.size == 0:
        raise ValueError("all label combinations have the same count: no minority combination to oversample")

    order = np.argsort(inverse, kind="stable")           # positions in idx grouped by combination
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    rng = np.random.default_rng(seed)
    chosen = minority[rng.integers(0, minority.size, size=n_add)]       # combination, uniform
    within = rng.integers(0, counts[chosen])                            # member, uniform
    dups = idx[order[starts[chosen] + within]]
    out = np.concatenate([idx, dups]).astype(np.int64)
    assert out.size == idx.size + n_add and np.isin(dups, idx).all()
    return out


def lp_ros_report(labels: ArrayLike, train_idx: Sequence[int], ext_idx: Sequence[int],
                  names: Sequence[str] = LABELS, rare_names: Sequence[str] = RARE_LABELS,
                  verbose: bool = True) -> List[dict]:
    """Print (and return) per rare label: train positives, copies added, distinct sources, after."""
    labels = np.asarray(labels)
    tr, ext = np.asarray(train_idx, dtype=np.int64), np.asarray(ext_idx, dtype=np.int64)
    assert np.array_equal(ext[:tr.size], tr), "ext_idx must start with train_idx"
    added = ext[tr.size:]
    combos = (labels[tr] > 0).astype(np.uint8)
    _, cnt = np.unique(combos, axis=0, return_counts=True)
    rare_cols = [list(names).index(n) for n in rare_names]
    with_rare = int((labels[added][:, rare_cols] > 0).any(axis=1).sum())
    rows = []
    for n, c in zip(rare_names, rare_cols):
        before = int((labels[tr, c] > 0).sum())
        copies = int((labels[added, c] > 0).sum())
        distinct = int(np.unique(added[labels[added, c] > 0]).size)
        rows.append(dict(label=n, train_pos=before, copies_added=copies, distinct_sources=distinct,
                         pos_after=before + copies))
    if verbose:
        print(f"LP-ROS: {tr.size} train images, {cnt.size} unique label combinations "
              f"(mean count {cnt.mean():.2f}, {int((cnt < cnt.mean()).sum())} below mean); "
              f"added {added.size} duplicates, {with_rare} of them carry >=1 rare label")
        print(f"{'label':<6}{'train_pos':>10}{'copies_added':>14}{'distinct_src':>14}{'pos_after':>11}")
        for r in rows:
            print(f"{r['label']:<6}{r['train_pos']:>10}{r['copies_added']:>14}"
                  f"{r['distinct_sources']:>14}{r['pos_after']:>11}")
    return rows


# --------------------------------------------------------------------------- tests
def _synthetic_labels(n: int = 2208, seed: int = 0) -> np.ndarray:
    """MuReD-like long-tailed multi-label matrix [n, 20] (NOT the real dataset)."""
    rng = np.random.default_rng(seed)
    w = np.array([.26, .22, .08, .08, .05, .04, .04, .03, .03, .02] + [.015] * 10)
    w = w / w.sum()
    y = np.zeros((n, 20), dtype=np.int64)
    prim = rng.choice(20, size=n, p=w)
    y[np.arange(n), prim] = 1
    w2 = w.copy()
    w2[1] = 0.0
    w2 = w2 / w2.sum()
    for i in np.flatnonzero((prim != 1) & (rng.random(n) < 0.2)):
        y[i, rng.choice(20, p=w2)] = 1
    assert y.sum(axis=0).min() > 0
    return y


def _all_losses(labels: np.ndarray, **over) -> Dict[str, nn.Module]:
    return {n: build_loss(n, labels, **over.get(n, {})) for n in LOSS_NAMES}


def test_degenerate_cases_equal_bce():
    """pos_weight=1, gamma=0 & m=0, eps=0, tau=0 each reduce to BCE (1e-6)."""
    lab = _synthetic_labels()
    g = torch.Generator().manual_seed(1)
    z = torch.randn(64, 20, generator=g) * 3
    y = torch.from_numpy(lab[:64]).float()
    ref = F.binary_cross_entropy_with_logits(z, y)
    assert abs(build_loss("bce", lab)(z, y) - ref) < 1e-6
    assert abs(WeightedBCELoss(np.ones(20))(z, y) - ref) < 1e-6
    wb = build_loss("wbce", lab, clip=1.0)               # all priors < 0.5 -> weights are exactly 1
    assert torch.allclose(wb.pos_weight, torch.ones(20)), wb.pos_weight
    assert abs(wb(z, y) - ref) < 1e-6
    assert abs(build_loss("asl", lab, gamma_neg=0, gamma_pos=0, margin=0)(z, y) - ref) < 1e-6
    assert abs(build_loss("poly1", lab, eps=0)(z, y) - ref) < 1e-6
    assert abs(build_loss("la", lab, tau=0)(z, y) - ref) < 1e-6
    print("ok  degenerate cases == BCE")


def test_formulas_against_references():
    """Statistics and loss values against independent, naive implementations."""
    lab = _synthetic_labels()
    g = torch.Generator().manual_seed(2)
    z = torch.randn(48, 20, generator=g) * 2
    y = torch.from_numpy(lab[100:148]).float()
    n_pos, n = lab.sum(0), lab.shape[0]
    pw = np.minimum((n - n_pos) / np.maximum(n_pos, 1), 50.0)
    assert np.allclose(pos_weights(lab), pw) and np.allclose(class_priors(lab), n_pos / n)
    assert pos_weights(lab).max() <= 50.0
    # wbce
    p = torch.sigmoid(z)
    pwt = torch.tensor(pw, dtype=torch.float32)
    ref = -(pwt * y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()
    assert abs(build_loss("wbce", lab)(z, y) - ref) < 1e-5
    # asl (naive clamp form of the original paper code)
    for gn, gp, m in [(4, 0, 0.05), (4, 1, 0.0), (2, 0, 0.1)]:
        pm = (p - m).clamp(min=0)
        ref = -(y * torch.log(p.clamp(min=1e-8)) * (1 - p) ** gp
                + (1 - y) * torch.log((1 - pm).clamp(min=1e-8)) * pm ** gn).mean()
        got = build_loss("asl", lab, gamma_neg=gn, gamma_pos=gp, margin=m)(z, y)
        assert abs(got - ref) < 1e-5, (gn, gp, m, float(got), float(ref))
    # poly1
    for e in (1.0, 2.0):
        pt = y * p + (1 - y) * (1 - p)
        ref = (-(y * torch.log(p) + (1 - y) * torch.log(1 - p)) + e * (1 - pt)).mean()
        assert abs(build_loss("poly1", lab, eps=e)(z, y) - ref) < 1e-5
    # la
    pri = torch.tensor(n_pos / n, dtype=torch.float32)
    for tau in (0.5, 1.0):
        za = z + tau * torch.log(pri / (1 - pri))
        pa = torch.sigmoid(za)
        ref = -(y * torch.log(pa) + (1 - y) * torch.log(1 - pa)).mean()
        assert abs(build_loss("la", lab, tau=tau)(z, y) - ref) < 1e-5
    # errors
    for bad in (lambda: build_loss("lp_ros", lab), lambda: build_loss("nope", lab),
                lambda: build_loss("bce", lab, tau=1.0)):
        try:
            bad()
        except (ValueError, TypeError):
            continue
        raise AssertionError("expected build_loss to raise")
    print("ok  formulas match naive references; bad names/hp rejected")


def test_posthoc_adjust():
    lab = _synthetic_labels()
    pri = class_priors(lab)
    z = np.random.default_rng(0).normal(size=(10, 20)).astype(np.float32)
    assert np.array_equal(posthoc_adjust(z, pri, 0.0), z)
    zt = torch.from_numpy(z)
    out_t, out_n = posthoc_adjust(zt, pri, 1.0), posthoc_adjust(z, pri, 1.0)
    assert isinstance(out_t, torch.Tensor) and out_n.dtype == np.float32
    assert np.allclose(out_t.numpy(), out_n, atol=1e-6)
    la = build_loss("la", lab, tau=0.5)
    assert torch.allclose(posthoc_adjust(zt + la.offset, pri, 0.5), zt, atol=1e-5)   # inverse of LA offset
    rare = np.argmin(pri)
    assert out_n[:, rare].mean() > z[:, rare].mean(), "rare logits must increase"
    print("ok  posthoc_adjust")


def test_fp16_gradients_finite():
    lab = _synthetic_labels()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        g = torch.Generator().manual_seed(3)
        z = torch.randn(32, 20, generator=g) * 20
        z[0], z[1], z[2] = 1000.0, -1000.0, 0.0
        y = torch.from_numpy(lab[:32]).float().to(dev)
        for name, loss in _all_losses(lab).items():
            zh = z.half().to(dev).requires_grad_(True)
            out = loss(zh, y)
            out.backward()
            assert out.dtype == torch.float32 and torch.isfinite(out), (name, dev, out)
            assert zh.grad.dtype == torch.float16 and torch.isfinite(zh.grad).all(), (name, dev)
            assert zh.grad.abs().sum() > 0, (name, dev)
    print(f"ok  fp16 inputs give finite loss/grad on {devices}")


def test_asl_downweights_easy_negatives():
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 2, size=(50, 3))
    bce = build_loss("bce", lab)
    asl_g = build_loss("asl", lab, margin=0.0)           # focusing only
    asl_m = build_loss("asl", lab)                        # default: focusing + margin 0.05

    def neg(loss, z):                                     # per-entry loss of a negative, logit z
        return loss.elementwise(torch.full((1, 3), z), torch.zeros(1, 3))[0, 0].item()

    easy, hard = -4.0, 2.0                                # p ~ 0.018 vs p ~ 0.88
    r_easy, r_hard = neg(asl_g, easy) / neg(bce, easy), neg(asl_g, hard) / neg(bce, hard)
    assert r_easy < 1e-3 and r_hard > 0.3 and r_easy < r_hard, (r_easy, r_hard)
    assert neg(asl_m, easy) == 0.0, "negatives with p < margin are discarded"
    assert neg(asl_m, hard) / neg(bce, hard) > 0.3
    pos = lambda loss, z: loss.elementwise(torch.full((1, 3), z), torch.ones(1, 3))[0, 0].item()
    assert abs(pos(asl_m, -2.0) - pos(bce, -2.0)) < 1e-6, "positives untouched (gamma_pos=0)"
    print(f"ok  ASL down-weights easy negatives (ratio to BCE: easy {r_easy:.2e}, hard {r_hard:.2f})")


def test_lp_ros():
    lab = _synthetic_labels()
    rng = np.random.default_rng(5)
    train_idx = np.sort(rng.choice(lab.shape[0], size=1800, replace=False))
    out = lp_ros_indices(lab, train_idx, ratio=0.1, seed=0)
    assert out.dtype == np.int64 and np.array_equal(out[:1800], train_idx)
    assert len(out) == 1800 + 180, len(out)                                  # ceil(0.1*1800)
    assert np.isin(out, train_idx).all(), "left train_idx"
    assert len(lp_ros_indices(lab, train_idx[:1799], 0.1, 0)) == 1799 + 180   # ceil(179.9)
    assert np.array_equal(out, lp_ros_indices(lab, train_idx, 0.1, 0)), "not reproducible"
    assert not np.array_equal(out, lp_ros_indices(lab, train_idx, 0.1, 1)), "seed has no effect"
    assert np.array_equal(lp_ros_indices(lab, train_idx, 0.0, 0), train_idx)
    # duplicates come only from combinations below the mean count, computed on train_idx alone
    cnt = Counter(map(tuple, lab[train_idx]))
    mean = np.mean(list(cnt.values()))
    assert all(cnt[tuple(lab[i])] < mean for i in out[1800:]), "duplicate from a non-minority combo"
    # rows outside train_idx never influence the result
    other = np.setdiff1d(np.arange(lab.shape[0]), train_idx)
    lab2 = lab.copy()
    lab2[other] = 1 - lab2[other]
    assert np.array_equal(out, lp_ros_indices(lab2, train_idx, 0.1, 0)), "reads rows outside train_idx"
    try:                                                                       # degenerate: equal counts
        lp_ros_indices(np.eye(4, dtype=int), np.arange(4), 0.5, 0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    print("ok  LP-ROS: stays in train_idx, exact count, seed-reproducible, minority-only")


def _load_fold(folds_path: str, labels_path: str, fold: int):
    """Load labels.npy [N,20] and the inner-train indices of one fold from folds.json.

    Accepted layouts: a list indexed by fold, a dict keyed '0'/'fold0'/'fold_0', or either of
    these wrapped in {"folds": ...}.  An entry is a dict (train key: inner_train_idx, inner_train,
    train_inner, train_idx, train, in that order of preference; any key containing 'val' but not
    'test' is treated as the inner validation split and removed from the training indices) or a
    [train, test] pair.  If the layout is not recognised the error lists the keys found.
    """
    labels = np.load(labels_path)
    assert labels.ndim == 2 and labels.shape[1] == len(LABELS), f"labels.npy is {labels.shape}"
    with open(folds_path) as f:
        folds = json.load(f)
    if isinstance(folds, dict) and "folds" in folds:
        folds = folds["folds"]
    if isinstance(folds, dict):
        key = next((k for k in (str(fold), f"fold{fold}", f"fold_{fold}") if k in folds), None)
        if key is None:
            raise KeyError(f"fold {fold} not found; folds.json keys: {list(folds)[:10]}")
        entry = folds[key]
    else:
        entry = folds[fold]
    tkey = vkey = None
    if isinstance(entry, dict):
        tkey = next((k for k in ("inner_train_idx", "inner_train", "train_inner", "train_idx", "train")
                     if k in entry), None)
        if tkey is None:
            raise KeyError(f"no train-index key found; fold entry keys: {list(entry)}")
        vkey = next((k for k in entry if "val" in k.lower() and "test" not in k.lower()), None)
        tr, inner = entry[tkey], (entry[vkey] if vkey else [])
    else:
        tr, inner = entry[0], []
    print(f"folds.json: train key = {tkey!r}, inner-validation key = {vkey!r}")
    if vkey is None:
        print("WARNING: no inner-validation key found; make sure the train indices already exclude it")
    tr = np.setdiff1d(np.asarray(tr, dtype=np.int64), np.asarray(inner, dtype=np.int64))
    assert 0 < tr.size < labels.shape[0] and tr.max() < labels.shape[0]
    return labels, tr


def run_all(labels_path: Optional[str] = None, folds_path: Optional[str] = None,
            fold: int = 0, seed: int = 0) -> None:
    for t in (test_degenerate_cases_equal_bce, test_formulas_against_references, test_posthoc_adjust,
              test_fp16_gradients_finite, test_asl_downweights_easy_negatives, test_lp_ros):
        t()
    if labels_path and folds_path:
        labels, tr = _load_fold(folds_path, labels_path, fold)
        print(f"\nReal data: fold {fold}, {len(tr)} inner-train images")
    else:
        labels = _synthetic_labels()
        tr = np.sort(np.random.default_rng(5).choice(labels.shape[0], size=1590, replace=False))
        print("\nSynthetic MuReD-like labels (pass --labels/--folds for the real fold):")
    ext = lp_ros_indices(labels, tr, ratio=0.1, seed=seed)
    lp_ros_report(labels, tr, ext)
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", help="labels.npy, [N,20] binary, order as LABELS")
    ap.add_argument("--folds", help="folds.json")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run_all(a.labels, a.folds, a.fold, a.seed)
