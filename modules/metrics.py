"""metrics.py - evaluation metrics, bootstrap CIs and OOF pooling for MuReD (20 labels).

Everything here is plain numpy/scipy (no torch), so it runs anywhere.

Conventions
-----------
* ``logits`` / ``labels`` are float arrays of shape [N, C]; labels are {0, 1}.
* A class with no positives has *undefined* AP / F1 / recall / AUC: it is returned as NaN
  and is skipped by every macro average and by the collapsed-class count.
* AP is the step-wise average precision of scikit-learn (no interpolation) and handles tied
  scores exactly like scikit-learn (tied scores form one threshold). This matters for the
  bootstrap, where resampling duplicates images and therefore creates exact ties.
* F1 / recall use ``sigmoid(logit) >= thr`` (``thr=0.5`` <=> ``logit >= 0``).
* ``groups`` maps a group name to class indices (or label names), e.g. ``GROUPS``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Mapping, Sequence, Tuple, Union

import numpy as np
from scipy.stats import rankdata

LABELS: Tuple[str, ...] = (
    "DR", "NORMAL", "ODC", "OTHER", "MH", "DN", "ARMD", "TSLN", "MYA", "BRVO",
    "ODP", "CNV", "RS", "ODE", "CRVO", "LS", "CSR", "HTR", "ASR", "CRS",
)
NORMAL_IDX = LABELS.index("NORMAL")
_GROUP_NAMES = {
    "head": ("DR", "NORMAL", "ODC", "OTHER", "MH", "DN", "ARMD", "TSLN"),
    "medium": ("MYA", "BRVO"),
    "rare": ("ODP", "CNV", "RS", "ODE", "CRVO", "LS", "CSR", "HTR", "ASR", "CRS"),
}
GROUPS: Dict[str, list] = {g: [LABELS.index(n) for n in names] for g, names in _GROUP_NAMES.items()}

ArrayLike = Union[np.ndarray, Sequence]


# --------------------------------------------------------------------------- helpers
def _prep(logits: ArrayLike, labels: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """Return (scores float64 [C, N] C-contiguous, y bool [C, N]) after shape/finite checks."""
    s = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    assert s.ndim == 2 and s.shape == y.shape, f"logits {s.shape} vs labels {y.shape}"
    assert np.isfinite(s).all(), "non-finite logits"
    return np.ascontiguousarray(s.T), np.ascontiguousarray((y > 0.5).T)


def _nanmean(x: np.ndarray) -> float:
    """Mean ignoring NaNs; NaN (without a warning) if nothing is left."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


def _resolve(idx: Sequence[Union[int, str]]) -> np.ndarray:
    """Class indices or label names -> int array."""
    return np.array([LABELS.index(i) if isinstance(i, str) else int(i) for i in idx], dtype=np.int64)


def _logit(thr: float) -> float:
    assert 0.0 < thr < 1.0, "thr must be in (0, 1)"
    return float(np.log(thr) - np.log1p(-thr))


# --------------------------------------------------------------------------- per-class metrics
def per_class_ap(logits: ArrayLike, labels: ArrayLike) -> np.ndarray:
    """Average precision per class, [C]; NaN where a class has no positives.

    Vectorised over classes (one argsort/cumsum on [C, N]); equals
    ``sklearn.metrics.average_precision_score`` per column, ties included.
    AP = (1/P) * sum over positives of the precision at the end of that positive's tie group.
    """
    s, y = _prep(logits, labels)
    C, N = s.shape
    order = np.argsort(-s, axis=1)
    ss = np.take_along_axis(s, order, axis=1)
    yy = np.take_along_axis(y, order, axis=1)
    prec = np.cumsum(yy, axis=1) / np.arange(1, N + 1)
    is_end = np.ones((C, N), dtype=bool)  # last position of every tie group
    is_end[:, :-1] = ss[:, :-1] != ss[:, 1:]
    end_pos = np.where(is_end, np.arange(N), N)
    end_of = np.minimum.accumulate(end_pos[:, ::-1], axis=1)[:, ::-1]  # nearest group end >= i
    prec_end = np.take_along_axis(prec, end_of, axis=1)
    P = yy.sum(1)
    ap = (prec_end * yy).sum(1) / np.maximum(P, 1)
    ap[P == 0] = np.nan
    return ap


def per_class_auc(logits: ArrayLike, labels: ArrayLike) -> np.ndarray:
    """ROC-AUC per class (Mann-Whitney with average ranks), [C]; NaN if no positives/negatives."""
    s, y = _prep(logits, labels)
    C, N = s.shape
    ranks = rankdata(s, method="average", axis=1)
    P = y.sum(1).astype(np.float64)
    Nn = N - P
    auc = ((ranks * y).sum(1) - P * (P + 1) / 2) / np.where(P * Nn > 0, P * Nn, 1)
    auc[(P == 0) | (Nn == 0)] = np.nan
    return auc


def f1_recall_at_threshold(logits: ArrayLike, labels: ArrayLike, thr: float = 0.5
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Per-class (F1, recall) at ``sigmoid(logit) >= thr``; both [C], NaN without positives.

    F1 = 2TP / (2TP + FP + FN) (0 when TP = 0 but the class has positives).
    """
    s, y = _prep(logits, labels)
    pred = s >= _logit(thr)
    tp = (pred & y).sum(1).astype(np.float64)
    fp = (pred & ~y).sum(1).astype(np.float64)
    P = y.sum(1).astype(np.float64)
    fn = P - tp
    has_pos = P > 0
    f1 = np.where(has_pos, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    rec = np.where(has_pos, tp / np.maximum(P, 1), np.nan)
    return f1, rec


def mean_disease_ap(logits: ArrayLike, labels: ArrayLike, normal_idx: int = NORMAL_IDX) -> float:
    """Mean AP over disease labels (all columns except NORMAL); used for model selection."""
    ap = per_class_ap(logits, labels)
    keep = np.arange(ap.shape[0]) != normal_idx
    return _nanmean(ap[keep])


# --------------------------------------------------------------------------- summary
def rare_summary(logits: ArrayLike, labels: ArrayLike, groups: Mapping[str, Sequence[Union[int, str]]],
                 thr: float = 0.5, normal_idx: int = NORMAL_IDX) -> Dict[str, float]:
    """All reported metrics from pooled predictions.

    For every group g in ``groups`` (e.g. rare, head, medium):
        g_AP, g_F1, g_recall  macro over classes of the group (classes w/o positives skipped)
        g_collapsed           number of classes with positives and F1 == 0 at ``thr``
        g_n_eval              number of classes that could be evaluated
    plus the multi-label metrics over all disease labels (NORMAL excluded):
        ML_AUC, ML_mAP, ML_F1
    ``head`` uses exactly the classes passed in ``groups['head']`` (NORMAL included for GROUPS).
    """
    ap = per_class_ap(logits, labels)
    auc = per_class_auc(logits, labels)
    f1, rec = f1_recall_at_threshold(logits, labels, thr)
    out: Dict[str, float] = {}
    for g, members in groups.items():
        idx = _resolve(members)
        out[f"{g}_AP"] = _nanmean(ap[idx])
        out[f"{g}_F1"] = _nanmean(f1[idx])
        out[f"{g}_recall"] = _nanmean(rec[idx])
        out[f"{g}_collapsed"] = int(np.sum(f1[idx] == 0))  # NaN == 0 is False
        out[f"{g}_n_eval"] = int(np.sum(~np.isnan(ap[idx])))
    dis = np.arange(ap.shape[0]) != normal_idx
    out["ML_AUC"] = _nanmean(auc[dis])
    out["ML_mAP"] = _nanmean(ap[dis])
    out["ML_F1"] = _nanmean(f1[dis])
    return out


def summary_metric(key: str, groups: Mapping[str, Sequence[Union[int, str]]] = GROUPS,
                   thr: float = 0.5) -> Callable[[np.ndarray, np.ndarray], float]:
    """Return ``metric_fn(logits, labels) -> float`` for one ``rare_summary`` key, e.g. 'rare_AP'."""
    def fn(logits: np.ndarray, labels: np.ndarray) -> float:
        return float(rare_summary(logits, labels, groups, thr)[key])
    fn.__name__ = f"summary_{key}"
    return fn


# --------------------------------------------------------------------------- bootstrap
def _resample_indices(n: int, B: int, seed: int) -> np.ndarray:
    """[B, n] image indices drawn with replacement; same (n, B, seed) -> same indices."""
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def _percentile_ci(samples: np.ndarray, alpha: float) -> Tuple[float, float]:
    ok = samples[~np.isnan(samples)]
    if ok.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(ok, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_ci(metric_fn: Callable[[np.ndarray, np.ndarray], float], logits: ArrayLike,
                 labels: ArrayLike, B: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap over images (rows). ``metric_fn(logits, labels) -> float``.

    Returns dict(point, lo, hi, se, n_nan, samples[B]). Resamples where the metric is NaN
    (undefined, e.g. no evaluable class) are ignored in lo/hi/se and counted in n_nan.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    assert logits.shape == labels.shape and logits.ndim == 2
    idx = _resample_indices(len(labels), B, seed)
    samples = np.empty(B)
    for b in range(B):
        samples[b] = metric_fn(logits[idx[b]], labels[idx[b]])
    lo, hi = _percentile_ci(samples, alpha)
    ok = samples[~np.isnan(samples)]
    return dict(point=float(metric_fn(logits, labels)), lo=lo, hi=hi,
                se=float(ok.std(ddof=1)) if ok.size > 1 else float("nan"),
                n_nan=int(np.isnan(samples).sum()), samples=samples)


def paired_bootstrap_diff(metric_fn: Callable[[np.ndarray, np.ndarray], float], logits_a: ArrayLike,
                          logits_b: ArrayLike, labels: ArrayLike, B: int = 2000, seed: int = 0,
                          alpha: float = 0.05) -> dict:
    """Paired bootstrap of ``metric(A) - metric(B)`` using identical resampled image indices.

    Returns dict(diff, lo, hi, p_value, prob_a_better, metric_a, metric_b, n_nan, samples[B]).
    p_value: two-sided bootstrap p-value for diff == 0, 2*min(P(d<=0), P(d>=0)) with +1 smoothing.
    The resample indices equal those of ``bootstrap_ci`` for the same (N, B, seed).
    """
    la = np.asarray(logits_a, dtype=np.float64)
    lb = np.asarray(logits_b, dtype=np.float64)
    labels = np.asarray(labels)
    assert la.shape == lb.shape == labels.shape and la.ndim == 2
    idx = _resample_indices(len(labels), B, seed)
    d = np.empty(B)
    for b in range(B):
        i = idx[b]
        y = labels[i]
        d[b] = metric_fn(la[i], y) - metric_fn(lb[i], y)
    ok = d[~np.isnan(d)]
    lo, hi = _percentile_ci(d, alpha)
    if ok.size:
        p = min(1.0, 2.0 * (min(np.sum(ok <= 0), np.sum(ok >= 0)) + 1) / (ok.size + 1))
        better = float(np.mean(ok > 0))
    else:
        p, better = float("nan"), float("nan")
    ma, mb = float(metric_fn(la, labels)), float(metric_fn(lb, labels))
    return dict(diff=ma - mb, lo=lo, hi=hi, p_value=float(p), prob_a_better=better,
                metric_a=ma, metric_b=mb, n_nan=int(np.isnan(d).sum()), samples=d)


# --------------------------------------------------------------------------- OOF pooling
def pool_oof(run_root: Union[str, Path], run_id: str, n_images: int,
             folds: Sequence[int] = range(5)) -> Tuple[np.ndarray, np.ndarray]:
    """Pool ``oof_logits.npy`` / ``oof_idx.npy`` of all folds into global image order.

    Returns (logits [n_images, C] indexed by global image index, fold_of_image [n_images]).
    Raises AssertionError unless every image appears in exactly one fold's test set.
    """
    run_dir = Path(run_root) / run_id
    all_idx, all_logits, all_fold = [], [], []
    for k in folds:
        d = run_dir / f"fold{k}"
        idx = np.load(d / "oof_idx.npy")
        lg = np.load(d / "oof_logits.npy")
        assert idx.ndim == 1 and lg.ndim == 2 and lg.shape[0] == idx.shape[0], f"fold{k}: bad shapes"
        all_idx.append(idx.astype(np.int64))
        all_logits.append(lg)
        all_fold.append(np.full(idx.shape[0], k, dtype=np.int64))
    idx = np.concatenate(all_idx)
    lg = np.concatenate(all_logits)
    fo = np.concatenate(all_fold)
    assert idx.shape[0] == n_images, f"pooled {idx.shape[0]} predictions for {n_images} images"
    counts = np.bincount(idx, minlength=n_images)
    assert idx.min() >= 0 and idx.max() < n_images and (counts == 1).all(), (
        f"images not covered exactly once: missing={int((counts == 0).sum())} "
        f"duplicated={int((counts > 1).sum())}")
    pooled = np.empty((n_images, lg.shape[1]), dtype=lg.dtype)
    fold_of = np.empty(n_images, dtype=np.int64)
    pooled[idx] = lg
    fold_of[idx] = fo
    return pooled, fold_of
