"""Tests for metrics.py and engine.py.   Run:  pytest -q test_engine_metrics.py

The engine tests inject small fake ``data`` / ``models`` / ``losses`` modules that follow the
documented public API (tiny CNN, 16x16 images, 64 images, 4 folds), so they run on CPU in seconds
and need neither RETFound weights nor the real cache.
"""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

import engine
import metrics as M

# =========================================================================== metrics tests
def _random_problem(n=600, c=20, seed=0, round_to=1):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < np.linspace(0.5, 0.02, c)).astype(np.float32)
    y[:, 5] = 0  # a class with no positives
    s = np.round(rng.normal(size=(n, c)) + 1.5 * y, round_to)  # rounding -> many tied scores
    return s, y


def test_ap_matches_sklearn_with_ties_and_empty_class():
    s, y = _random_problem()
    ap = M.per_class_ap(s, y)
    ref = np.array([average_precision_score(y[:, c], s[:, c]) if y[:, c].sum() else np.nan
                    for c in range(y.shape[1])])
    assert np.isnan(ap[5]) and np.isnan(ref[5])
    np.testing.assert_allclose(ap, ref, atol=1e-12, equal_nan=True)
    # duplicated rows (what a bootstrap resample produces) must also match
    idx = np.random.default_rng(1).integers(0, len(y), len(y))
    ap2 = M.per_class_ap(s[idx], y[idx])
    ref2 = np.array([average_precision_score(y[idx, c], s[idx, c]) if y[idx, c].sum() else np.nan
                     for c in range(y.shape[1])])
    np.testing.assert_allclose(ap2, ref2, atol=1e-12, equal_nan=True)


def test_auc_matches_sklearn():
    s, y = _random_problem(seed=2)
    ref = np.array([roc_auc_score(y[:, c], s[:, c]) if y[:, c].sum() else np.nan for c in range(y.shape[1])])
    np.testing.assert_allclose(M.per_class_auc(s, y), ref, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("thr", [0.5, 0.3, 0.8])
def test_f1_recall_match_sklearn(thr):
    s, y = _random_problem(seed=3, round_to=3)
    f1, rec = M.f1_recall_at_threshold(s, y, thr)
    pred = 1.0 / (1.0 + np.exp(-s)) >= thr
    for c in range(y.shape[1]):
        if y[:, c].sum() == 0:
            assert np.isnan(f1[c]) and np.isnan(rec[c])
        else:
            assert f1[c] == pytest.approx(f1_score(y[:, c], pred[:, c], zero_division=0), abs=1e-12)
            assert rec[c] == pytest.approx(recall_score(y[:, c], pred[:, c], zero_division=0), abs=1e-12)


def test_rare_summary_values_collapsed_and_no_positive_class():
    s, y = _random_problem(n=800, seed=4, round_to=3)
    rare = M.GROUPS["rare"]
    s[:, rare[0]] = -10.0  # never predicted positive -> collapsed (class has positives)
    out = M.rare_summary(s, y, M.GROUPS)
    ap = np.array([average_precision_score(y[:, c], s[:, c]) if y[:, c].sum() else np.nan
                   for c in range(20)])
    f1 = np.array([f1_score(y[:, c], s[:, c] >= 0, zero_division=0) if y[:, c].sum() else np.nan
                   for c in range(20)])
    assert out["rare_AP"] == pytest.approx(np.nanmean(ap[rare]))
    assert out["rare_F1"] == pytest.approx(np.nanmean(f1[rare]))
    assert out["rare_collapsed"] == int(np.sum(f1[rare] == 0)) >= 1
    assert out["head_AP"] == pytest.approx(np.nanmean(ap[M.GROUPS["head"]]))
    dis = [c for c in range(20) if c != M.NORMAL_IDX]
    assert out["ML_mAP"] == pytest.approx(np.nanmean(ap[dis]))
    assert out["ML_F1"] == pytest.approx(np.nanmean(f1[dis]))
    aucs = [roc_auc_score(y[:, c], s[:, c]) for c in dis if y[:, c].sum()]
    assert out["ML_AUC"] == pytest.approx(np.mean(aucs))
    assert M.mean_disease_ap(s, y) == pytest.approx(out["ML_mAP"])
    # class 5 (MH..) has no positives here: it must not be counted as evaluated nor as collapsed
    assert out["head_n_eval"] == len(M.GROUPS["head"]) - 1
    assert 5 in M.GROUPS["head"] and not np.isnan(out["head_F1"])
    names = M.rare_summary(s, y, {"rare": M._GROUP_NAMES["rare"]})  # label names work too
    assert names["rare_AP"] == pytest.approx(out["rare_AP"])


def test_bootstrap_ci_reproducible_fast_and_sane():
    rng = np.random.default_rng(0)
    n, c = 2208, 20
    y = (rng.random((n, c)) < np.linspace(0.4, 0.014, c)).astype(np.float32)
    s = rng.normal(size=(n, c)) + 2 * y
    fn = M.summary_metric("rare_AP")
    t = time.time()
    r1 = M.bootstrap_ci(fn, s, y, B=2000, seed=7)
    dt = time.time() - t
    print(f"\n2000 bootstrap resamples of rare_AP on 2208x20: {dt:.1f}s")
    assert dt < 180
    r2 = M.bootstrap_ci(fn, s, y, B=50, seed=7)
    np.testing.assert_array_equal(r1["samples"][:50], r2["samples"])  # same seed -> same resamples
    assert r1["point"] == pytest.approx(fn(s, y))
    assert r1["lo"] < r1["point"] < r1["hi"] and r1["hi"] - r1["lo"] < 0.2


def test_paired_bootstrap_uses_identical_indices():
    rng = np.random.default_rng(1)
    n = 300
    labels = (rng.random((n, 20)) < 0.2).astype(np.float32)
    a = rng.normal(size=(n, 20))
    b = a * 2.0 + 0.5
    mean0 = lambda lg, y: float(lg[:, 0].mean())  # noqa: E731
    res = M.paired_bootstrap_diff(mean0, a, b, labels, B=200, seed=3)
    ca = M.bootstrap_ci(mean0, a, labels, B=200, seed=3)
    cb = M.bootstrap_ci(mean0, b, labels, B=200, seed=3)
    np.testing.assert_allclose(res["samples"], ca["samples"] - cb["samples"], atol=1e-12)
    # identical models -> difference exactly zero in every resample
    same = M.paired_bootstrap_diff(M.summary_metric("rare_AP"), a, a, labels, B=100, seed=0)
    assert same["lo"] == same["hi"] == 0.0 and same["diff"] == 0.0 and same["p_value"] == 1.0
    # a clearly better model gets a positive interval
    good = labels * 3.0 + rng.normal(size=labels.shape)
    bad = rng.normal(size=labels.shape)
    d = M.paired_bootstrap_diff(M.summary_metric("ML_mAP"), good, bad, labels, B=200, seed=0)
    assert d["lo"] > 0 and d["p_value"] < 0.05 and d["prob_a_better"] == 1.0


# =========================================================================== fake project modules
N_IMG, N_FOLDS, DIM = 64, 4, 12


class _FakeHeads(nn.Module):
    def __init__(self, D, n_labels=20, hidden=128, p=0.1):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(n_labels, D, hidden) * 0.1)
        self.b1 = nn.Parameter(torch.zeros(n_labels, hidden))
        self.w2 = nn.Parameter(torch.randn(n_labels, hidden, 1) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(n_labels, 1))
        self.drop = nn.Dropout(p)

    def forward(self, x):
        h = self.drop(torch.nn.functional.gelu(torch.einsum("bd,ldh->blh", x, self.w1) + self.b1))
        return (torch.einsum("blh,lho->blo", h, self.w2) + self.b2).squeeze(-1)


class _FakeClassifier(nn.Module):
    kind = "cnn"

    def __init__(self, encoder, heads):
        super().__init__()
        self.encoder, self.heads = encoder, heads

    def forward(self, x):
        return self.heads(self.encoder(x))


def _make_fakes(tmp_path: Path):
    rng = np.random.default_rng(0)
    labels = (rng.random((N_IMG, 20)) < 0.3).astype(np.float32)
    images = rng.integers(0, 256, (N_IMG, 16, 16, 3), dtype=np.uint8)
    feats = rng.normal(size=(N_IMG, 1 + 3, DIM)).astype(np.float32)
    (tmp_path / "cache").mkdir(exist_ok=True)
    np.save(tmp_path / "cache" / "features_toy.npy", feats)
    folds = []
    for k in range(N_FOLDS):
        test = np.arange(N_IMG)[k::N_FOLDS]
        rest = np.setdiff1d(np.arange(N_IMG), test)
        folds.append(dict(train=rest[:-5].tolist(), val=rest[-5:].tolist(), test=test.tolist()))
    (tmp_path / "folds.json").write_text(json.dumps(folds))

    data = types.ModuleType("data")
    models = types.ModuleType("models")
    losses = types.ModuleType("losses")

    class RetinaDataset(Dataset):
        def __init__(self, images, labels, indices, train, seed=0):
            self.images, self.labels, self.indices, self.train, self.seed, self.epoch = (
                images, labels, np.asarray(indices), train, seed, 0)

        def set_epoch(self, e):
            self.epoch = e

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            g = int(self.indices[i])
            x = torch.from_numpy(self.images[g]).permute(2, 0, 1).float() / 255.0
            if self.train:
                gen = torch.Generator().manual_seed(self.seed * 7919 + self.epoch * 104729 + g)
                if torch.rand(1, generator=gen).item() < 0.5:
                    x = x.flip(-1)
            return x, torch.from_numpy(self.labels[g]), g

    class FeatureDataset(Dataset):
        def __init__(self, features, labels, indices, train, seed=0):
            self.f, self.labels, self.indices, self.train, self.seed, self.epoch = (
                features, labels, np.asarray(indices), train, seed, 0)

        def set_epoch(self, e):
            self.epoch = e

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            g = int(self.indices[i])
            view = 0
            if self.train:
                gen = torch.Generator().manual_seed(self.seed * 31 + self.epoch * 977 + g)
                view = 1 + int(torch.randint(0, self.f.shape[1] - 1, (1,), generator=gen))
            return torch.from_numpy(np.array(self.f[g, view])), torch.from_numpy(self.labels[g]), g

    def make_loader(dataset, batch_size, shuffle, sampler_indices=None, num_workers=2, seed=0,
                    pin_memory=None, drop_last=None, mp_context=None):
        ds = dataset
        if sampler_indices is not None:
            pos = {int(g): p for p, g in enumerate(dataset.indices)}
            ds = Subset(dataset, [pos[int(g)] for g in sampler_indices])
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=bool(drop_last),
                          generator=torch.Generator().manual_seed(seed))

    data.RetinaDataset, data.FeatureDataset, data.make_loader = RetinaDataset, FeatureDataset, make_loader
    data.load_cache = lambda cache_dir, mmap=False: (images, labels, [str(i) for i in range(N_IMG)])
    data.load_folds = lambda path, fold: tuple(np.array(json.loads(Path(path).read_text())[fold][k], dtype=np.int64)
                                               for k in ("train", "val", "test"))

    def label_stats(lbl, train_idx):
        c = lbl[train_idx].sum(0).astype(np.int64)
        pri = (c / len(train_idx)).astype(np.float32)
        return c, pri, ((len(train_idx) - c) / np.maximum(c, 1)).astype(np.float32)

    data.label_stats = label_stats

    def build_model(backbone, method, lora_r=16, lora_alpha=32, lora_dropout=0.1, *, weights_path=None,
                    n_labels=20, head_hidden=128, head_dropout=0.1, seed=0, **kw):
        torch.manual_seed(seed)
        enc = nn.Sequential(nn.Conv2d(3, DIM, 3, stride=2, padding=1), nn.BatchNorm2d(DIM), nn.ReLU(),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        return _FakeClassifier(enc, _FakeHeads(DIM, n_labels, head_hidden, head_dropout))

    def param_groups(model, head_lr, adapter_lr, weight_decay):
        return [dict(params=list(model.heads.parameters()), lr=head_lr, weight_decay=weight_decay),
                dict(params=[p for p in model.encoder.parameters() if p.requires_grad], lr=adapter_lr,
                     weight_decay=weight_decay)]

    def save_trainable(model, path):
        keep = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
        torch.save({k: v for k, v in model.state_dict().items() if k in keep}, path)

    def load_trainable(model, path):
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)

    models.GroupedMLPHeads, models.build_model, models.param_groups = _FakeHeads, build_model, param_groups
    models.save_trainable, models.load_trainable = save_trainable, load_trainable
    models.set_grad_checkpointing = lambda model, enable=True: None

    losses.build_loss = lambda name, train_labels, **hp: nn.BCEWithLogitsLoss()

    def lp_ros_indices(train_labels, train_idx, ratio=0.1, seed=0):
        rng = np.random.default_rng(seed)
        extra = rng.choice(train_idx, size=max(1, int(ratio * len(train_idx))), replace=True)
        return np.concatenate([train_idx, extra])

    losses.lp_ros_indices = lp_ros_indices
    return dict(data=data, models=models, losses=losses), labels


@pytest.fixture()
def toy(tmp_path, monkeypatch):
    mods, labels = _make_fakes(tmp_path)
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, m)
    torch.set_num_threads(1)
    cfg = dict(backbone="toy", method="full", loss="bce", lr=1e-3, epochs=2, warmup_epochs=1, patience=5,
               batch_size=32, micro_batch=8, num_workers=0, seed=0,
               cache_dir=str(tmp_path / "cache"), folds_path=str(tmp_path / "folds.json"), verbose=False)
    return cfg, tmp_path, labels


# =========================================================================== engine tests
def test_make_run_id():
    base = dict(backbone="retfound", method="lora", loss="bce", lr=2e-4, seed=0)
    assert engine.make_run_id(base) == "retfound_lora_bce_lr2e-4_s0"
    assert engine.make_run_id({**base, "method": "dora", "loss": "poly1", "loss_hp": {"eps": 2}, "lr": 1e-4}) \
        == "retfound_dora_poly1-eps2_lr1e-4_s0"
    assert engine.make_run_id({**base, "loss": "la", "loss_hp": {"tau": 0.5}}) == "retfound_lora_la-tau0.5_lr2e-4_s0"
    assert engine.make_run_id({"backbone": "retfound", "method": "frozen", "loss": "bce"}) \
        == "retfound_frozen_bce_lr1e-3_s0"
    assert engine.make_run_id(base) == engine.make_run_id(dict(reversed(list(base.items()))))  # order-free


def test_toy_run_fold_crash_resume_matches_uninterrupted(toy, monkeypatch):
    cfg, tmp, labels = toy
    out_a, out_b = tmp / "runs_straight", tmp / "runs_crash"
    straight = engine.run_fold(cfg, 1, out_a)
    assert straight["status"] == "done" and straight["epochs_run"] == 2
    assert straight["accum_steps"] == 4 and straight["trainable_params"] > 0

    # simulated crash: epoch 0 completes (last.pt written), epoch 1 dies before training
    real = engine._train_one_epoch
    calls = {"n": 0}

    def crashing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated Kaggle session death")
        return real(*a, **k)

    monkeypatch.setattr(engine, "_train_one_epoch", crashing)
    with pytest.raises(RuntimeError, match="simulated"):
        engine.run_fold(cfg, 1, out_b)
    fold_dir = out_b / engine.make_run_id(cfg) / "fold1"
    assert (fold_dir / "last.pt").exists() and not (fold_dir / "stats.json").exists()
    assert len(fold_dir.joinpath("history.csv").read_text().strip().splitlines()) == 2  # header + epoch 1

    monkeypatch.setattr(engine, "_train_one_epoch", real)
    resumed = engine.run_fold(cfg, 1, out_b)
    assert resumed["status"] == "done" and resumed["n_resumes"] == 1 and resumed["epochs_run"] == 2
    assert not (fold_dir / "last.pt").exists()
    for f in ("oof_logits.npy", "oof_idx.npy", "history.csv", "config.json", "best_trainable.pt", "stats.json"):
        assert (fold_dir / f).exists(), f
    da = out_a / engine.make_run_id(cfg) / "fold1"
    np.testing.assert_allclose(np.load(fold_dir / "oof_logits.npy"), np.load(da / "oof_logits.npy"), atol=1e-5)
    assert resumed["best_epoch"] == straight["best_epoch"]
    assert resumed["best_val_ap_reloaded"] == pytest.approx(resumed["best_val_ap"], abs=1e-4)

    # finished folds are skipped (training must not run again)
    monkeypatch.setattr(engine, "_train_one_epoch", lambda *a, **k: pytest.fail("trained a finished fold"))
    assert engine.run_fold(cfg, 1, out_b)["status"] == "skipped"

    # resuming with different hyper-parameters is refused
    (fold_dir / "last.pt").write_bytes(b"x")  # pretend an unfinished run
    (fold_dir / "stats.json").unlink()
    with pytest.raises(ValueError, match="different hyper-parameters"):
        engine.run_fold({**cfg, "epochs": 3}, 1, out_b)


def test_gradient_accumulation_counts_steps(toy):
    cfg, tmp, _ = toy
    st = engine.run_fold({**cfg, "epochs": 1, "warmup_epochs": 0}, 0, tmp / "runs_acc")
    # 43 train images, micro-batch 8 (drop_last) -> 5 micro-batches -> accum groups (4, 1) -> 2 steps
    assert st["n_train"] == 43 and st["steps_per_epoch"] == 2


def test_lp_ros_and_early_stopping_paths(toy):
    cfg, tmp, _ = toy
    st = engine.run_fold({**cfg, "loss": "lp_ros", "loss_hp": {"ratio": 0.5}, "epochs": 6, "patience": 1},
                         2, tmp / "runs_ros")
    assert st["n_train_samples_per_epoch"] == 43 + int(0.5 * 43)
    assert st["epochs_run"] <= 6 and st["best_epoch"] <= st["epochs_run"]
    hist = (tmp / "runs_ros" / engine.make_run_id({**cfg, "loss": "lp_ros", "loss_hp": {"ratio": 0.5}})
            / "fold2" / "history.csv").read_text().splitlines()
    assert hist[0].startswith("epoch,train_loss,val_loss,val_ap")


def test_frozen_features_path(toy):
    cfg, tmp, _ = toy
    fz = {**cfg, "method": "frozen", "lr": None, "head_lr": 1e-3, "epochs": 2}
    st = engine.run_fold(fz, 0, tmp / "runs_fz")
    assert st["status"] == "done" and st["total_params"] == st["trainable_params"]


def test_experiment_pools_every_image_exactly_once_and_budget(toy, capsys):
    cfg, tmp, labels = toy
    out = tmp / "runs_exp"
    cfgs = [cfg, {**cfg, "loss": "lp_ros", "lr": 5e-4}]
    res = engine.run_experiment(cfgs, list(range(N_FOLDS)), out, time_budget_hours=None, epoch_log=False)
    assert [r["status"] for r in res] == ["done"] * (2 * N_FOLDS)
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[")]
    assert len(lines) == 2 * N_FOLDS  # one progress line per fold
    for c in cfgs:
        rid = engine.make_run_id(c)
        pooled, fold_of = M.pool_oof(out, rid, N_IMG, range(N_FOLDS))
        assert pooled.shape == (N_IMG, 20) and np.isfinite(pooled).all()
        assert sorted(np.bincount(fold_of)) == [N_IMG // N_FOLDS] * N_FOLDS
        for k in range(N_FOLDS):  # pooled rows really are that fold's predictions
            idx = np.load(out / rid / f"fold{k}" / "oof_idx.npy")
            np.testing.assert_array_equal(pooled[idx], np.load(out / rid / f"fold{k}" / "oof_logits.npy"))
        assert np.isfinite(M.rare_summary(pooled, labels, M.GROUPS)["ML_mAP"])

    # second call: everything skipped
    res2 = engine.run_experiment(cfgs, list(range(N_FOLDS)), out, epoch_log=False)
    assert all(r["status"] == "skipped" for r in res2)

    # budget: nothing is started when the budget (minus safety margin) is already used up
    res3 = engine.run_experiment([{**cfg, "lr": 2e-3}], [0, 1], tmp / "runs_budget", time_budget_hours=0.0001,
                                 epoch_log=False)
    assert [r["status"] for r in res3] == ["not_started", "not_started"]


def test_pool_oof_detects_duplicates_and_gaps(toy):
    cfg, tmp, _ = toy
    out = tmp / "runs_pool"
    engine.run_experiment([cfg], list(range(N_FOLDS)), out, epoch_log=False)
    rid = engine.make_run_id(cfg)
    f0 = out / rid / "fold0" / "oof_idx.npy"
    good = np.load(f0)
    bad = good.copy()
    bad[0] = np.load(out / rid / "fold1" / "oof_idx.npy")[0]  # image now appears twice, another never
    np.save(f0, bad)
    with pytest.raises(AssertionError, match="exactly once"):
        M.pool_oof(out, rid, N_IMG, range(N_FOLDS))
    np.save(f0, good)
    with pytest.raises(AssertionError):
        M.pool_oof(out, rid, N_IMG + 1, range(N_FOLDS))
