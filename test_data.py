"""Tests and demos for data.py (no pytest needed; pytest also collects test_*).

  python test_data.py test                       # unit tests on synthetic data
  python test_data.py grid [--cache_dir D]       # 2x4 grid of 8 augmented images -> aug_grid.png
  python test_data.py throughput [--cache_dir D --folds F --fold 0]
  python test_data.py all
Without --cache_dir, grid/throughput use synthetic noise (same sizes as MuReD).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import data as D

MEAN = torch.tensor(D.IMAGENET_MEAN).view(3, 1, 1)
STD = torch.tensor(D.IMAGENET_STD).view(3, 1, 1)


def synthetic(n: int = 48, seed: int = 0):
    """Noise images inside a circular field of view, random 0/1 labels."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:224, :224]
    fov = (((yy - 112) ** 2 + (xx - 112) ** 2) < 108 ** 2)[..., None]
    images = np.zeros((n, 224, 224, 3), np.uint8)
    for i in range(n):
        images[i] = rng.integers(60, 200, size=(224, 224, 3), dtype=np.uint8) * fov
    labels = (rng.random((n, 20)) < 0.2).astype(np.float32)
    return images, labels


def _collect(loader):
    xs, ys, ids = [], [], []
    for x, y, i in loader:
        xs.append(x), ys.append(y), ids.append(i)
    return torch.cat(xs), torch.cat(ys), torch.cat(ids)


def test_shapes_dtypes():
    imgs, labs = synthetic(32)
    idx = np.arange(0, 32, 2)
    assert imgs.dtype == np.uint8 and imgs.shape == (32, 224, 224, 3)
    for train in (True, False):
        ds = D.RetinaDataset(imgs, labs, idx, train)
        x, y, i = ds[3]
        assert x.shape == (3, 224, 224) and x.dtype == torch.float32
        assert y.shape == (20,) and y.dtype == torch.float32 and i == idx[3]
        assert torch.equal(y, torch.from_numpy(labs[idx[3]]))
        xb, yb, ib = next(iter(D.make_loader(ds, 8, shuffle=train, num_workers=0)))
        assert xb.shape == (8, 3, 224, 224) and yb.shape == (8, 20) and ib.dtype == torch.int64
    ev = _collect(D.make_loader(D.RetinaDataset(imgs, labs, idx, False), 5, False, num_workers=0))
    assert ev[2].tolist() == idx.tolist(), "eval loader must keep dataset order"


def test_eval_has_no_augmentation():
    imgs, labs = synthetic(16)
    idx = np.arange(16)
    ds = D.RetinaDataset(imgs, labs, idx, False)
    for k in range(4):
        ref = (torch.from_numpy(imgs[k]).permute(2, 0, 1).float() / 255 - MEAN) / STD
        for ep in (0, 1, 2):
            ds.set_epoch(ep)
            assert torch.allclose(ds[k][0], ref, atol=1e-5), (k, ep)


def test_train_augmentation_changes_and_is_reproducible():
    imgs, labs = synthetic(16)
    idx = np.arange(16)
    a, b = (D.RetinaDataset(imgs, labs, idx, True, seed=0) for _ in range(2))
    ev = D.RetinaDataset(imgs, labs, idx, False)
    assert all(torch.equal(a[k][0], b[k][0]) for k in range(4)), "same seed/epoch must match"
    assert any(not torch.equal(a[k][0], ev[k][0]) for k in range(4)), "train must augment"
    first = [a[k][0] for k in range(4)]
    a.set_epoch(1)
    assert any(not torch.equal(a[k][0], first[k]) for k in range(4)), "epoch must change augmentation"
    c = D.RetinaDataset(imgs, labs, idx, True, seed=1)
    assert any(not torch.equal(c[k][0], first[k]) for k in range(4)), "seed must change augmentation"
    torch.manual_seed(5)
    state = torch.get_rng_state()
    D.RetinaDataset(imgs, labs, idx, True)[0]
    assert torch.equal(torch.get_rng_state(), state), "global torch RNG must be untouched"
    # loader level: identical with 0 and 2 workers, same seed
    ds = D.RetinaDataset(imgs, labs, idx, True, seed=0)
    ref = _collect(D.make_loader(ds, 4, True, num_workers=0, seed=0))
    ds2 = D.RetinaDataset(imgs, labs, idx, True, seed=0)
    if os.name != "nt":
        got = _collect(D.make_loader(ds2, 4, True, num_workers=2, seed=0))
        assert torch.equal(ref[0], got[0]) and torch.equal(ref[2], got[2]), "num_workers must not matter"


def test_rotation_fills_black():
    """White image: after rotation + jitter a corner must be dark while the centre stays bright."""
    labs = np.zeros((4, 20), np.float32)
    ds = D.RetinaDataset(np.full((4, 224, 224, 3), 255, np.uint8), labs, np.arange(4), True)
    hits = 0
    for ep in range(8):
        ds.set_epoch(ep)
        for k in range(4):
            raw = (ds[k][0] * STD + MEAN).clamp(0, 1)  # back to [0,1]
            corners = raw[:, [0, 0, -1, -1], [0, -1, 0, -1]]
            assert raw[:, 112, 112].min() > 0.6, "centre should stay bright"
            hits += int((corners < 0.3).all(dim=0).any())
    assert hits >= 20, f"only {hits}/32 samples show black rotation fill in a corner"


def test_label_stats_uses_train_only():
    lab = np.zeros((100, 20), np.float32)
    lab[:40, 0] = 1
    lab[:2, 1] = 1
    lab[:1, 2] = 1
    lab[80:, 4] = 1  # only in the held-out rows
    counts, priors, pw = D.label_stats(lab, np.arange(80))
    assert counts.dtype == np.int64 and priors.dtype == np.float32 and pw.dtype == np.float32
    assert counts[0] == 40 and counts[1] == 2 and counts[4] == 0
    assert np.isclose(priors[0], 0.5) and priors[3] > 0
    assert np.isclose(pw[0], 1.0) and np.isclose(pw[1], 39.0)
    assert pw[2] == 50.0 and pw[3] == 50.0 and pw.max() <= 50.0


def test_loader_duplicates_and_epochs():
    imgs, labs = synthetic(16)
    idx = np.arange(0, 16)
    ds = D.RetinaDataset(imgs, labs, idx, True)
    dup = np.concatenate([idx[:4]] * 3)
    xs, _, ids = _collect(D.make_loader(ds, 4, True, sampler_indices=dup, num_workers=0))
    assert sorted(ids.tolist()) == sorted(dup.tolist())
    for g in idx[:4]:
        rows = xs[ids == g]
        assert len(rows) == 3 and not torch.equal(rows[0], rows[1]) and not torch.equal(rows[1], rows[2]), \
            "duplicates must get different augmentations"
    loader = D.make_loader(ds, 4, False, sampler_indices=dup, num_workers=0)
    e0, _, i0 = _collect(loader)
    e1, _, i1 = _collect(loader)
    assert i0.tolist() == dup.tolist() == i1.tolist(), "no-shuffle keeps list order"
    assert loader.epoch == 2 and not torch.equal(e0, e1), "epoch must advance augmentation"
    loader.set_epoch(0)
    assert torch.equal(_collect(loader)[0], e0), "set_epoch(0) must replay epoch 0"
    try:
        D.make_loader(D.RetinaDataset(imgs, labs, idx[:8], True), 4, True, sampler_indices=[12], num_workers=0)
        raise RuntimeError("expected AssertionError")
    except AssertionError:
        pass


def test_feature_dataset():
    rng = np.random.default_rng(0)
    N, K, Dm = 20, 3, 16
    feats = rng.standard_normal((N, 1 + K, Dm)).astype(np.float16)
    labs = (rng.random((N, 20)) < 0.2).astype(np.float32)
    idx = np.arange(0, N, 2)
    ev = D.FeatureDataset(feats, labs, idx, False)
    for k in range(len(idx)):
        f, y, g = ev[k]
        assert f.shape == (Dm,) and f.dtype == torch.float32 and g == idx[k]
        assert np.array_equal(f.numpy(), feats[idx[k], 0].astype(np.float32))
    tr = D.FeatureDataset(feats, labs, idx, True)
    seen = set()
    for ep in range(60):
        tr.set_epoch(ep)
        f = tr[0][0].numpy()
        v = [j for j in range(1 + K) if np.array_equal(f, feats[idx[0], j].astype(np.float32))]
        assert len(v) == 1
        seen.add(v[0])
        assert torch.equal(tr[0][0], tr[0][0])
    assert seen == set(range(1 + K)), f"views seen: {seen}"
    loader = D.make_loader(tr, 5, True, num_workers=0)
    fb, yb, ib = next(iter(loader))
    assert fb.shape == (5, Dm) and yb.shape == (5, 20)


def test_spawn_workers_with_memmap():
    """Windows-style spawn workers: dataset must pickle small and match 0-worker output."""
    import pickle
    imgs, labs = synthetic(16)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        np.save(Path(t) / "images.npy", imgs)
        np.save(Path(t) / "labels.npy", labs)
        mm, lb, _ = D.load_cache(t, mmap=True)
        ds = D.RetinaDataset(mm, lb, np.arange(16), True, seed=0)
        blob = pickle.dumps(ds)
        assert len(blob) < 200_000, f"pickled dataset is {len(blob)} bytes; memmap not shipped by path"
        assert torch.equal(pickle.loads(blob)[3][0], ds[3][0])
        ref = _collect(D.make_loader(ds, 4, True, num_workers=0, seed=0))
        got = _collect(D.make_loader(ds, 4, True, num_workers=2, seed=0, mp_context="spawn"))
        assert torch.equal(ref[0], got[0]) and torch.equal(ref[2], got[2])
        del ds, mm


def test_cache_and_folds_roundtrip():
    imgs, labs = synthetic(10)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        np.save(t / "images.npy", imgs)
        np.save(t / "labels.npy", labs)
        (t / "ids.json").write_text(json.dumps([f"img{i}" for i in range(10)]))
        im2, lb2, ids = D.load_cache(t)
        assert im2.dtype == np.uint8 and np.array_equal(im2, imgs) and lb2.dtype == np.float32
        assert np.array_equal(lb2, labs) and ids[3] == "img3"
        fold = {"train_idx": [0, 1, 2, 3, 4], "inner_val_idx": [5, 6], "test_idx": [7, 8, 9]}
        (t / "folds.json").write_text(json.dumps({"folds": [fold]}))
        tr, iv, te = D.load_folds(t / "folds.json", 0)
        assert tr.dtype == np.int64 and tr.tolist() == [0, 1, 2, 3, 4] and te.tolist() == [7, 8, 9]
        fold["test_idx"] = [4, 8, 9]
        (t / "bad.json").write_text(json.dumps([fold]))
        try:
            D.load_folds(t / "bad.json", 0)
            raise RuntimeError("expected AssertionError")
        except AssertionError:
            pass


def run_tests():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"PASS {name} ({time.perf_counter() - t0:.1f}s)")
    print(f"{len(tests)} tests passed")


# --------------------------------------------------------------------------- #
# Demos
# --------------------------------------------------------------------------- #
def _get_data(args, n_synth):
    if args.cache_dir:
        images, labels, _ = D.load_cache(args.cache_dir, mmap=True)  # mmap: cheap to pickle for spawn workers
        train_idx = D.load_folds(args.folds, args.fold)[0] if args.folds else np.arange(len(images))
        return images, labels, train_idx
    images, labels = synthetic(n_synth)
    return images, labels, np.arange(n_synth)


def save_grid(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    images, labels, train_idx = _get_data(args, 8)
    ds = D.RetinaDataset(images, labels, train_idx[:1], True, seed=0)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3))
    for ep, ax in enumerate(axes.ravel()):
        ds.set_epoch(ep)
        x = ds[0][0] * STD + MEAN
        ax.imshow(x.clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(f"augmented, epoch {ep}")
        ax.axis("off")
    fig.suptitle(f"8 augmentations of image {int(train_idx[0])}")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


def throughput(args):
    images, labels, train_idx = _get_data(args, 2208)
    ds = D.RetinaDataset(images, labels, train_idx, True)
    print(f"cpus={os.cpu_count()} torch_threads={torch.get_num_threads()} train_images={len(ds)} batch={args.batch}")
    for w in [int(v) for v in args.workers.split(",")]:
        it = iter(D.make_loader(ds, args.batch, True, num_workers=w))
        next(it)  # warm-up: worker start-up and first batch
        n, t0 = 0, time.perf_counter()
        for k, (x, _, _) in enumerate(it):
            n += len(x)
            if k + 1 >= args.max_batches:
                break
        dt = time.perf_counter() - t0
        print(f"num_workers={w}: {n / dt:7.1f} img/s  -> ~{len(ds) / (n / dt):5.1f} s per epoch of data loading")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["test", "grid", "throughput", "all"])
    p.add_argument("--cache_dir")
    p.add_argument("--folds")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--out", default="aug_grid.png")
    p.add_argument("--workers", default="0,2,4")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max_batches", type=int, default=40)
    a = p.parse_args()
    if a.mode in ("test", "all"):
        run_tests()
    if a.mode in ("grid", "all"):
        save_grid(a)
    if a.mode in ("throughput", "all"):
        throughput(a)
