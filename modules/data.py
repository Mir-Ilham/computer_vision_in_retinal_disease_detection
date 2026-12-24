"""data.py - data pipeline for RETFound PEFT on MuReD (20 labels, long-tailed).

Assumptions (adapt load_cache / load_folds if your files differ):
  * cache_dir holds images.npy (uint8 [N,224,224,3], RGB, FOV-cropped and
    resized), labels.npy ([N,20], 0/1, LABELS order) and ids.json (list of N
    ids; ids.txt with one id per line, or ids.csv with an "id" column in row
    order, are also accepted). Without any of them the ids are row numbers.
  * folds.json is {"folds": [{"train_idx": [...], "inner_val_idx": [...],
    "test_idx": [...]}, ...]}. A bare list, or a dict keyed "0".."4", also
    works, and the shorter keys "train"/"inner_val"/"test" are accepted.
    Indices are rows of images.npy.
  * Augmentation randomness is a pure function of (seed, epoch, position,
    duplicate number), so results do not depend on num_workers or shuffle
    order, and duplicates from LP-ROS get different augmentations. The loader
    returned by make_loader advances the epoch itself on every iteration; call
    loader.set_epoch(e) first when resuming at epoch e.
  * Workers are re-created each epoch (persistent_workers=False). Windows has
    no fork: each worker is spawned and receives the dataset by pickle. Load the
    cache with load_cache(..., mmap=True) and the dataset then pickles only the
    file path and re-opens the memory map in each worker (images stay shared in
    the OS page cache). With mmap=False the whole array is pickled per worker,
    which fails or is very slow on Windows.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import InterpolationMode, v2

__all__ = [
    "LABELS", "NUM_CLASSES", "IMG_SIZE", "GROUP_IDX", "IMAGENET_MEAN", "IMAGENET_STD",
    "load_cache", "load_folds", "build_train_transform", "build_eval_transform",
    "RetinaDataset", "FeatureDataset", "make_loader", "label_stats",
]

LABELS = ["DR", "NORMAL", "ODC", "OTHER", "MH", "DN", "ARMD", "TSLN", "MYA", "BRVO",
          "ODP", "CNV", "RS", "ODE", "CRVO", "LS", "CSR", "HTR", "ASR", "CRS"]
NUM_CLASSES = len(LABELS)
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ROTATION_DEG = 30
JITTER = 0.2  # brightness and contrast factor range, i.e. [0.8, 1.2]
POS_WEIGHT_CLIP = 50.0
_GROUPS = {
    "head": ["DR", "NORMAL", "ODC", "OTHER", "MH", "DN", "ARMD", "TSLN"],
    "medium": ["MYA", "BRVO"],
    "rare": ["ODP", "CNV", "RS", "ODE", "CRVO", "LS", "CSR", "HTR", "ASR", "CRS"],
}
GROUP_IDX = {g: [LABELS.index(n) for n in names] for g, names in _GROUPS.items()}
assert sorted(sum(GROUP_IDX.values(), [])) == list(range(NUM_CLASSES))
_MASK63 = (1 << 63) - 1


# --------------------------------------------------------------------------- #
# Cache and folds
# --------------------------------------------------------------------------- #
def _csv_has_id_column(path) -> bool:
    """True if the CSV header contains an "id" column."""
    with open(path, newline="", encoding="utf-8") as f:
        return "id" in (csv.DictReader(f).fieldnames or [])


def load_cache(cache_dir, mmap: bool = False):
    """Return (images uint8 [N,224,224,3], labels float32 [N,20], ids list[str])."""
    d = Path(cache_dir)
    images = np.load(d / "images.npy", mmap_mode="r" if mmap else None)
    labels = np.load(d / "labels.npy")
    assert images.dtype == np.uint8, f"images must be uint8, got {images.dtype}"
    assert images.ndim == 4 and images.shape[1:] == (IMG_SIZE, IMG_SIZE, 3), images.shape
    assert labels.shape == (images.shape[0], NUM_CLASSES), labels.shape
    assert np.isin(labels, (0, 1)).all(), "labels must be binary"
    labels = np.ascontiguousarray(labels, dtype=np.float32)
    if (d / "ids.json").exists():
        ids = [str(i) for i in json.loads((d / "ids.json").read_text())]
    elif (d / "ids.txt").exists():
        ids = [s for s in (d / "ids.txt").read_text().splitlines() if s]
    elif (d / "ids.csv").exists() and _csv_has_id_column(d / "ids.csv"):
        with open(d / "ids.csv", newline="", encoding="utf-8") as f:
            ids = [str(row["id"]) for row in csv.DictReader(f)]
    else:
        ids = [str(i) for i in range(len(images))]
    assert len(ids) == len(images), (len(ids), len(images))
    return images, labels, ids


def _pack_array(a):
    """Pickle helper: a memmap travels as (path, dtype, shape, offset), not as data."""
    if isinstance(a, np.memmap) and a.filename is not None:
        return ("memmap", str(a.filename), a.dtype.str, a.shape, int(a.offset))
    return ("array", a)


def _unpack_array(packed):
    if packed[0] == "memmap":
        _, fn, dt, shape, off = packed
        return np.memmap(fn, dtype=np.dtype(dt), mode="r", shape=shape, offset=off)
    return packed[1]


def _index_array(x, name: str) -> np.ndarray:
    arr = np.asarray(x)
    assert arr.ndim == 1 and arr.size > 0 and arr.dtype.kind in "iu", f"{name}: need a non-empty 1-D int list"
    return arr.astype(np.int64)


def _pick(entry: dict, names):
    for n in names:
        if n in entry:
            return entry[n]
    raise KeyError(f"none of {names} in fold entry with keys {list(entry)}")


def load_folds(path, fold: int):
    """Return (train_idx, inner_val_idx, test_idx) as int64 arrays for one fold."""
    obj = json.loads(Path(path).read_text())
    folds = obj["folds"] if isinstance(obj, dict) and "folds" in obj else obj
    entry = folds[str(fold)] if isinstance(folds, dict) else folds[fold]
    tr = _index_array(_pick(entry, ("train_idx", "train")), "train_idx")
    iv = _index_array(_pick(entry, ("inner_val_idx", "inner_val", "val_idx", "val")), "inner_val_idx")
    te = _index_array(_pick(entry, ("test_idx", "test")), "test_idx")
    for name, a in (("train", tr), ("inner_val", iv), ("test", te)):
        assert len(np.unique(a)) == len(a), f"duplicate indices in {name}"
    assert not (set(tr) & set(iv)) and not (set(tr) & set(te)) and not (set(iv) & set(te)), \
        "train / inner_val / test indices must be disjoint"
    return tr, iv, te


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def build_train_transform() -> v2.Compose:
    """uint8 [3,H,W] -> normalised float32. Geometric ops first (black fill),
    then colour jitter, so the rotation fill and the original black border are
    shifted identically by contrast jitter (no visible rotated-square edge)."""
    return v2.Compose([
        v2.RandomHorizontalFlip(0.5),
        v2.RandomVerticalFlip(0.5),
        v2.RandomRotation(ROTATION_DEG, interpolation=InterpolationMode.BILINEAR, fill=0),
        v2.ColorJitter(brightness=JITTER, contrast=JITTER),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_eval_transform() -> v2.Compose:
    """uint8 [3,H,W] -> normalised float32, no augmentation."""
    return v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _IndexedDataset(Dataset):
    """Shared plumbing: subset indices, epoch counter, per-sample seeding.

    __getitem__ accepts a position p into `indices`, or a tuple (p, dup) where
    dup is the k-th repeat of p in the epoch list (set by the sampler).
    """

    def __init__(self, n_total: int, indices, train: bool, seed: int):
        idx = _index_array(indices, "indices")
        assert idx.min() >= 0 and idx.max() < n_total, "index out of range"
        assert len(np.unique(idx)) == len(idx), "dataset indices must be unique; pass duplicates via make_loader(sampler_indices=...)"
        self.indices, self.train, self.seed, self.epoch = idx, bool(train), int(seed), 0

    def __len__(self) -> int:
        return len(self.indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _resolve(self, item):
        pos, dup = item if isinstance(item, tuple) else (item, 0)
        pos = int(pos)
        assert 0 <= pos < len(self.indices), pos
        return int(self.indices[pos]), pos, int(dup)

    def _sample_seed(self, pos: int, dup: int) -> int:
        ss = np.random.SeedSequence([self.seed, self.epoch, pos, dup])
        return int(ss.generate_state(1, np.uint64)[0]) & _MASK63


class RetinaDataset(_IndexedDataset):
    """Images from one uint8 array. Item = (float32 [3,224,224], float32 [20], global index)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, indices, train: bool, seed: int = 0):
        assert images.dtype == np.uint8 and images.ndim == 4 and images.shape[1:] == (IMG_SIZE, IMG_SIZE, 3), \
            (images.dtype, images.shape)
        labels = np.asarray(labels, dtype=np.float32)
        assert labels.shape == (images.shape[0], NUM_CLASSES), labels.shape
        super().__init__(images.shape[0], indices, train, seed)
        self.images, self.labels = images, labels
        self.tf = build_train_transform() if self.train else build_eval_transform()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["images"] = _pack_array(self.images)
        return state

    def __setstate__(self, state):
        state = dict(state)
        state["images"] = _unpack_array(state["images"])
        self.__dict__.update(state)

    def __getitem__(self, item):
        g, pos, dup = self._resolve(item)
        x = torch.from_numpy(np.array(self.images[g])).permute(2, 0, 1).contiguous()  # uint8 [3,H,W]
        if self.train:
            state = torch.get_rng_state()  # CPU RNG only; CUDA RNG is never touched
            try:
                torch.default_generator.manual_seed(self._sample_seed(pos, dup))
                x = self.tf(x)
            finally:
                torch.set_rng_state(state)
        else:
            x = self.tf(x)
        assert x.shape == (3, IMG_SIZE, IMG_SIZE) and x.dtype == torch.float32, (x.shape, x.dtype)
        return x, torch.from_numpy(self.labels[g].copy()), g


class FeatureDataset(_IndexedDataset):
    """Cached frozen-encoder features [N, 1+K, D]; view 0 is the clean view.

    Train: uniformly random view among all 1+K. Eval: view 0.
    Item = (float32 [D], float32 [20], global index).
    """

    def __init__(self, features, labels: np.ndarray, indices, train: bool, seed: int = 0):
        if isinstance(features, torch.Tensor):
            features = features.detach().cpu().numpy()
        assert features.ndim == 3 and features.shape[1] >= 1, features.shape
        labels = np.asarray(labels, dtype=np.float32)
        assert labels.shape == (features.shape[0], NUM_CLASSES), labels.shape
        super().__init__(features.shape[0], indices, train, seed)
        self.features, self.labels = features, labels
        self.n_views, self.dim = features.shape[1], features.shape[2]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["features"] = _pack_array(self.features)
        return state

    def __setstate__(self, state):
        state = dict(state)
        state["features"] = _unpack_array(state["features"])
        self.__dict__.update(state)

    def __getitem__(self, item):
        g, pos, dup = self._resolve(item)
        view = 0
        if self.train:
            view = int(np.random.default_rng(self._sample_seed(pos, dup)).integers(self.n_views))
        f = torch.from_numpy(np.array(self.features[g, view], dtype=np.float32))
        assert f.shape == (self.dim,), f.shape
        return f, torch.from_numpy(self.labels[g].copy()), g


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #
class _EpochSampler(Sampler):
    """Yields (position, duplicate_number) tuples; reshuffles deterministically per epoch."""

    def __init__(self, positions: np.ndarray, shuffle: bool, seed: int):
        self.positions = np.asarray(positions, dtype=np.int64)
        seen, dup = {}, np.zeros(len(self.positions), dtype=np.int64)
        for i, p in enumerate(self.positions.tolist()):
            dup[i] = seen.get(p, 0)
            seen[p] = dup[i] + 1
        self.dup, self.shuffle, self.seed, self.epoch = dup, shuffle, int(seed), 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.positions)

    def __iter__(self):
        order = np.arange(len(self.positions))
        if self.shuffle:
            order = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, 12345])).permutation(order)
        return iter([(int(self.positions[i]), int(self.dup[i])) for i in order])


class _EpochLoader(DataLoader):
    """DataLoader that advances the shuffle/augmentation epoch on every iteration."""

    epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used by the next iteration (use when resuming)."""
        self.epoch = int(epoch)

    def __iter__(self):
        self.dataset.set_epoch(self.epoch)
        self.sampler.set_epoch(self.epoch)
        self.epoch += 1
        return super().__iter__()


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)  # avoid CPU oversubscription with several workers


def make_loader(dataset: _IndexedDataset, batch_size: int, shuffle: bool, sampler_indices=None,
                num_workers: int = 2, seed: int = 0, pin_memory: bool | None = None,
                drop_last: bool | None = None, mp_context: str | None = None) -> DataLoader:
    """Build a loader. sampler_indices: optional list of *global image indices*
    (same space as the indices given to the dataset), duplicates allowed (LP-ROS).
    Without it, one pass over the dataset is used. Eval loaders (shuffle=False)
    keep dataset order. drop_last=None drops a final batch of size 1 for training
    datasets (BatchNorm safety). mp_context: "spawn"/"fork"/None (platform default)."""
    if sampler_indices is None:
        positions = np.arange(len(dataset))
    else:
        g = _index_array(sampler_indices, "sampler_indices")
        assert g.min() >= 0 and g.max() <= dataset.indices.max(), "sampler index out of range"
        lookup = np.full(int(dataset.indices.max()) + 1, -1, dtype=np.int64)
        lookup[dataset.indices] = np.arange(len(dataset))
        positions = lookup[g]
        assert (positions >= 0).all(), "sampler_indices contains images that are not in the dataset"
    if drop_last is None:
        drop_last = bool(dataset.train) and len(positions) % batch_size == 1
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    kw = dict(num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last)
    if num_workers > 0:
        kw.update(worker_init_fn=_worker_init, prefetch_factor=2, persistent_workers=False,
                  multiprocessing_context=mp_context)
    return _EpochLoader(dataset, batch_size=batch_size, sampler=_EpochSampler(positions, shuffle, seed), **kw)


# --------------------------------------------------------------------------- #
# Label statistics
# --------------------------------------------------------------------------- #
def label_stats(labels: np.ndarray, train_idx):
    """Return (counts int64 [20], priors float32 [20], pos_weight float32 [20]).

    Uses training indices only. priors = counts/N_train (floored at 1e-8 so
    log(prior) is finite); pos_weight = N_neg/N_pos clipped at 50 (a class with
    no positives gets 50).
    """
    labels = np.asarray(labels)
    assert labels.ndim == 2 and labels.shape[1] == NUM_CLASSES, labels.shape
    tr = labels[_index_array(train_idx, "train_idx")]
    n = tr.shape[0]
    counts = np.rint(tr.sum(axis=0)).astype(np.int64)
    priors = np.maximum(counts / n, 1e-8).astype(np.float32)
    pos_weight = np.minimum((n - counts) / np.maximum(counts, 1), POS_WEIGHT_CLIP).astype(np.float32)
    assert counts.shape == priors.shape == pos_weight.shape == (NUM_CLASSES,)
    return counts, priors, pos_weight
