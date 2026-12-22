"""Dataset loading for the v5 surrogate-gradient classifier.

Two datasets are supported:

* ``mnist``   784 = 28x28, grayscale, pixels in [0,1]           (the default)
* ``cifar10`` 3072 = 3x32x32, colour, pixels in [0,1] flattened the same way

The repository default (AGENTS.md #6) is MNIST only.  CIFAR-10 was added
explicitly for the cross-dataset benchmark requested on 2026-11-26; it is an
opt-in via ``--dataset cifar10`` and never the default.

Both live under a ``data/`` directory next to this package and are read with
``download=False`` so this module works offline and fails loudly if a folder is
missing.  The directory is found in this order:

1. ``$SNN_DATA_ROOT`` if set,
2. ``<this directory>/data``           (standalone checkout of this repo),
3. ``<this directory>/../data``        (the original research tree layout).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


def _find_data_root() -> Path:
    env = os.environ.get("SNN_DATA_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    for cand in (here / "data", here.parents[0] / "data", here.parents[1] / "data"):
        if cand.is_dir():
            return cand
    return here / "data"


DATA_ROOT = _find_data_root()
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

DATASETS = ("mnist", "cifar10")


def input_dim(dataset: str = "mnist") -> int:
    """Flattened input width of the direct/poisson encoder."""
    if dataset == "mnist":
        return 28 * 28
    if dataset == "cifar10":
        return 3 * 32 * 32
    raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")


def _transform(dataset: str, normalize: bool):
    ops = [transforms.ToTensor()]
    if normalize:
        if dataset == "mnist":
            ops.append(transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)))
        else:
            ops.append(transforms.Normalize(CIFAR_MEAN, CIFAR_STD))
    return transforms.Compose(ops)


def get_loaders(
    batch_size: int = 128,
    val_size: int = 5000,
    num_workers: int = 0,
    seed: int = 0,
    normalize: bool = False,
    train_limit: int | None = None,
    dataset: str = "mnist",
    split_seed: int | None = None,
    loader_seed: int | None = None,
) -> dict[str, DataLoader | None]:
    """{'train','val','test'} loaders.

    The 60k/50k training split is divided into (train, val) so that the reported
    test accuracy is never selected on the test set.  ``normalize=False`` keeps
    pixels in [0,1], which is what the 'direct' and 'poisson' encoders expect.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    sub = "MNIST" if dataset == "mnist" else "cifar-10-batches-py"
    if not (DATA_ROOT / sub).exists():
        raise FileNotFoundError(
            f"{DATA_ROOT / sub} not found -- pre-download the dataset first"
        )
    tf = _transform(dataset, normalize)
    cls = datasets.MNIST if dataset == "mnist" else datasets.CIFAR10
    train = cls(str(DATA_ROOT), train=True, download=False, transform=tf)
    test = cls(str(DATA_ROOT), train=False, download=False, transform=tf)

    val_set = None
    if val_size and val_size > 0:
        gen = torch.Generator().manual_seed(seed if split_seed is None else split_seed)
        if val_size >= len(train):
            raise ValueError("validation set must leave training samples")
        n_val = val_size
        train, val_set = random_split(train, [len(train) - n_val, n_val], generator=gen)

    if train_limit is not None:
        train = Subset(train, range(min(train_limit, len(train))))

    def loader(ds, shuffle: bool):
        if ds is None:
            return None
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers,
                          pin_memory=torch.cuda.is_available(), drop_last=False,
                          generator=torch.Generator().manual_seed(seed if loader_seed is None else loader_seed))

    return {"train": loader(train, True), "val": loader(val_set, False),
            "test": loader(test, False)}


def num_classes(dataset: str = "mnist") -> int:
    return 10
