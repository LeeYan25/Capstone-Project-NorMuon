"""Local CIFAR-10 cache and the Airbench augmentation sequence.

Prepare once with ``python data.py``. The shared source directory is read-only;
all tensor caches and the fixed stratified split live under ``data/cache``.
"""

import argparse
import hashlib
import math
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F


DEFAULT_ROOT = Path(__file__).resolve().parent / "data"
DEFAULT_CACHE = Path(__file__).resolve().parent / "data" / "cache"
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def prepare_data(root=DEFAULT_ROOT, cache=DEFAULT_CACHE, split_seed=0):
    """Cache existing local batches; never download or modify the source data."""
    root, cache = Path(root), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    source = root / "cifar-10-batches-py"
    for split, names in (
        ("train", [f"data_batch_{i}" for i in range(1, 6)]),
        ("test", ["test_batch"]),
    ):
        destination = cache / f"{split}.pt"
        if destination.exists():
            continue
        images, labels = [], []
        for name in names:
            # These are the original, locally supplied CIFAR pickle files.
            with (source / name).open("rb") as handle:
                batch = pickle.load(handle, encoding="bytes")
            images.append(torch.from_numpy(batch[b"data"]).reshape(-1, 3, 32, 32))
            labels.extend(batch[b"labels"])
        torch.save({
            "images": torch.cat(images).permute(0, 2, 3, 1).contiguous(),
            "labels": torch.tensor(labels, dtype=torch.long),
            "source_root": str(root.resolve()),
        }, destination)

    split_path = cache / "split.pt"
    if split_path.exists():
        split = torch.load(split_path, map_location="cpu", weights_only=True)
        if split["seed"] != split_seed:
            raise ValueError("Cached split uses a different seed; choose another cache directory.")
        return cache

    labels = torch.load(cache / "train.pt", weights_only=True)["labels"]
    generator = torch.Generator().manual_seed(split_seed)
    train_indices, val_indices = [], []
    for label in range(10):
        indices = torch.where(labels == label)[0]
        if len(indices) != 5000:
            raise ValueError("Expected the complete CIFAR-10 training set (5000/class).")
        indices = indices[torch.randperm(len(indices), generator=generator)]
        val_indices.append(indices[:500])
        train_indices.append(indices[500:])
    train_indices = torch.cat(train_indices)
    val_indices = torch.cat(val_indices)
    train_indices = train_indices[torch.randperm(45000, generator=generator)]
    val_indices = val_indices[torch.randperm(5000, generator=generator)]
    whitening_indices = train_indices[:5000].clone()
    digest = hashlib.sha256()
    for indices in (train_indices, val_indices, whitening_indices):
        digest.update(indices.numpy().tobytes())
    torch.save({
        "seed": split_seed,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "whitening_indices": whitening_indices,
        "sha256": digest.hexdigest(),
    }, split_path)
    return cache


def batch_crop(images, shifts, crop_size=32):
    """Apply source-style per-image integer translations from saved shifts."""
    radius = (images.shape[-1] - crop_size) // 2
    output = torch.empty(
        (len(images), 3, crop_size, crop_size), device=images.device,
        dtype=images.dtype, memory_format=torch.channels_last,
    )
    for sy in range(-radius, radius + 1):
        for sx in range(-radius, radius + 1):
            mask = (shifts[:, 0] == sy) & (shifts[:, 1] == sx)
            output[mask] = images[mask, :, radius + sy:radius + sy + crop_size,
                                  radius + sx:radius + sx + crop_size]
    return output


class CifarLoader:
    """Eager FP32 data, independent RNG, initial flips and alternate-epoch flips.

    The small augmentation state can be saved at any batch boundary. Image data
    is reconstructed from the cache when restoring, rather than checkpointed.
    """

    def __init__(self, images, labels, batch_size=2000, train=False,
                 device="cuda", seed=0, flip=None, translate=None):
        self.device = torch.device(device)
        self.images = images.to(self.device, dtype=torch.float32).permute(0, 3, 1, 2)
        self.images = (self.images / 255).contiguous(memory_format=torch.channels_last)
        self.labels = labels.to(self.device)
        self.batch_size = batch_size
        self.drop_last = self.shuffle = train
        self.flip = train if flip is None else flip
        self.translate = (2 if train else 0) if translate is None else translate
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.epoch = 0
        self.batch_position = 0
        self.initial_flip_mask = self.shifts = self.permutation = None
        self.proc_images = {}
        self._epoch_images = None

    def normalize(self, images):
        mean = images.new_tensor(CIFAR_MEAN).view(1, 3, 1, 1)
        std = images.new_tensor(CIFAR_STD).view(1, 3, 1, 1)
        return (images - mean) / std

    @property
    def normalized_images(self):
        if "norm" not in self.proc_images:
            self.proc_images["norm"] = self.normalize(self.images)
        return self.proc_images["norm"]

    def __len__(self):
        return (len(self.images) // self.batch_size if self.drop_last
                else math.ceil(len(self.images) / self.batch_size))

    def _prepare_base(self):
        images = self.normalized_images
        if self.flip:
            if self.initial_flip_mask is None:
                self.initial_flip_mask = torch.rand(
                    len(images), device=self.device, generator=self.generator,
                ) < 0.5
            if "flip" not in self.proc_images:
                mask = self.initial_flip_mask.view(-1, 1, 1, 1)
                self.proc_images["flip"] = torch.where(mask, images.flip(-1), images)
            images = self.proc_images["flip"]
        if self.translate:
            if "pad" not in self.proc_images:
                self.proc_images["pad"] = F.pad(images, (self.translate,) * 4, "reflect")
            images = self.proc_images["pad"]
        return images

    def _rebuild_epoch_images(self):
        images = self._prepare_base()
        if self.translate:
            images = batch_crop(images, self.shifts)
        if self.flip and (self.epoch - 1) % 2 == 1:
            images = images.flip(-1)
        self._epoch_images = images

    def __iter__(self):
        if self.permutation is None or self.batch_position >= len(self):
            self._prepare_base()
            if self.translate:
                self.shifts = torch.randint(
                    -self.translate, self.translate + 1, (len(self.images), 2),
                    device=self.device, generator=self.generator,
                )
            self.epoch += 1
            self.batch_position = 0
            self._rebuild_epoch_images()
            self.permutation = (
                torch.randperm(len(self.images), device=self.device, generator=self.generator)
                if self.shuffle else torch.arange(len(self.images), device=self.device)
            )
        elif self._epoch_images is None:
            self._rebuild_epoch_images()
        while self.batch_position < len(self):
            start = self.batch_position * self.batch_size
            indices = self.permutation[start:start + self.batch_size]
            self.batch_position += 1
            yield self._epoch_images[indices], self.labels[indices]

    def state_dict(self):
        return {
            "epoch": self.epoch,
            "batch_position": self.batch_position,
            "rng_state": self.generator.get_state().cpu(),
            **{name: getattr(self, name).cpu() if getattr(self, name) is not None else None
               for name in ("initial_flip_mask", "shifts", "permutation")},
        }

    def load_state_dict(self, state):
        self.epoch = state["epoch"]
        self.batch_position = state["batch_position"]
        self.generator.set_state(state["rng_state"].cpu())
        for name in ("initial_flip_mask", "shifts", "permutation"):
            value = state[name]
            setattr(self, name, None if value is None else value.to(self.device))
        self.proc_images = {}
        self._epoch_images = None


def load_loaders(cache=DEFAULT_CACHE, batch_size=2000, device="cuda", seed=0,
                 include_test=False):
    """Return train/validation/optional test loaders from an already prepared cache."""
    cache = Path(cache)
    split = torch.load(cache / "split.pt", map_location="cpu", weights_only=True)
    data = torch.load(cache / "train.pt", map_location="cpu", weights_only=True)
    loaders = []
    for key, train in (("train_indices", True), ("val_indices", False)):
        indices = split[key]
        loader = CifarLoader(data["images"][indices], data["labels"][indices],
                             batch_size, train=train, device=device, seed=seed)
        loader.original_indices = indices
        loader.split_sha256 = split["sha256"]
        loaders.append(loader)
    test = None
    if include_test:
        data = torch.load(cache / "test.pt", map_location="cpu", weights_only=True)
        test = CifarLoader(data["images"], data["labels"], batch_size,
                           train=False, device=device, seed=seed)
    return *loaders, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()
    print(prepare_data(args.root, args.cache, args.split_seed))
