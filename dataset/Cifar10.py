"""CIFAR10 loading and preprocessing.

    from dataset.Cifar10 import get_dataloader

    train_loader = get_dataloader(train=True, batch_size=128)
    test_loader = get_dataloader(train=False, batch_size=256)
    for images, labels in train_loader:  # images: (N, 3, 32, 32), labels: (N,)
        ...

The data is downloaded to <project>/data on first use.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")

# Per-channel mean and standard deviation of the training images, scaled to [0, 1]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_transform(augment=False):
    """Converts an image to a normalized tensor, with random crop and flip if augment."""
    steps = []
    if augment:
        steps += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def get_dataset(train=True, augment=None, data_dir=DATA_DIR, download=True):
    """Returns the training set (50,000 images) or the test set (10,000 images).

    augment defaults to train: training images are augmented, test images are not.
    """
    if augment is None:
        augment = train
    return datasets.CIFAR10(root=data_dir, train=train, download=download,
                            transform=get_transform(augment))


def get_dataloader(train=True, batch_size=128, augment=None, shuffle=None,
                   indices=None, num_workers=0, drop_last=False, seed=None,
                   data_dir=DATA_DIR, download=True):
    """Returns a DataLoader over CIFAR10 that yields (images, labels) batches.

    augment and shuffle default to train. indices keeps only those samples,
    for example the share of one client. seed fixes the shuffling order; call
    torch.manual_seed as well to repeat the random augmentation.

    num_workers > 0 loads batches in background processes. The calling script
    then needs an `if __name__ == "__main__":` guard.
    """
    dataset = get_dataset(train, augment, data_dir, download)
    if indices is not None:
        dataset = Subset(dataset, indices)
    if shuffle is None:
        shuffle = train
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=drop_last,
                      generator=generator, pin_memory=torch.cuda.is_available())


if __name__ == "__main__":
    for split, train in (("Train", True), ("Test", False)):
        loader = get_dataloader(train=train)
        images, labels = next(iter(loader))
        print(f"{split}: {len(loader.dataset):,} images, {len(loader)} batches, "
              f"batch {tuple(images.shape)}, labels {tuple(labels.shape)}")
