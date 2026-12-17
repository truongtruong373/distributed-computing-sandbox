"""MNIST loading and preprocessing.

    from dataset.Mnist import get_dataloader

    train_loader = get_dataloader(train=True, batch_size=128)
    test_loader = get_dataloader(train=False, batch_size=256)
    for images, labels in train_loader:  # images: (N, 1, 28, 28), labels: (N,)
        ...

The data is downloaded to <project>/data on first use.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

CLASSES = tuple(str(digit) for digit in range(10))

# Mean and standard deviation of the training images, scaled to [0, 1]
MEAN = (0.1307,)
STD = (0.3081,)


def get_transform(augment=False):
    """Converts an image to a normalized tensor, with a random shift if augment.

    There is no flip: a mirrored digit is no longer the same digit.
    """
    steps = []
    if augment:
        steps += [transforms.RandomCrop(28, padding=2)]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def get_dataset(train=True, augment=False, data_dir=DATA_DIR, download=True):
    """Returns the training set (60,000 images) or the test set (10,000 images).

    augment is off by default, also for the training set.
    """
    return datasets.MNIST(root=data_dir, train=train, download=download,
                          transform=get_transform(augment))


def get_dataloader(train=True, batch_size=128, augment=False, shuffle=None,
                   indices=None, num_workers=0, drop_last=False, seed=None,
                   data_dir=DATA_DIR, download=True):
    """Returns a DataLoader over MNIST that yields (images, labels) batches.

    shuffle defaults to train. indices keeps only those samples,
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
