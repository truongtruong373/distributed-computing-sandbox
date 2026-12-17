"""Splits a training set between clients, IID or non-IID.

Each function returns one list of sample indices per client. Every sample goes
to exactly one client, and the same seed always gives the same split, so each
client can compute its own share without receiving it from anyone.

    from dataset.Mnist import get_dataset, get_dataloader
    from dataset.partition import partition_dirichlet

    labels = get_dataset(train=True).targets
    parts = partition_dirichlet(labels, num_clients=4, alpha=0.5, seed=0)
    loader = get_dataloader(train=True, indices=parts[client_id])

Show how a split looks (run from the project root):

    python -m dataset.partition --dataset mnist --clients 4 --alpha 0.5
"""

import argparse

import numpy as np


def partition_iid(labels, num_clients, seed=0):
    """Shuffles the samples and deals them out in shares of (almost) equal size.

    Every client gets about the same mix of classes as the whole training set.
    """
    assert 1 <= num_clients <= len(labels), num_clients
    order = np.random.default_rng(seed).permutation(len(labels))
    return [part.tolist() for part in np.array_split(order, num_clients)]


def partition_dirichlet(labels, num_clients, alpha=0.5, seed=0, min_size=10):
    """Non-IID split: skews both the class mix and the size of the clients' shares.

    For every class, the fractions of its samples that go to the clients are
    drawn from a Dirichlet(alpha) distribution. The smaller alpha is, the more
    uneven the split: with 0.1 a client has only a few classes, with 100 the
    split is close to IID.

    The split is drawn again until every client has at least min_size samples.
    """
    labels = np.asarray(labels)
    assert num_clients >= 1 and alpha > 0, (num_clients, alpha)
    assert num_clients * min_size <= len(labels), "not enough samples for min_size"
    rng = np.random.default_rng(seed)

    for _ in range(1000):
        parts = [[] for _ in range(num_clients)]
        for label in np.unique(labels):
            samples = rng.permutation(np.flatnonzero(labels == label))
            fractions = rng.dirichlet(np.full(num_clients, alpha))
            cuts = np.round(np.cumsum(fractions)[:-1] * len(samples)).astype(int)
            for part, share in zip(parts, np.split(samples, cuts)):
                part.extend(share.tolist())
        if min(map(len, parts)) >= min_size:
            # Mix the classes, so that a client does not hold them one after another
            return [rng.permutation(part).tolist() for part in parts]

    raise ValueError(f"no split gives every client {min_size} samples: "
                     "raise alpha, or lower num_clients or min_size")


def class_counts(labels, parts):
    """Returns an array of shape (clients, classes): samples of each class per client."""
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    return np.stack([np.bincount(labels[part], minlength=num_classes) for part in parts])


def main():
    parser = argparse.ArgumentParser(description="Show how the training set is split")
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.dataset == "mnist":
        from dataset.Mnist import get_dataset
    else:
        from dataset.Cifar10 import get_dataset
    labels = get_dataset(train=True).targets

    splits = {
        "IID": partition_iid(labels, args.clients, args.seed),
        f"Non-IID, Dirichlet(alpha={args.alpha})":
            partition_dirichlet(labels, args.clients, args.alpha, args.seed),
    }
    for name, parts in splits.items():
        counts = class_counts(labels, parts)
        print(f"\n{name}: samples of each class per client")
        print("client " + "".join(f"{label:>7}" for label in range(counts.shape[1])) + "   total")
        for client, row in enumerate(counts):
            print(f"{client:>6} " + "".join(f"{count:>7}" for count in row) + f"{row.sum():>8}")


if __name__ == "__main__":
    main()
