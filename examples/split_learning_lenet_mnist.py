"""Example: sequential split learning with LeNet on MNIST.

LeNet is cut after layer <cut> into two parts. Every client has its own share of
the training images (IID or non-IID) and its own copy of the first part. There
is one server with the second part. For every batch:

    1. client: runs layer1 ... layer<cut> and sends the output (smashed data)
               and the labels to the server
    2. server: runs the remaining layers, computes the loss, updates its part
               and sends the gradient of the smashed data back
    3. client: continues the backward pass with that gradient and updates its part

The clients take turns. Before its turn, a client takes over the weights of the
client that trained before it. One epoch is one turn of every client.

Everything runs in this one process, so "sending" is just passing a tensor.

HOW TO RUN

1. Use a Python environment that has torch, torchvision and numpy.
2. Go to the project root (the folder that contains examples/).
3. Run it as a module, with -m and without .py:

       python -m examples.split_learning_lenet_mnist

   "python examples/split_learning_lenet_mnist.py" does not work: Python would
   not find the dataset and model packages.

   MNIST is downloaded to data/ on the first run. A GPU is used if there is one.

OPTIONS

    option         default  meaning
    --clients      4        number of clients
    --partition    iid      how the training images are split: iid or dirichlet
    --alpha        0.5      dirichlet only: the smaller, the less IID
    --cut          3        last layer of the client, 1 to 11
    --epochs       3        one epoch is one turn of every client
    --batch-size   64
    --lr           0.01     learning rate of the clients and the server
    --seed         0        fixes the weights, the split and the batch order

EXAMPLES

    # 4 clients, IID data (the defaults)
    python -m examples.split_learning_lenet_mnist

    # non-IID data
    python -m examples.split_learning_lenet_mnist --partition dirichlet --alpha 0.5
    python -m examples.split_learning_lenet_mnist --partition dirichlet --alpha 0.1

    # one client: plain split learning
    python -m examples.split_learning_lenet_mnist --clients 1

    # cut after the second convolution block: less data is sent,
    # but the client does more of the work
    python -m examples.split_learning_lenet_mnist --cut 6

    # longer run
    python -m examples.split_learning_lenet_mnist --clients 10 --epochs 10

OUTPUT

First the layers and parameters of the two parts, then the number of images of
each class that every client has. After each epoch, one line:

    train loss     average over the batches of all clients, each on its own data
    test loss      on the 10,000 test images, with the weights of the server and
    test accuracy  of the client that trained last
    sent           data exchanged in this epoch: smashed data, labels, gradients
                   and the client weights handed to the next client
"""

import argparse
import copy

import torch
from torch import nn

from dataset.Mnist import get_dataset, get_dataloader
from dataset.partition import partition_iid, partition_dirichlet, class_counts
from model.LeNet import LeNet_MNIST


def num_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def train_one_epoch(client, server, loader, client_optimizer, server_optimizer,
                    criterion, device):
    """Trains both parts on every batch of one client once.

    Returns the average loss and the number of bytes sent between the two parts.
    """
    client.train()
    server.train()
    total_loss, bytes_sent = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        # 1. Client forward pass
        client_optimizer.zero_grad()
        smashed = client(images)

        # What the server receives: the values only, cut off from the client's graph
        server_input = smashed.detach().requires_grad_()

        # 2. Server forward and backward pass
        server_optimizer.zero_grad()
        loss = criterion(server(server_input), labels)
        loss.backward()
        server_optimizer.step()

        # What the client receives back
        gradient = server_input.grad

        # 3. Client backward pass
        smashed.backward(gradient)
        client_optimizer.step()

        total_loss += loss.item() * labels.size(0)
        bytes_sent += num_bytes(server_input) + num_bytes(labels) + num_bytes(gradient)
    return total_loss / len(loader.dataset), bytes_sent


@torch.no_grad()
def evaluate(client, server, loader, criterion, device):
    """Returns the average loss and the accuracy of the two parts, without updating them."""
    client.eval()
    server.eval()
    total_loss, correct = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        output = server(client(images))
        total_loss += criterion(output, labels).item() * labels.size(0)
        correct += (output.argmax(dim=1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Split learning with LeNet on MNIST")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--partition", choices=("iid", "dirichlet"), default="iid")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="for dirichlet: the smaller, the less IID")
    parser.add_argument("--cut", type=int, default=3, choices=range(1, 12),
                        metavar="1..11", help="last layer of the client")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = get_dataset(train=True).targets
    if args.partition == "iid":
        parts = partition_iid(labels, args.clients, args.seed)
    else:
        parts = partition_dirichlet(labels, args.clients, args.alpha, args.seed)

    # The loader shuffles every epoch, so the order of the indices does not matter
    train_loaders = [
        get_dataloader(train=True, batch_size=args.batch_size, indices=sorted(part),
                       seed=args.seed + i)
        for i, part in enumerate(parts)
    ]
    test_loader = get_dataloader(train=False, batch_size=1000)

    first_client = LeNet_MNIST(end_layer=args.cut).to(device)
    server = LeNet_MNIST(start_layer=args.cut).to(device)
    clients = [first_client] + [copy.deepcopy(first_client) for _ in parts[1:]]
    client_optimizers = [torch.optim.SGD(c.parameters(), lr=args.lr, momentum=0.9)
                         for c in clients]
    server_optimizer = torch.optim.SGD(server.parameters(), lr=args.lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    for name, part in (("Client", first_client), ("Server", server)):
        count = sum(p.numel() for p in part.parameters())
        print(f"{name}: layer{part.start_layer + 1} ... layer{part.end_layer}, "
              f"{count:,} parameters")
    split = args.partition + (f"(alpha={args.alpha})" if args.partition == "dirichlet" else "")
    print(f"Training on {device}: {args.clients} clients, {split} split, "
          f"{len(test_loader.dataset):,} test images")
    for i, row in enumerate(class_counts(labels, parts)):
        print(f"  client {i}: {row.sum():>6,} images, per class {row.tolist()}")

    num_images = sum(map(len, parts))
    last = first_client  # the client that holds the newest weights
    for epoch in range(1, args.epochs + 1):
        total_loss, bytes_sent = 0.0, 0
        for client, optimizer, loader in zip(clients, client_optimizers, train_loaders):
            if client is not last:
                weights = last.state_dict()
                client.load_state_dict(weights)
                bytes_sent += sum(map(num_bytes, weights.values()))

            loss, sent = train_one_epoch(client, server, loader, optimizer,
                                         server_optimizer, criterion, device)
            total_loss += loss * len(loader.dataset)
            bytes_sent += sent
            last = client

        test_loss, accuracy = evaluate(last, server, test_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs}: train loss {total_loss / num_images:.4f}, "
              f"test loss {test_loss:.4f}, test accuracy {accuracy:.2%}, "
              f"sent {bytes_sent / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
