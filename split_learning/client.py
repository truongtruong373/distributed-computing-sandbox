"""Split learning client: has the data and the first layers of LeNet.

    python -m split_learning.client [--steps 50] [--name sl]
"""

import argparse
import uuid

import torch

from dataset.Mnist import get_dataloader
from model.LeNet import LeNet_MNIST
from split_learning.channel import rabbit_client
from split_learning.config import CUT, LR


def build_model(seed=0):
    """The first layers, with the same initial weights every time."""
    torch.manual_seed(seed)
    return LeNet_MNIST(end_layer=CUT)


def run_client(model, channel, steps, batch_size=64, seed=0):
    """Trains on <steps> batches, at most one epoch, then tells the server to stop.

    Returns the number of batches it trained on.
    """
    images_used = min(batch_size * steps, 60_000)  # size of the MNIST training set
    loader = get_dataloader(train=True, batch_size=batch_size,
                            indices=range(images_used), seed=seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    run = uuid.uuid4().hex
    model.train()
    channel.send({"type": "start", "run": run})

    for step, (images, labels) in enumerate(loader):
        optimizer.zero_grad()
        smashed = model(images)
        channel.send({"type": "forward", "run": run, "step": step,
                      "smashed": smashed.detach(), "labels": labels})

        reply = channel.recv()
        while reply["run"] != run:  # a late answer to an earlier run
            reply = channel.recv()
        assert reply["type"] == "gradient" and reply["step"] == step, reply["type"]

        smashed.backward(reply["grad"])
        optimizer.step()

    channel.send({"type": "stop", "run": run})
    return len(loader)


def main():
    parser = argparse.ArgumentParser(description="Split learning client")
    parser.add_argument("--steps", type=int, default=50, help="number of batches, at most 938")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    model = build_model()
    channel = rabbit_client(args.name)
    channel.purge()
    steps = run_client(model, channel, args.steps)
    channel.close()
    print(f"client done: {steps} steps")


if __name__ == "__main__":
    main()
