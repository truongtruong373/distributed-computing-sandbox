"""Split learning client: has the data and the first layers of LeNet.

    python -m split_learning.client [--steps N] [--name sl]
"""

import argparse
import time
import uuid

import torch

from dataset.Mnist import get_dataloader
from model.LeNet import LeNet_MNIST
from split_learning.channel import rabbit_client
from split_learning.config import BATCH_SIZE, CUT, LR, MOMENTUM, STEPS


def build_model(seed=0):
    """The first layers, with the same initial weights every time."""
    torch.manual_seed(seed)
    return LeNet_MNIST(end_layer=CUT)


def ask(channel, msg, reply_type):
    """Sends a batch to the server and returns the server's answer to it."""
    channel.send(msg)
    reply = channel.recv()
    while reply["run"] != msg["run"]:  # a late answer to an earlier run
        reply = channel.recv()
    assert reply["type"] == reply_type and reply["step"] == msg["step"], reply["type"]
    return reply


def evaluate(model, channel, run, batch_size=256):
    """Sends the whole test set through both parts, without updating them.

    Returns the average loss and the accuracy.
    """
    loader = get_dataloader(train=False, batch_size=batch_size)
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for step, (images, labels) in enumerate(loader):
            reply = ask(channel, {"type": "test", "run": run, "step": step,
                                  "smashed": model(images), "labels": labels}, "score")
            total_loss += reply["loss"] * labels.size(0)
            correct += reply["correct"]
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def stopwatch(channel):
    """Returns a function that prints the time and data used since this call."""
    start, sent, received = time.perf_counter(), channel.bytes_sent, channel.bytes_received

    def report(phase):
        print(f"{phase}: {time.perf_counter() - start:.1f} s, "
              f"sent {(channel.bytes_sent - sent) / 1e6:.1f} MB, "
              f"received {(channel.bytes_received - received) / 1e6:.1f} MB", flush=True)

    return report


def run_client(model, channel, steps, batch_size=BATCH_SIZE, seed=0):
    """Trains on <steps> batches, at most one epoch, evaluates on the test set,
    then tells the server to stop.

    Returns the number of batches it trained on, the test loss and the test accuracy.
    """
    images_used = min(batch_size * steps, 60_000)  # size of the MNIST training set
    loader = get_dataloader(train=True, batch_size=batch_size,
                            indices=range(images_used), seed=seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    run = uuid.uuid4().hex
    model.train()
    report = stopwatch(channel)
    channel.send({"type": "start", "run": run})

    for step, (images, labels) in enumerate(loader):
        optimizer.zero_grad()
        smashed = model(images)
        reply = ask(channel, {"type": "forward", "run": run, "step": step,
                              "smashed": smashed.detach(), "labels": labels}, "gradient")

        smashed.backward(reply["grad"])
        optimizer.step()

    report("training")  # includes waiting for the server, if it was not up yet

    report = stopwatch(channel)
    test_loss, accuracy = evaluate(model, channel, run)
    report("testing")
    channel.send({"type": "stop", "run": run})
    return len(loader), test_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Split learning client")
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="number of batches, at most one epoch (default: config.toml)")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    model = build_model()
    channel = rabbit_client(args.name)
    channel.purge()
    steps, test_loss, accuracy = run_client(model, channel, args.steps)
    channel.close()
    print(f"client done: {steps} steps, test loss {test_loss:.4f}, "
          f"test accuracy {accuracy:.2%}")


if __name__ == "__main__":
    main()
