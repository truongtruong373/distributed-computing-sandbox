"""Split learning client head: has the data and the first layers of LeNet.

    python -m split_learning.client_head [--name sl]

It gets the settings and its initial weights from the server, trains with
client tail, which has the remaining layers, and sends its weights back.
"""

import argparse
import time

import torch

from dataset.Mnist import get_dataloader
from model.LeNet import LeNet_MNIST
from split_learning.channel import RabbitMailbox, register


def build_model(config):
    """The first layers, with the weights sent by the server."""
    model = LeNet_MNIST(end_layer=config["train"]["cut"])
    model.load_state_dict(config["weights"])
    return model


def ask(mailbox, msg):
    """Sends a batch to client tail and returns its gradient."""
    mailbox.send("tail", msg)
    reply = mailbox.recv()
    while reply.get("run") != msg["run"]:  # left over from an earlier run
        reply = mailbox.recv()
    assert reply["type"] == "gradient" and reply["step"] == msg["step"], reply["type"]
    return reply


def stopwatch(mailbox):
    """Returns a function that prints the time and data used since this call."""
    start, sent, received = time.perf_counter(), mailbox.bytes_sent, mailbox.bytes_received

    def report(phase):
        print(f"{phase}: {time.perf_counter() - start:.1f} s, "
              f"sent {(mailbox.bytes_sent - sent) / 1e6:.1f} MB, "
              f"received {(mailbox.bytes_received - received) / 1e6:.1f} MB", flush=True)

    return report


def run_head(mailbox, config, seed=0):
    """Trains on <steps> batches, at most one epoch, tells client tail it has
    ended and sends the weights to the server.

    seed fixes the order of the training images. Returns the number of batches.
    """
    train, run = config["train"], config["run"]
    model = build_model(config)
    images_used = min(train["batch_size"] * train["steps"], 60_000)  # size of the MNIST training set
    loader = get_dataloader(train=True, batch_size=train["batch_size"],
                            indices=range(images_used), seed=seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=train["lr"], momentum=train["momentum"])
    model.train()
    report = stopwatch(mailbox)

    for step, (images, labels) in enumerate(loader):
        optimizer.zero_grad()
        smashed = model(images)
        reply = ask(mailbox, {"type": "forward", "run": run, "step": step,
                              "smashed": smashed.detach(), "labels": labels})
        smashed.backward(reply["grad"])
        optimizer.step()

    report("training")
    mailbox.send("tail", {"type": "end", "run": run})
    mailbox.send("server", {"type": "update", "run": run, "role": "head",
                            "weights": model.state_dict()})
    return len(loader)


def main():
    parser = argparse.ArgumentParser(description="Split learning client head")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    mailbox = RabbitMailbox(args.name, "head")
    print("head waiting for the server", flush=True)
    config = register(mailbox, "head")
    print(f"head got its config, settings {config['train']}", flush=True)
    steps = run_head(mailbox, config)
    mailbox.close()
    print(f"head done: {steps} steps", flush=True)


if __name__ == "__main__":
    main()
