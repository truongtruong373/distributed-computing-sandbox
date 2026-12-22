"""Split learning server: reads the settings, sends each client its part of
LeNet, then joins the trained parts and tests them.

    python -m split_learning.server [--steps N] [--name sl] [--output FILE]

The server waits for the two clients, head (the first layers, with the data)
and tail (the remaining layers), and sends both the settings of config.toml and
the initial weights of their part. The clients train together and send their
weights back. The server joins the two parts into the whole LeNet, tests it on
the MNIST test set and saves its weights.
"""

import argparse
import time
import uuid
from pathlib import Path

import torch
from torch import nn

from dataset.Mnist import get_dataloader
from model.LeNet import LeNet_MNIST
from split_learning.channel import RabbitMailbox
from split_learning.config import load_settings

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "lenet_mnist.pt"

# How long to wait for the trained weights: a whole run of training, which can
# be long with many steps or slow links
TRAINING_TIMEOUT = 3600


def build_parts(cut):
    """The two parts of LeNet, with the same initial weights every time.

    Each part has its own seed (0 for head, 1 for tail), as in version 1.
    """
    torch.manual_seed(0)
    head = LeNet_MNIST(end_layer=cut)
    torch.manual_seed(1)
    tail = LeNet_MNIST(start_layer=cut)
    return {"head": head, "tail": tail}


def join_parts(weights):
    """The whole LeNet with the weights of both parts.

    The layers have the same names in the parts and in the whole model, so the
    two state_dicts together are the state_dict of the whole model.
    """
    model = LeNet_MNIST()
    model.load_state_dict(weights["head"] | weights["tail"])
    return model


def evaluate(model, batch_size=256):
    """Returns the average loss and the accuracy on the MNIST test set."""
    loader = get_dataloader(train=False, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            output = model(images)
            total_loss += criterion(output, labels).item() * labels.size(0)
            correct += (output.argmax(dim=1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def wait_for_clients(mailbox):
    """Returns the client id of the head and of the tail, once both have registered.

    A client repeats register until it gets its config, so the same id comes
    several times. A new id for a role replaces the old one: that client was
    restarted.
    """
    clients = {}
    while len(clients) < 2:
        msg = mailbox.recv()
        if msg["type"] != "register" or clients.get(msg["role"]) == msg["client"]:
            continue
        clients[msg["role"]] = msg["client"]
        print(f"{msg['role']} registered", flush=True)
    return clients


def wait_for_updates(mailbox, run):
    """Returns the trained weights of the head and of the tail, once both have sent them.

    Messages of any other kind or run are ignored: repeated registers and
    leftovers of an earlier run.
    """
    weights = {}
    while len(weights) < 2:
        msg = mailbox.recv(timeout=TRAINING_TIMEOUT)
        if msg["type"] == "update" and msg["run"] == run:
            weights[msg["role"]] = msg["weights"]
            print(f"{msg['role']} sent its weights", flush=True)
    return weights


def run_server(mailbox, settings):
    """Sends both clients their config, waits for their trained weights and
    joins them. Returns the whole model."""
    run = uuid.uuid4().hex
    mailbox.purge()  # registers of an earlier run; live clients send theirs again
    clients = wait_for_clients(mailbox)
    parts = build_parts(settings["cut"])
    # tail first: head starts sending to tail as soon as it has its config
    for role in ("tail", "head"):
        mailbox.send(role, {"type": "config", "run": run, "role": role,
                            "client": clients[role], "train": settings,
                            "weights": parts[role].state_dict()})
    return join_parts(wait_for_updates(mailbox, run))


def main():
    parser = argparse.ArgumentParser(description="Split learning server")
    parser.add_argument("--steps", type=int,
                        help="number of batches, at most one epoch (default: config.toml)")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="file for the weights of the trained model "
                             "(default: outputs/lenet_mnist.pt)")
    args = parser.parse_args()

    settings = load_settings()
    if args.steps is not None:
        settings["steps"] = args.steps
    mailbox = RabbitMailbox(args.name, "server")
    print(f"server waiting for the clients, settings {settings}", flush=True)
    model = run_server(mailbox, settings)
    mailbox.close()

    start = time.perf_counter()
    test_loss, accuracy = evaluate(model)
    print(f"testing: {time.perf_counter() - start:.1f} s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    print(f"server done: test loss {test_loss:.4f}, test accuracy {accuracy:.2%}, "
          f"model saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
