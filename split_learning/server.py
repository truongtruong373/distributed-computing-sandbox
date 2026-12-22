"""Split learning server: reads the settings, builds LeNet and sends each client its part.

    python -m split_learning.server [--steps N] [--name sl]

The server waits for the two clients, head (the first layers, with the data)
and tail (the remaining layers), sends both the settings of config.toml and the
initial weights of their part, then exits. The clients then train together.
"""

import argparse
import uuid

import torch

from model.LeNet import LeNet_MNIST
from split_learning.channel import RabbitMailbox
from split_learning.config import load_settings


def build_parts(cut):
    """The two parts of LeNet, with the same initial weights every time.

    Each part has its own seed (0 for head, 1 for tail), as in version 1.
    """
    torch.manual_seed(0)
    head = LeNet_MNIST(end_layer=cut)
    torch.manual_seed(1)
    tail = LeNet_MNIST(start_layer=cut)
    return {"head": head, "tail": tail}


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


def run_server(mailbox, settings):
    """Sends both clients their config once they have registered. Returns the id of the run."""
    run = uuid.uuid4().hex
    mailbox.purge()  # registers of an earlier run; live clients send theirs again
    clients = wait_for_clients(mailbox)
    parts = build_parts(settings["cut"])
    # tail first: head starts sending to tail as soon as it has its config
    for role in ("tail", "head"):
        mailbox.send(role, {"type": "config", "run": run, "role": role,
                            "client": clients[role], "train": settings,
                            "weights": parts[role].state_dict()})
    return run


def main():
    parser = argparse.ArgumentParser(description="Split learning server")
    parser.add_argument("--steps", type=int,
                        help="number of batches, at most one epoch (default: config.toml)")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    settings = load_settings()
    if args.steps is not None:
        settings["steps"] = args.steps
    mailbox = RabbitMailbox(args.name, "server")
    print(f"server waiting for the clients, settings {settings}", flush=True)
    run_server(mailbox, settings)
    mailbox.close()
    print("server done: config and weights sent", flush=True)


if __name__ == "__main__":
    main()
