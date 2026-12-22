"""Split learning client tail: has the remaining layers of LeNet, but no data.

    python -m split_learning.client_tail [--name sl]

It gets the settings and its initial weights from the server, answers client
head until head says it has ended, and sends its weights back.
"""

import argparse

import torch
from torch import nn

from model.LeNet import LeNet_MNIST
from split_learning.channel import RabbitMailbox, register


def build_model(config):
    """The remaining layers, with the weights sent by the server."""
    model = LeNet_MNIST(start_layer=config["train"]["cut"])
    model.load_state_dict(config["weights"])
    return model


def run_tail(mailbox, config):
    """Answers client head until it says end, then sends the weights to the
    server. Returns the loss of every step.

    Messages of any other run are ignored: they are left over from an earlier run.
    """
    train, run = config["train"], config["run"]
    model = build_model(config)
    optimizer = torch.optim.SGD(model.parameters(), lr=train["lr"], momentum=train["momentum"])
    criterion = nn.CrossEntropyLoss()
    model.train()
    losses = []

    while True:
        msg = mailbox.recv()
        if msg.get("run") != run:
            continue
        if msg["type"] == "end":
            mailbox.send("server", {"type": "update", "run": run, "role": "tail",
                                    "weights": model.state_dict()})
            return losses
        smashed = msg["smashed"].requires_grad_()
        optimizer.zero_grad()
        loss = criterion(model(smashed), msg["labels"])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        mailbox.send("head", {"type": "gradient", "run": run, "step": msg["step"],
                              "grad": smashed.grad})
        if len(losses) % 10 == 0:
            print(f"step {len(losses)}: loss {sum(losses[-10:]) / 10:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Split learning client tail")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    mailbox = RabbitMailbox(args.name, "tail")
    print("tail waiting for the server", flush=True)
    config = register(mailbox, "tail")
    print(f"tail got its config, settings {config['train']}", flush=True)
    losses = run_tail(mailbox, config)
    mailbox.close()
    print(f"tail done: {len(losses)} steps, last loss {losses[-1]:.10f}", flush=True)


if __name__ == "__main__":
    main()
