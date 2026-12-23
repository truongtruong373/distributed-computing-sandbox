"""Split learning server: trains the remaining layers of the model, has no data.

    python -m split_learning.server [--name sl]

It gets the weights to start from from the coordinator, trains on every batch
that a client sends and answers with the gradient. When the coordinator asks
for them, it sends its weights back. It stops when the coordinator says so.
"""

import argparse

import torch
from torch import nn

from split_learning.channel import RabbitMailbox, receive, register
from split_learning.models import build_model


class Tail:
    """The layers after cut and their optimizer.

    Both are kept for the whole run, so the momentum of the optimizer goes on.
    """

    def __init__(self, train):
        self.model = build_model(train["model"], train["dataset"], start_layer=train["cut"])
        self.model.train()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=train["lr"],
                                         momentum=train["momentum"])
        self.criterion = nn.CrossEntropyLoss()

    def step(self, smashed, labels):
        """Trains on one batch. Returns the loss and the gradient of smashed."""
        smashed.requires_grad_()
        self.optimizer.zero_grad()
        loss = self.criterion(self.model(smashed), labels)
        loss.backward()
        self.optimizer.step()
        return loss.item(), smashed.grad


def run_server(mailbox, config):
    """Does what the messages ask for, until the coordinator says stop.

    config is the message from register. Returns the loss of every step.
    """
    run = config["run"]
    tail = Tail(config["train"])
    losses, reported = [], 0  # reported: how many the coordinator already has
    while True:
        msg = receive(mailbox, run, ("weights", "forward", "collect", "stop"))
        if msg["type"] == "weights":
            tail.model.load_state_dict(msg["weights"])  # in place: the optimizer keeps its state
        elif msg["type"] == "forward":
            loss, grad = tail.step(msg["smashed"], msg["labels"])
            losses.append(loss)
            mailbox.send(msg["client"], {"type": "gradient", "run": run, "step": msg["step"],
                                         "grad": grad})
            if len(losses) % 10 == 0:
                print(f"step {len(losses)}: loss {sum(losses[-10:]) / 10:.4f}", flush=True)
        elif msg["type"] == "collect":
            mailbox.send("coordinator", {"type": "update", "run": run, "role": "server",
                                         "round": msg["round"],
                                         "weights": tail.model.state_dict(),
                                         "losses": losses[reported:]})
            reported = len(losses)
        else:
            return losses


def main():
    parser = argparse.ArgumentParser(description="Split learning server")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    mailbox = RabbitMailbox(args.name, "server")
    print("server waiting for the coordinator", flush=True)
    config = register(mailbox, "server")
    print(f"server got its config, settings {config['train']}", flush=True)
    losses = run_server(mailbox, config)
    mailbox.close()
    print(f"server done: {len(losses)} steps, last loss {losses[-1]:.10f}", flush=True)


if __name__ == "__main__":
    main()
