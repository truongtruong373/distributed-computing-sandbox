"""Split learning client tail: has the remaining layers of the model, but no data.

    python -m split_learning.client_tail [--name sl]

Every round, it gets the weights to start from from the server, answers client
head until head says the round has ended, and sends its weights back. It stops
when the server says so.
"""

import argparse

import torch
from torch import nn

from split_learning.channel import RabbitMailbox, register, wait_for_server
from split_learning.models import build_model


def train_round(mailbox, config, model, optimizer):
    """Answers client head until it says end, then sends the weights and the
    average loss of the round to the server. Returns the loss of every step.

    Messages of any other run are ignored: they are left over from an earlier run.
    """
    run = config["run"]
    model.load_state_dict(config["weights"])  # in place: the optimizer keeps its state
    model.train()
    criterion = nn.CrossEntropyLoss()
    losses = []

    while True:
        msg = mailbox.recv()
        if msg.get("run") != run:
            continue
        if msg["type"] == "end":
            mailbox.send("server", {"type": "update", "run": run, "role": "tail",
                                    "round": config["round"], "weights": model.state_dict(),
                                    "loss": sum(losses) / len(losses)})
            return losses
        assert msg["type"] == "forward", msg["type"]
        smashed = msg["smashed"].requires_grad_()
        optimizer.zero_grad()
        loss = criterion(model(smashed), msg["labels"])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        mailbox.send("head", {"type": "gradient", "run": run, "step": msg["step"],
                              "grad": smashed.grad})
        if len(losses) % 10 == 0:
            print(f"round {config['round']} step {len(losses)}: "
                  f"loss {sum(losses[-10:]) / 10:.4f}", flush=True)


def run_tail(mailbox, config):
    """Trains every round the server sends, until it says stop.

    config is the first one, from register. The model and its optimizer are
    kept from round to round, so the momentum goes on. Returns the loss of
    every step of every round.
    """
    train = config["train"]
    model = build_model(train["model"], train["dataset"], start_layer=train["cut"])
    optimizer = torch.optim.SGD(model.parameters(), lr=train["lr"], momentum=train["momentum"])
    losses = []
    while config["type"] == "config":
        losses += train_round(mailbox, config, model, optimizer)
        config = wait_for_server(mailbox, config["run"])
    return losses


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
