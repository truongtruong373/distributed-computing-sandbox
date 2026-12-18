"""Split learning server: has the remaining layers of LeNet, but no data.

    python -m split_learning.server [--name sl]

The server trains one run of the client, scores its test images and then exits.
"""

import argparse
import copy

import torch
from torch import nn

from model.LeNet import LeNet_MNIST
from split_learning.channel import rabbit_server
from split_learning.config import CUT, LR, MOMENTUM


def build_model(seed=1):
    """The remaining layers, with the same initial weights every time."""
    torch.manual_seed(seed)
    return LeNet_MNIST(start_layer=CUT)


def run_server(model, channel):
    """Answers the client until it says stop. Returns the loss of every step.

    A "start" message begins a new run from the initial weights. Messages of any
    other run are ignored: they are left over from a client that was stopped.
    A "test" batch is only scored: it does not change the weights.
    """
    initial_weights = copy.deepcopy(model.state_dict())
    criterion = nn.CrossEntropyLoss()
    model.train()
    run, optimizer, losses = None, None, []

    while True:
        msg = channel.recv()
        if msg["type"] == "start":
            run, losses = msg["run"], []
            model.load_state_dict(initial_weights)
            optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
        elif msg["run"] != run:
            continue
        elif msg["type"] == "stop":
            return losses
        elif msg["type"] == "test":
            model.eval()
            with torch.no_grad():
                output = model(msg["smashed"])
            model.train()
            channel.send({"type": "score", "run": run, "step": msg["step"],
                          "loss": criterion(output, msg["labels"]).item(),
                          "correct": (output.argmax(dim=1) == msg["labels"]).sum().item()})
        else:
            smashed = msg["smashed"].requires_grad_()
            optimizer.zero_grad()
            loss = criterion(model(smashed), msg["labels"])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            channel.send({"type": "gradient", "run": run, "step": msg["step"],
                          "grad": smashed.grad})
            if len(losses) % 10 == 0:
                print(f"step {len(losses)}: loss {sum(losses[-10:]) / 10:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Split learning server")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    model = build_model()
    channel = rabbit_server(args.name)
    print("server waiting for a client", flush=True)
    losses = run_server(model, channel)
    channel.close()
    print(f"server done: {len(losses)} steps, last loss {losses[-1]:.10f}")


if __name__ == "__main__":
    main()
