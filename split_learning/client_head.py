"""Split learning client head: has the data and the first layers of the model.

    python -m split_learning.client_head [--name sl]

Every round, it gets the weights to start from from the server, trains with
client tail, which has the remaining layers, and sends its weights back. It
stops when the server says so.
"""

import argparse
import time

import torch

from split_learning.channel import RabbitMailbox, register, wait_for_server
from split_learning.models import build_model, data_module


def ask(mailbox, msg):
    """Sends a batch to client tail and returns its gradient."""
    mailbox.send("tail", msg)
    reply = mailbox.recv()
    while reply.get("run") != msg["run"]:  # left over from an earlier run
        reply = mailbox.recv()
    assert reply["type"] == "gradient" and reply["step"] == msg["step"], reply["type"]
    return reply


class Head:
    """The first layers, their optimizer and the place in the training images.

    All three are kept from round to round: the momentum of the optimizer goes
    on, and each round takes the images after those of the round before.
    """

    def __init__(self, train, seed=0):
        self.train = train
        self.seed = seed
        self.model = build_model(train["model"], train["dataset"], end_layer=train["cut"])
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=train["lr"],
                                         momentum=train["momentum"])
        self.data = data_module(train["model"], train["dataset"])
        self.train_size = len(self.data.get_dataset(train=True))
        self.position = 0  # index of the first training image of the next round

    def next_loader(self):
        """The batches of the next round: the next steps * batch_size images,
        back to the first image after the last one.

        The images of a round are shuffled with the same seed every round, so
        the first round takes the same batches as version 1.
        """
        count = self.train["steps"] * self.train["batch_size"]
        indices = [(self.position + i) % self.train_size for i in range(count)]
        self.position = (self.position + count) % self.train_size
        return self.data.get_dataloader(train=True, batch_size=self.train["batch_size"],
                                        indices=indices, seed=self.seed)

    def train_round(self, mailbox, config):
        """Trains one round from the weights in config, tells client tail it has
        ended and sends the weights to the server."""
        run = config["run"]
        self.model.load_state_dict(config["weights"])  # in place: the optimizer keeps its state
        self.model.train()
        start, sent, received = time.perf_counter(), mailbox.bytes_sent, mailbox.bytes_received

        for step, (images, labels) in enumerate(self.next_loader()):
            self.optimizer.zero_grad()
            smashed = self.model(images)
            reply = ask(mailbox, {"type": "forward", "run": run, "step": step,
                                  "smashed": smashed.detach(), "labels": labels})
            smashed.backward(reply["grad"])
            self.optimizer.step()

        seconds = time.perf_counter() - start
        sent, received = mailbox.bytes_sent - sent, mailbox.bytes_received - received
        print(f"round {config['round']}: training {seconds:.1f} s, sent {sent / 1e6:.1f} MB, "
              f"received {received / 1e6:.1f} MB", flush=True)
        mailbox.send("tail", {"type": "end", "run": run})
        mailbox.send("server", {"type": "update", "run": run, "role": "head",
                                "round": config["round"], "weights": self.model.state_dict(),
                                "seconds": seconds, "sent": sent, "received": received})


def run_head(mailbox, config, seed=0):
    """Trains every round the server sends, until it says stop.

    config is the first one, from register. seed fixes the order of the
    training images in a round. Returns the number of rounds.
    """
    head = Head(config["train"], seed)
    rounds = 0
    while config["type"] == "config":
        head.train_round(mailbox, config)
        rounds += 1
        config = wait_for_server(mailbox, config["run"])
    return rounds


def main():
    parser = argparse.ArgumentParser(description="Split learning client head")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    mailbox = RabbitMailbox(args.name, "head")
    print("head waiting for the server", flush=True)
    config = register(mailbox, "head")
    print(f"head got its config, settings {config['train']}", flush=True)
    rounds = run_head(mailbox, config)
    mailbox.close()
    print(f"head done: {rounds} rounds", flush=True)


if __name__ == "__main__":
    main()
