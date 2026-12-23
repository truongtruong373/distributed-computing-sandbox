"""Split learning client: has a share of the data and the first layers of the model.

    python -m split_learning.client [--name sl]

Start as many as config.toml says. The coordinator numbers the clients in the
order in which they register; the number decides which share of the training
images a client uses.

The clients take turns. When a client gets weights from the coordinator, it is
its turn: it trains from them with the server, which has the remaining layers,
and sends the new weights back to the coordinator. It stops when the
coordinator says so.
"""

import argparse
import time

import torch

from dataset.partition import partition_iid
from split_learning.channel import RabbitMailbox, receive, register
from split_learning.models import build_model, data_module


# How long to wait for the next turn: until all the other clients have had theirs
TURN_TIMEOUT = 3600


class Client:
    """The first layers, their optimizer, the client's share of the training
    images and its place in them.

    All are kept from round to round: the momentum of the optimizer goes on,
    and each round takes the images after those of the round before.

    number is the place of the client in the order of training, from 1.
    """

    def __init__(self, train, number):
        self.train = train
        self.seed = number - 1  # fixes the order of the images in a round
        self.model = build_model(train["model"], train["dataset"], end_layer=train["cut"])
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=train["lr"],
                                         momentum=train["momentum"])
        self.data = data_module(train["model"], train["dataset"])
        # every client computes the same split and takes its own share
        labels = self.data.get_dataset(train=True).targets
        self.share = sorted(partition_iid(labels, train["clients"])[number - 1])
        self.position = 0  # place in the share of the first image of the next round

    def next_loader(self):
        """The batches of the next round: the next steps * batch_size images of
        the share, back to its first image after the last one.

        The images of a round are shuffled with the same seed every round. With
        one client, the first round takes the same batches as version 1.
        """
        count = self.train["steps"] * self.train["batch_size"]
        indices = [self.share[(self.position + i) % len(self.share)] for i in range(count)]
        self.position = (self.position + count) % len(self.share)
        return self.data.get_dataloader(train=True, batch_size=self.train["batch_size"],
                                        indices=indices, seed=self.seed)

    def train_round(self, mailbox, start_from):
        """Trains its turn of a round from the weights in the message start_from,
        then sends the new weights to the coordinator."""
        run, round_ = start_from["run"], start_from["round"]
        self.model.load_state_dict(start_from["weights"])  # in place: the optimizer keeps its state
        self.model.train()
        start, sent, received = time.perf_counter(), mailbox.bytes_sent, mailbox.bytes_received

        for step, (images, labels) in enumerate(self.next_loader()):
            self.optimizer.zero_grad()
            smashed = self.model(images)
            mailbox.send("server", {"type": "forward", "run": run, "client": mailbox.address,
                                    "step": step, "smashed": smashed.detach(),
                                    "labels": labels})
            reply = receive(mailbox, run, ("gradient",))
            assert reply["step"] == step, (reply["step"], step)
            smashed.backward(reply["grad"])
            self.optimizer.step()

        seconds = time.perf_counter() - start
        sent, received = mailbox.bytes_sent - sent, mailbox.bytes_received - received
        print(f"round {round_}: training {seconds:.1f} s, sent {sent / 1e6:.1f} MB, "
              f"received {received / 1e6:.1f} MB", flush=True)
        mailbox.send("coordinator", {"type": "update", "run": run, "role": "client",
                                     "round": round_, "weights": self.model.state_dict(),
                                     "seconds": seconds, "sent": sent, "received": received})


def run_client(mailbox, config):
    """Trains a round each time the coordinator sends weights, until it says stop.

    config is the message from register. Returns the number of rounds.
    """
    client = Client(config["train"], config["number"])
    print(f"{len(client.share)} training images", flush=True)
    rounds = 0
    msg = receive(mailbox, config["run"], ("weights", "stop"), TURN_TIMEOUT)
    while msg["type"] == "weights":
        client.train_round(mailbox, msg)
        rounds += 1
        msg = receive(mailbox, config["run"], ("weights", "stop"), TURN_TIMEOUT)
    return rounds


def main():
    parser = argparse.ArgumentParser(description="Split learning client")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    mailbox = RabbitMailbox(args.name, "client")
    print("client waiting for the coordinator", flush=True)
    config = register(mailbox, "client")
    print(f"client is number {config['number']} of {config['train']['clients']}, "
          f"settings {config['train']}", flush=True)
    rounds = run_client(mailbox, config)
    mailbox.close()
    print(f"client done: {rounds} rounds", flush=True)


if __name__ == "__main__":
    main()
