"""Split learning server: reads the settings, sends each client its part of the
model, then joins the trained parts, tests them and saves them.

    python -m split_learning.server [--steps N] [--name sl]

The model and dataset are named in config.toml. If outputs/<model>_<dataset>.pt
exists, training goes on from its weights, otherwise from a new model. The
server waits for the two clients, head (the first layers, with the data) and
tail (the remaining layers), and sends both the settings and the weights of
their part. The clients train together and send their weights back. The server
joins the two parts, tests the whole model and saves it to that same file.
"""

import argparse
import time
import uuid
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

from split_learning.channel import RabbitMailbox
from split_learning.config import load_settings
from split_learning.models import build_model, data_module

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

# How long to wait for the trained weights: a whole run of training, which can
# be long with many steps or slow links
TRAINING_TIMEOUT = 3600


def weights_file(settings, output_dir=OUTPUT_DIR):
    """outputs/<model>_<dataset>.pt, the file of the trained weights."""
    return Path(output_dir) / f"{settings['model']}_{settings['dataset']}.pt"


def new_parts(settings):
    """The weights of the two parts of a new model, the same every time.

    Each part has its own seed (0 for head, 1 for tail), as in version 1.
    """
    names, cut = (settings["model"], settings["dataset"]), settings["cut"]
    torch.manual_seed(0)
    head = build_model(*names, end_layer=cut)
    torch.manual_seed(1)
    tail = build_model(*names, start_layer=cut)
    return {"head": head.state_dict(), "tail": tail.state_dict()}


def split_weights(settings, weights):
    """The weights of the whole model, split at cut into those of the two parts.

    The layers have the same names in the parts and in the whole model.
    """
    names, cut = (settings["model"], settings["dataset"]), settings["cut"]
    parts = {"head": build_model(*names, end_layer=cut),
             "tail": build_model(*names, start_layer=cut)}
    return {role: {key: weights[key] for key in part.state_dict()}
            for role, part in parts.items()}


def join_parts(settings, weights):
    """The whole model with the weights of both parts."""
    model = build_model(settings["model"], settings["dataset"])
    model.load_state_dict(weights["head"] | weights["tail"])
    return model


def initial_parts(settings, path):
    """The weights to start from: those of the file if it exists, else a new model."""
    if not path.exists():
        print(f"no {path}, new model", flush=True)
        return new_parts(settings)
    saved = torch.load(path, weights_only=True)
    if (saved["model"], saved["dataset"]) != (settings["model"], settings["dataset"]):
        raise ValueError(f"{path} holds {saved['model']} on {saved['dataset']}")
    print(f"loaded {path} (saved {saved['saved']}, "
          f"test accuracy {saved['accuracy']:.2%})", flush=True)
    return split_weights(settings, saved["weights"])


def save(path, model, settings, test_loss, accuracy):
    """Saves the weights with the model, dataset and settings they were trained with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": settings["model"], "dataset": settings["dataset"],
                "weights": model.state_dict(), "settings": settings,
                "test_loss": test_loss, "accuracy": accuracy,
                "saved": datetime.now().isoformat(timespec="seconds")}, path)


def evaluate(model, data, batch_size=256):
    """Returns the average loss and the accuracy on the test set of the data module."""
    loader = data.get_dataloader(train=False, batch_size=batch_size)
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


def run_server(mailbox, settings, parts):
    """Sends both clients their config with the weights of their part, waits
    for their trained weights and returns them."""
    run = uuid.uuid4().hex
    mailbox.purge()  # registers of an earlier run; live clients send theirs again
    clients = wait_for_clients(mailbox)
    # tail first: head starts sending to tail as soon as it has its config
    for role in ("tail", "head"):
        mailbox.send(role, {"type": "config", "run": run, "role": role,
                            "client": clients[role], "train": settings,
                            "weights": parts[role]})
    return wait_for_updates(mailbox, run)


def serve(mailbox, settings, output_dir=OUTPUT_DIR):
    """One whole run: load or build, train with the clients, test and save.

    Returns the test loss and the accuracy.
    """
    path = weights_file(settings, output_dir)
    parts = initial_parts(settings, path)
    print("server waiting for the clients", flush=True)
    model = join_parts(settings, run_server(mailbox, settings, parts))

    start = time.perf_counter()
    test_loss, accuracy = evaluate(model, data_module(settings["model"], settings["dataset"]))
    print(f"testing: {time.perf_counter() - start:.1f} s", flush=True)
    save(path, model, settings, test_loss, accuracy)
    print(f"server done: test loss {test_loss:.4f}, test accuracy {accuracy:.2%}, "
          f"saved to {path}", flush=True)
    return test_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Split learning server")
    parser.add_argument("--steps", type=int,
                        help="number of batches, at most one epoch (default: config.toml)")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    settings = load_settings()
    if args.steps is not None:
        settings["steps"] = args.steps
    print(f"settings {settings}", flush=True)
    mailbox = RabbitMailbox(args.name, "server")
    serve(mailbox, settings)
    mailbox.close()


if __name__ == "__main__":
    main()
