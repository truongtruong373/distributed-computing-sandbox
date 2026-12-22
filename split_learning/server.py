"""Split learning server: reads the settings and leads the rounds of training,
then saves the trained model.

    python -m split_learning.server [--rounds N] [--steps N] [--name sl]

The model and dataset are named in config.toml. If outputs/<model>_<dataset>.pt
exists, training goes on from its weights, otherwise from a new model. The
server waits for the two clients, head (the first layers, with the data) and
tail (the remaining layers). Every round, it sends both the settings and the
weights of their part; the clients train together and send their weights back;
the server joins the two parts, tests the whole model and writes a line to
outputs/<model>_<dataset>.log. After the last round it tells the clients to
stop and saves the model to the .pt file.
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

# How long to wait for the trained weights: a whole round of training, which
# can be long with many steps or slow links
TRAINING_TIMEOUT = 3600


def weights_file(settings, output_dir=OUTPUT_DIR):
    """outputs/<model>_<dataset>.pt, the file of the trained weights."""
    return Path(output_dir) / f"{settings['model']}_{settings['dataset']}.pt"


def log(path, text):
    """Prints a line with the time and adds it to the log file."""
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(line + "\n")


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
    """The weights to start from: those of the file if it exists, else a new model.

    Returns them and a few words on where they come from, for the log.
    """
    if not path.exists():
        return new_parts(settings), "new model"
    saved = torch.load(path, weights_only=True)
    if (saved["model"], saved["dataset"]) != (settings["model"], settings["dataset"]):
        raise ValueError(f"{path} holds {saved['model']} on {saved['dataset']}")
    return (split_weights(settings, saved["weights"]),
            f"loaded {path.name} (saved {saved['saved']}, "
            f"test accuracy {saved['accuracy']:.2%})")


def save(path, model, settings, test_loss, accuracy):
    """Saves the weights with the model, dataset and settings they were trained with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": settings["model"], "dataset": settings["dataset"],
                "weights": model.state_dict(), "settings": settings,
                "test_loss": test_loss, "accuracy": accuracy,
                "saved": datetime.now().isoformat(timespec="seconds")}, path)


def evaluate(model, loader):
    """Returns the average loss and the accuracy on the batches of the loader."""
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


def wait_for_updates(mailbox, run, round_):
    """Returns the update of the head and of the tail in this round, once both have come.

    Messages of any other kind, run or round are ignored: repeated registers
    and leftovers of an earlier run.
    """
    updates = {}
    while len(updates) < 2:
        msg = mailbox.recv(timeout=TRAINING_TIMEOUT)
        if msg["type"] == "update" and msg["run"] == run and msg["round"] == round_:
            updates[msg["role"]] = msg
    return updates


def train_round(mailbox, run, round_, clients, settings, parts):
    """Sends both clients their config with the weights of their part and
    returns their updates, and the seconds this took."""
    start = time.perf_counter()
    # tail first: head starts sending to tail as soon as it has its config
    for role in ("tail", "head"):
        mailbox.send(role, {"type": "config", "run": run, "role": role,
                            "client": clients[role], "round": round_,
                            "train": settings, "weights": parts[role]})
    updates = wait_for_updates(mailbox, run, round_)
    return updates, time.perf_counter() - start


def serve(mailbox, settings, output_dir=OUTPUT_DIR):
    """One whole run: load or build, train the rounds with the clients, testing
    after each, then stop the clients and save.

    Returns the test loss and the accuracy after every round.
    """
    for key in ("rounds", "steps"):
        if settings[key] < 1:
            raise ValueError(f"{key} must be at least 1, not {settings[key]}")
    path = weights_file(settings, output_dir)
    log_path = path.with_suffix(".log")
    run = uuid.uuid4().hex
    tag = f"run {run[:8]}"
    parts, origin = initial_parts(settings, path)
    # before the clients get their config: if the dataset is missing, it is
    # downloaded here, so that client head does not download it at the same time
    test_loader = data_module(settings["model"], settings["dataset"]).get_dataloader(
        train=False, batch_size=256)
    print(f"{origin}; server waiting for the clients", flush=True)
    mailbox.purge()  # registers of an earlier run; live clients send theirs again
    clients = wait_for_clients(mailbox)
    log(log_path, f"{tag} start: {origin}, settings {settings}")

    scores = []
    for round_ in range(1, settings["rounds"] + 1):
        updates, seconds = train_round(mailbox, run, round_, clients, settings, parts)
        parts = {role: update["weights"] for role, update in updates.items()}
        model = join_parts(settings, parts)
        test_loss, accuracy = evaluate(model, test_loader)
        scores.append((test_loss, accuracy))
        head = updates["head"]
        log(log_path, f"{tag} round {round_}/{settings['rounds']}: "
                      f"train loss {updates['tail']['loss']:.4f}, "
                      f"test loss {test_loss:.4f}, test accuracy {accuracy:.2%}, "
                      f"training {head['seconds']:.1f} s (server {seconds:.1f} s), "
                      f"head sent {head['sent'] / 1e6:.1f} MB, "
                      f"received {head['received'] / 1e6:.1f} MB")

    for role in ("head", "tail"):
        mailbox.send(role, {"type": "stop", "run": run})
    save(path, model, settings, test_loss, accuracy)
    log(log_path, f"{tag} end: saved {path.name}")
    return scores


def main():
    parser = argparse.ArgumentParser(description="Split learning server")
    parser.add_argument("--rounds", type=int, help="rounds of training (default: config.toml)")
    parser.add_argument("--steps", type=int,
                        help="training batches per round (default: config.toml)")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    settings = load_settings()
    for key in ("rounds", "steps"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    print(f"settings {settings}", flush=True)
    mailbox = RabbitMailbox(args.name, "server")
    serve(mailbox, settings)
    mailbox.close()


if __name__ == "__main__":
    main()
