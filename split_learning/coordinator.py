"""Split learning coordinator: hands out the weights, joins and tests the model.

    python -m split_learning.coordinator [--rounds N] [--steps N] [--name sl]

The model and dataset are named in config.toml. If outputs/<model>_<dataset>.pt
exists, training goes on from its weights, otherwise from a new model. The
coordinator does no training: it waits for the server (the remaining layers)
and the client (the first layers, with the data) and sends them the settings.
Every round, it sends both the weights of their part, gets the trained ones
back, joins them, tests the whole model and writes a line to
outputs/<model>_<dataset>.log. After the last round it tells both to stop and
saves the model to the .pt file.
"""

import argparse
import time
import uuid
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

from split_learning.channel import RabbitMailbox, receive
from split_learning.config import load_settings
from split_learning.models import build_model, data_module

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

# How long to wait for the trained weights of the client: its whole turn, which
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


def wait_for_all(mailbox):
    """Returns the id of the server and of the client, once both have registered.

    They repeat register until they get their config, so the same id comes
    several times. A new id for a role replaces the old one: that process was
    restarted.
    """
    ids = {}
    while len(ids) < 2:
        msg = mailbox.recv()
        if msg["type"] != "register" or ids.get(msg["role"]) == msg["id"]:
            continue
        ids[msg["role"]] = msg["id"]
        print(f"{msg['role']} registered", flush=True)
    return ids


def train_round(mailbox, run, round_, parts):
    """Trains one round from the weights in parts. Returns the update of the
    client and of the server."""
    # server first: the client starts sending to it as soon as it has its weights
    for role, part in (("server", "tail"), ("client", "head")):
        mailbox.send(role, {"type": "weights", "run": run, "round": round_,
                            "weights": parts[part]})
    client = receive(mailbox, run, ("update",), TRAINING_TIMEOUT)
    # the client has the gradient of its last step, so the server has done them all
    mailbox.send("server", {"type": "collect", "run": run, "round": round_})
    server = receive(mailbox, run, ("update",))
    assert (client["role"], server["role"]) == ("client", "server")
    assert client["round"] == server["round"] == round_
    return client, server


def coordinate(mailbox, settings, output_dir=OUTPUT_DIR):
    """One whole run: load or build, lead the rounds of training, testing
    after each, then stop the others and save.

    Returns the loss of every training step, and the test loss and the accuracy
    after every round.
    """
    for key in ("rounds", "steps"):
        if settings[key] < 1:
            raise ValueError(f"{key} must be at least 1, not {settings[key]}")
    path = weights_file(settings, output_dir)
    log_path = path.with_suffix(".log")
    run = uuid.uuid4().hex
    tag = f"run {run[:8]}"
    parts, origin = initial_parts(settings, path)
    # before the others get their config: if the dataset is missing, it is
    # downloaded here, so that the client does not download it at the same time
    test_loader = data_module(settings["model"], settings["dataset"]).get_dataloader(
        train=False, batch_size=256)
    print(f"{origin}; coordinator waiting for the server and the client", flush=True)
    mailbox.purge()  # registers of an earlier run; live processes send theirs again
    ids = wait_for_all(mailbox)
    log(log_path, f"{tag} start: {origin}, settings {settings}")

    for role, id_ in ids.items():
        mailbox.send(role, {"type": "config", "run": run, "id": id_, "train": settings})

    all_losses, scores = [], []
    for round_ in range(1, settings["rounds"] + 1):
        start = time.perf_counter()
        client, server = train_round(mailbox, run, round_, parts)
        seconds = time.perf_counter() - start
        parts = {"head": client["weights"], "tail": server["weights"]}
        model = join_parts(settings, parts)
        test_loss, accuracy = evaluate(model, test_loader)
        losses = server["losses"]
        all_losses += losses
        scores.append((test_loss, accuracy))
        log(log_path, f"{tag} round {round_}/{settings['rounds']}: "
                      f"train loss {sum(losses) / len(losses):.4f}, "
                      f"test loss {test_loss:.4f}, test accuracy {accuracy:.2%}, "
                      f"training {client['seconds']:.1f} s (whole round {seconds:.1f} s), "
                      f"client sent {client['sent'] / 1e6:.1f} MB, "
                      f"received {client['received'] / 1e6:.1f} MB")

    for role in ids:
        mailbox.send(role, {"type": "stop", "run": run})
    save(path, model, settings, test_loss, accuracy)
    log(log_path, f"{tag} end: saved {path.name}")
    return all_losses, scores


def main():
    parser = argparse.ArgumentParser(description="Split learning coordinator")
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
    mailbox = RabbitMailbox(args.name, "coordinator")
    coordinate(mailbox, settings)
    mailbox.close()


if __name__ == "__main__":
    main()
