"""Split learning coordinator: hands out the weights, joins and tests the model.

    python -m split_learning.coordinator [--clients N] [--rounds N] [--steps N] [--name sl]

The model and dataset are named in config.toml. If outputs/<model>_<dataset>.pt
exists, training goes on from its weights, otherwise from a new model. The
coordinator does no training: it waits for the server (the remaining layers)
and for all clients (the first layers, each with its share of the data) and
sends them the settings, and each client the list of its training images.

Every round, it sends the server and the first client the weights of their
part. The clients take turns: when one has sent its trained weights back, the
coordinator passes them to the next. After the last one it gets the weights of
the server too, joins the two parts, tests the whole model and writes a line to
outputs/<model>_<dataset>.log. After the last round it tells all to stop and
saves the model to the .pt file.
"""

import argparse
import contextlib
import time
import uuid
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

from dataset.partition import class_counts, partition_dirichlet, partition_iid
from split_learning.channel import RabbitMailbox, receive
from split_learning.config import load_settings
from split_learning.models import build_model, data_module

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

# How long the turn of one client may take, which can be long with many steps or
# slow links, and how often to check that the client still runs, in seconds
TURN_TIMEOUT = 3600
ALIVE_CHECK = 10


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


def share_images(settings):
    """Shares out the training images as partition and alpha say.

    Returns the indices of the images of every client, and how many it has of
    each class. Every image goes to exactly one client, and the shares are the
    same every time.
    """
    labels = data_module(settings["model"], settings["dataset"]).get_dataset(train=True).targets
    if settings["partition"] == "iid":
        shares = partition_iid(labels, settings["clients"])
    else:
        shares = partition_dirichlet(labels, settings["clients"], settings["alpha"])
    shares = [sorted(share) for share in shares]
    return shares, class_counts(labels, shares).tolist()


def wait_for_all(mailbox, num_clients):
    """Waits until the server and num_clients clients have registered.

    Returns the id of each by its address: the server first, then the clients
    in the order in which they registered. They repeat register until they get
    their config, so the same one comes several times. A new id of the server
    replaces the old one: it was restarted. Clients that have ended in the
    meantime do not count.
    """
    server, clients = {}, {}
    while True:
        msg = mailbox.recv()
        if msg["type"] != "register":
            continue
        known = server if msg["role"] == "server" else clients
        if known.get(msg["address"]) == msg["id"]:
            continue
        known[msg["address"]] = msg["id"]
        clients = {address: id_ for address, id_ in clients.items() if mailbox.alive(address)}
        print(f"{msg['role']} registered; server: {len(server)} of 1, "
              f"clients: {len(clients)} of {num_clients}", flush=True)
        if server and len(clients) == num_clients:
            return server | clients


def wait_for_turn(mailbox, run, address, number):
    """Returns the update of the client whose turn it is.

    Raises ConnectionError if the client ends before it has sent it.
    """
    deadline = time.monotonic() + TURN_TIMEOUT
    while True:
        try:
            return receive(mailbox, run, ("update",), ALIVE_CHECK)
        except TimeoutError:
            if not mailbox.alive(address):
                raise ConnectionError(f"client {number} has ended during its turn") from None
            if time.monotonic() >= deadline:
                raise


def train_round(mailbox, run, round_, clients, parts):
    """Trains one round from the weights in parts: every client in turn.

    clients are their addresses, in the order of training. Returns the new
    parts, the updates of the clients and the loss of every step.
    """
    mailbox.send("server", {"type": "weights", "run": run, "round": round_,
                            "weights": parts["tail"]})
    head, updates = parts["head"], []
    for number, address in enumerate(clients, start=1):
        mailbox.send(address, {"type": "weights", "run": run, "round": round_, "weights": head})
        update = wait_for_turn(mailbox, run, address, number)
        head = update["weights"]
        updates.append(update)
        print(f"round {round_}: client {number} of {len(clients)} has trained", flush=True)
    # every client has the gradient of its last step, so the server has done them all
    mailbox.send("server", {"type": "collect", "run": run, "round": round_})
    server = receive(mailbox, run, ("update",))
    assert server["role"] == "server" and server["round"] == round_
    return {"head": head, "tail": server["weights"]}, updates, server["losses"]


def stop_all(mailbox, run, addresses, **error):
    """Tells the server and all clients to stop, also if some have already ended."""
    for address in addresses:
        with contextlib.suppress(ConnectionError):
            mailbox.send(address, {"type": "stop", "run": run, **error})


def coordinate(mailbox, settings, output_dir=OUTPUT_DIR):
    """One whole run: load or build, lead the rounds of training, testing
    after each, then stop the others and save.

    Returns the loss of every training step, and the test loss and the accuracy
    after every round.
    """
    for key in ("clients", "rounds", "steps"):
        if settings[key] < 1:
            raise ValueError(f"{key} must be at least 1, not {settings[key]}")
    path = weights_file(settings, output_dir)
    log_path = path.with_suffix(".log")
    run = uuid.uuid4().hex
    tag = f"run {run[:8]}"
    parts, origin = initial_parts(settings, path)
    # before the others get their config: if the dataset is missing, it is
    # downloaded here, so that the clients do not download it at the same time
    test_loader = data_module(settings["model"], settings["dataset"]).get_dataloader(
        train=False, batch_size=256)
    shares, counts = share_images(settings)
    print(f"{origin}; coordinator waiting for the server and "
          f"{settings['clients']} clients", flush=True)
    mailbox.purge()  # registers of an earlier run; live processes send theirs again
    ids = wait_for_all(mailbox, settings["clients"])
    clients = list(ids)[1:]  # without the server
    log(log_path, f"{tag} start: {origin}, settings {settings}")
    for number, count in enumerate(counts, start=1):
        log(log_path, f"{tag} client {number}: {sum(count)} images, per class {count}")

    try:
        config = {"type": "config", "run": run, "train": settings}
        mailbox.send("server", config | {"id": ids["server"]})
        for number, (address, share) in enumerate(zip(clients, shares), start=1):
            mailbox.send(address, config | {"id": ids[address], "number": number,
                                            "indices": torch.tensor(share)})

        all_losses, scores = [], []
        for round_ in range(1, settings["rounds"] + 1):
            start = time.perf_counter()
            parts, updates, losses = train_round(mailbox, run, round_, clients, parts)
            seconds = time.perf_counter() - start
            model = join_parts(settings, parts)
            test_loss, accuracy = evaluate(model, test_loader)
            all_losses += losses
            scores.append((test_loss, accuracy))
            total = {key: sum(update[key] for update in updates)
                     for key in ("seconds", "sent", "received")}
            log(log_path, f"{tag} round {round_}/{settings['rounds']}: "
                          f"train loss {sum(losses) / len(losses):.4f}, "
                          f"test loss {test_loss:.4f}, test accuracy {accuracy:.2%}, "
                          f"training {total['seconds']:.1f} s (whole round {seconds:.1f} s), "
                          f"clients sent {total['sent'] / 1e6:.1f} MB, "
                          f"received {total['received'] / 1e6:.1f} MB")
            # the clients train one after another, steps batches each
            steps = settings["steps"]
            assert len(losses) == len(clients) * steps, len(losses)
            for number, update in enumerate(updates, start=1):
                loss = sum(losses[(number - 1) * steps:number * steps]) / steps
                log(log_path, f"{tag} round {round_}/{settings['rounds']} client {number}: "
                              f"train loss {loss:.4f}, training {update['seconds']:.1f} s")
    except (Exception, KeyboardInterrupt) as error:
        reason = f"{type(error).__name__} {error}".strip()
        log(log_path, f"{tag} failed: {reason}")
        stop_all(mailbox, run, ids, error=reason)
        raise

    stop_all(mailbox, run, ids)
    save(path, model, settings, test_loss, accuracy)
    log(log_path, f"{tag} end: saved {path.name}")
    return all_losses, scores


def main():
    parser = argparse.ArgumentParser(description="Split learning coordinator")
    parser.add_argument("--clients", type=int, help="number of clients (default: config.toml)")
    parser.add_argument("--rounds", type=int, help="rounds of training (default: config.toml)")
    parser.add_argument("--steps", type=int,
                        help="training batches of each client per round (default: config.toml)")
    parser.add_argument("--name", default="sl", help="prefix of the queue names")
    args = parser.parse_args()

    settings = load_settings()
    for key in ("clients", "rounds", "steps"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    print(f"settings {settings}", flush=True)
    mailbox = RabbitMailbox(args.name, "coordinator")
    coordinate(mailbox, settings)
    mailbox.close()


if __name__ == "__main__":
    main()
