"""Settings of the coordinator, the split learning server and its clients.

The broker settings below are used by all processes. The model, dataset
and training settings are read from config.toml only by the coordinator, which
sends them to the others.
"""

import os
import tomllib
from pathlib import Path
from urllib.parse import quote

from split_learning.models import check_names

# RabbitMQ login and address
RABBITMQ_USER = "admin"
RABBITMQ_PASSWORD = "admin"
RABBITMQ_HOST = "localhost"
RABBITMQ_PORT = 5672

# The environment variable RABBITMQ_URL, if set, replaces the four values above
RABBITMQ_URL = os.getenv("RABBITMQ_URL") or (
    f"amqp://{quote(RABBITMQ_USER, safe='')}:{quote(RABBITMQ_PASSWORD, safe='')}"
    f"@{RABBITMQ_HOST}:{RABBITMQ_PORT}/%2F")

# config.toml in the project root, or the file named by the environment variable CONFIG_FILE
CONFIG_FILE = Path(os.getenv("CONFIG_FILE")
                   or Path(__file__).resolve().parents[1] / "config.toml")

# The ways to share out the training images, for partition in config.toml
PARTITIONS = ("iid", "dirichlet")


def load_settings(path=CONFIG_FILE):
    """Returns the settings: model and dataset from [model], then lr, momentum,
    batch_size, clients, partition, alpha, rounds, steps and cut from [train].

    Raises ValueError if the model and dataset are not a valid pair, or if
    partition or alpha is not valid.
    """
    with open(path, "rb") as file:
        config = tomllib.load(file)
    settings = {"model": config["model"]["name"], "dataset": config["model"]["dataset"]}
    check_names(settings["model"], settings["dataset"])
    for key in ("lr", "momentum", "batch_size", "clients", "partition", "alpha",
                "rounds", "steps", "cut"):
        settings[key] = config["train"][key]
    if settings["partition"] not in PARTITIONS:
        raise ValueError(f'unknown partition = "{settings["partition"]}"; '
                         f"valid: {', '.join(PARTITIONS)}")
    if settings["alpha"] <= 0:
        raise ValueError(f"alpha must be more than 0, not {settings['alpha']}")
    return settings
