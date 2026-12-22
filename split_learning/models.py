"""The models and datasets that split learning can use, by the names of config.toml.

To add a pair, add it to PAIRS and to the comment in config.toml. The names
are also part of the weights file outputs/<model>_<dataset>.pt, so keep them
exactly as written here.

The modules are imported only when used: client tail has no data, and its
Docker image has no torchvision.
"""

import importlib

# (model, dataset) -> (module and class of the model, module of the dataset)
PAIRS = {
    ("LeNet", "MNIST"): ("model.LeNet", "LeNet_MNIST", "dataset.Mnist"),
}


def check_names(model, dataset):
    """Raises ValueError if the pair is not in PAIRS."""
    if (model, dataset) not in PAIRS:
        valid = ", ".join(f'model = "{m}", dataset = "{d}"' for m, d in PAIRS)
        raise ValueError(f'unknown model = "{model}", dataset = "{dataset}"; '
                         f"valid pairs: {valid}")


def build_model(model, dataset, **layers):
    """The model, or a part of it: layers are start_layer and end_layer."""
    check_names(model, dataset)
    module, name, _ = PAIRS[model, dataset]
    return getattr(importlib.import_module(module), name)(**layers)


def data_module(model, dataset):
    """The module of the dataset, with get_dataset() and get_dataloader()."""
    check_names(model, dataset)
    return importlib.import_module(PAIRS[model, dataset][2])
