# distributed-computing-sandbox

Simulate federated learning (FL), split learning (SL) and other distributed
computing schemes on a single machine, with each client and server running as a
Docker container.

**Work in progress.** So far there are the models, the data loading and a split
learning example that runs in a single process. There are no Docker containers
and no network communication yet, and FL is not implemented.

## Current status

| Part | Status |
|---|---|
| Models: LeNet, VGG16, ResNet18, all splittable at any layer | done |
| Data: MNIST and CIFAR10 loaders, IID and non-IID partitioning | done |
| Sequential split learning with several clients (LeNet on MNIST) | done, single process |
| Clients and server in Docker containers | planned |
| Federated learning | planned |

## Layout

```
model/      LeNet.py (MNIST), Vgg16.py and ResNet18.py (CIFAR10)
dataset/    Mnist.py, Cifar10.py, partition.py
examples/   split_learning_lenet_mnist.py
data/       downloaded datasets (not in Git)
```

## Setup

Python 3 with PyTorch, torchvision and NumPy:

```bash
pip install torch torchvision numpy
```

Run all commands from the project root. The datasets are downloaded to `data/`
the first time they are used.

## Split learning example

```bash
# 4 clients, IID data
python -m examples.split_learning_lenet_mnist

# 4 clients, non-IID data
python -m examples.split_learning_lenet_mnist --partition dirichlet --alpha 0.5
```

The clients train one after another and share one server. All options are
described at the top of
[the example](examples/split_learning_lenet_mnist.py).

## Using the parts

Each model takes `start_layer` and `end_layer` and builds only the layers in
between (`start_layer` excluded, `end_layer` included):

```python
from model.LeNet import LeNet_MNIST

client = LeNet_MNIST(end_layer=3)    # layer1 ... layer3
server = LeNet_MNIST(start_layer=3)  # layer4 ... layer12
output = server(client(images))
```

If ResNet18 is cut inside a residual block, the first part returns the tuple
`(x, identity)` and the second part takes it as its input.

To give each client its own share of the training data:

```python
from dataset.Mnist import get_dataset, get_dataloader
from dataset.partition import partition_dirichlet

labels = get_dataset(train=True).targets
parts = partition_dirichlet(labels, num_clients=4, alpha=0.5, seed=0)
loader = get_dataloader(train=True, indices=parts[0])  # data of client 0
```

## License

See [LICENSE](LICENSE).
