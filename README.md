# distributed-computing-sandbox

Simulate federated learning (FL), split learning (SL) and other distributed
computing schemes on a single machine, with each client and server running as a
Docker container.

**Work in progress.** So far there are the models, the data loading, a split
learning example that runs in a single process, and split learning with one
client and one server over RabbitMQ, which can also run in Docker containers. FL
is not implemented.

## Current status

| Part | Status |
|---|---|
| Models: LeNet, VGG16, ResNet18, all splittable at any layer | done |
| Data: MNIST and CIFAR10 loaders, IID and non-IID partitioning | done |
| Sequential split learning with several clients (LeNet on MNIST) | done, single process |
| Split learning with one client and one server over RabbitMQ | done |
| Client and server in Docker containers | one client |
| Federated learning | planned |

## Layout

```
model/      LeNet.py (MNIST), Vgg16.py and ResNet18.py (CIFAR10)
dataset/    Mnist.py, Cifar10.py, partition.py
examples/   split_learning_lenet_mnist.py
split_learning/  client, server and the channel between them
Dockerfile, docker-compose.yml  containers for split_learning
data/       downloaded datasets (not in Git)
```

## Setup

Python 3 with PyTorch, torchvision, NumPy and pika (the RabbitMQ client):

```bash
pip install torch torchvision numpy pika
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

## Split learning over RabbitMQ

One client with the data and one server, LeNet cut after layer 3. With RabbitMQ
running, start the two in separate terminals, in either order:

```bash
python -m split_learning.server
python -m split_learning.client
```

Set the login and address of your broker in
[config.py](split_learning/config.py), or override them with the environment
variable `RABBITMQ_URL` (`amqp://USER:PASSWORD@HOST:5672/%2F`). The messages are
described in [the channel module](split_learning/channel.py). One client and
one server can use a pair of queues at a time; pass another `--name` to both for
a second pair.

### In Docker

[docker-compose.yml](docker-compose.yml) starts its own RabbitMQ, the server and
the client:

```bash
docker compose up --build              # 50 batches
STEPS=938 docker compose up --build    # one epoch
```

The client and the server exit when the run is finished; stop RabbitMQ with
`Ctrl+C`, and remove the containers with `docker compose down`.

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
