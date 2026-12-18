# distributed-computing-sandbox

Simulate federated learning (FL), split learning (SL) and other distributed
computing schemes on a single machine, with each client and server running as a
Docker container.

**Work in progress.** So far there are the models, the data loading, a split
learning example that runs in a single process, and split learning with one
client and one server over RabbitMQ, which can also run in Docker containers.
Federated learning is not implemented yet.

## Current status

| Part | Status |
|---|---|
| Models: LeNet, VGG16, ResNet18, all splittable at any layer | done |
| Data: MNIST and CIFAR10 loaders, IID and non-IID partitioning | done |
| Sequential split learning with several clients (LeNet on MNIST) | done, single process |
| Split learning with one client and one server over RabbitMQ, with test accuracy | done |
| Client and server in Docker containers | one client |
| CPU, memory and bandwidth limits, with training and testing time | done |
| Federated learning | planned |

## Layout

```
model/           LeNet.py (MNIST), Vgg16.py and ResNet18.py (CIFAR10)
dataset/         Mnist.py, Cifar10.py, partition.py
examples/        split_learning_lenet_mnist.py
split_learning/  client, server and the channel between them
config.toml      training settings of split_learning
Dockerfile, docker-compose.yml   containers for split_learning
docker-compose.limits.yml        CPU, memory and bandwidth limits
data/            downloaded datasets (not in Git)
```

## Quick start with Docker

This needs only Docker with Compose. [docker-compose.yml](docker-compose.yml)
starts its own RabbitMQ, the server and the client:

```bash
git clone https://github.com/truongtruong373/distributed-computing-sandbox.git
cd distributed-computing-sandbox
docker compose up --build
```

The first build downloads PyTorch and takes a while; the client and server images
are about 1.5 GB each. MNIST is downloaded to `data/` if it is missing.

With `lr = 0.01`, `momentum = 0.9`, `batch_size = 64`, `steps = 50` and
`cut = 3`, the run ends with:

```
server-1  | server done: 50 steps, last loss 0.4022902250
client-1  | client done: 50 steps, test loss 0.7241, test accuracy 75.59%
```

50 steps are only 3,200 training images; one epoch is 938 steps.

The client and the server exit when the run is finished. Stop RabbitMQ with
`Ctrl+C`. To run again, use `docker compose up`; to remove the containers, use
`docker compose down`.

## Settings

The training settings are in [config.toml](config.toml):

| Setting | Meaning |
|---|---|
| `lr` | learning rate of the client and the server |
| `momentum` | SGD momentum of the client and the server |
| `batch_size` | images in one training step; keep it under 800 |
| `steps` | number of training steps, at most one epoch |
| `cut` | last layer of the client, 1 to 11; the server has the layers after it |

The client and the server must use the same settings. To keep several sets of
settings, copy the file and name the one to use in `CONFIG_FILE`:

```bash
CONFIG_FILE=other.toml docker compose up
```

In Docker the settings file is mounted into the containers, so changing it needs
no rebuild. After changing the code, run `docker compose up --build`. If you run
Docker with `sudo`, write the variable after it:
`sudo CONFIG_FILE=other.toml docker compose up`.

## Limiting CPU and bandwidth

[docker-compose.limits.yml](docker-compose.limits.yml) gives the client and the
server their own CPU, memory and bandwidth limits, to stand for devices and
links of different strength:

```bash
docker compose -f docker-compose.yml -f docker-compose.limits.yml up --build
```

Set the limits of each side in that file; changing them needs no rebuild:

| In the file | Limits |
|---|---|
| `cpus` | CPU cores the container may use, for example `0.5` |
| `OMP_NUM_THREADS` | threads of PyTorch: `cpus` rounded up |
| `mem_limit` | memory |
| `rate` | speed of what the container sends: uplink on the client, downlink on the server |
| `delay` | extra latency, for example `delay 10ms` after the rate |

Docker sets the CPU and memory limits, `tc netem` inside the containers the
bandwidth, so this works on a Linux kernel with the `sch_netem` module. RabbitMQ
is not limited.

The client prints the time and the size of the messages of training and testing,
to compare runs. With `cut = 3` and batches of 64, one training step sends about
0.3 MB in each direction.

## Setup without Docker

Python 3.11 or newer with PyTorch, torchvision, NumPy and pika (the RabbitMQ client):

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

## Split learning over RabbitMQ without Docker

This needs a running RabbitMQ. Set the address of your broker, here with the
default login of a new installation, and start the two in separate terminals, in
either order:

```bash
export RABBITMQ_URL=amqp://guest:guest@localhost:5672/%2F    # in both terminals
python -m split_learning.server
python -m split_learning.client
```

Instead of setting `RABBITMQ_URL`, you can edit the login and address in
[config.py](split_learning/config.py). `--steps` of the client overrides `steps`
of the settings file. One client and one server can use a pair of queues at a
time; pass another `--name` to both for a second pair.

## How it works

The client has the data and the layers up to the cut; the server has the other
layers. Only the output of the cut layer, the labels and the gradients pass
through RabbitMQ, not the images.

```
                client                              server
training,       forward through its layers
every step        --- forward: smashed, labels -->  forward, loss, update
                  <-- gradient: grad -------------
                backward, update

testing,        forward through its layers
every batch       --- test: smashed, labels ----->  forward, no update
                  <-- score: loss, correct -------

                prints test loss and accuracy
                  --- stop ------------------------>  exits
```

The messages are described in [the channel module](split_learning/channel.py).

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
