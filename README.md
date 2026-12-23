# distributed-computing-sandbox

Simulate federated learning (FL), split learning (SL) and other distributed
computing schemes on a single machine, with each client and server running as a
Docker container.

**Work in progress.** So far there are the models, the data loading, a split
learning example that runs in a single process, and sequential split learning
over RabbitMQ with a coordinator, a server and any number of clients, which can
also run in Docker containers. Federated learning is not implemented yet.

## Current status

| Part | Status |
|---|---|
| Models: LeNet, VGG16, ResNet18, all splittable at any layer | done |
| Data: MNIST and CIFAR10 loaders, IID and non-IID partitioning | done |
| Sequential split learning with several clients (LeNet on MNIST) | done, single process |
| Sequential split learning over RabbitMQ: a coordinator, a server and several clients that take turns | done, LeNet on MNIST |
| Sharing out the training data between the clients, IID or non-IID | done |
| Rounds of training, with test accuracy and the training loss of every client in the log | done |
| Saving the trained model and going on from it in the next run | done |
| Coordinator, server and clients in Docker containers | done |
| CPU, memory and bandwidth limits, with training time | done |
| Federated learning | planned |

## Layout

```
model/           LeNet.py (MNIST), Vgg16.py and ResNet18.py (CIFAR10)
dataset/         Mnist.py, Cifar10.py, partition.py
examples/        split_learning_lenet_mnist.py
split_learning/  coordinator, server, client and the channel between them
config.toml      settings of split_learning: model, dataset and training
Dockerfile, docker-compose.yml   containers for split_learning
docker-compose.limits.yml        CPU, memory and bandwidth limits
data/            downloaded datasets (not in Git)
outputs/         trained models and logs of split_learning (not in Git)
```

## Quick start with Docker

This needs only Docker with Compose. [docker-compose.yml](docker-compose.yml)
starts its own RabbitMQ, the coordinator, the server and four clients:

```bash
git clone https://github.com/truongtruong373/distributed-computing-sandbox.git
cd distributed-computing-sandbox
docker compose up --build
```

The first build downloads PyTorch and takes a while; the three images share
the layer with PyTorch. MNIST is downloaded to `data/` if it is missing.

With [config.toml](config.toml) as it is (4 clients with non-IID data, 10
rounds of 50 steps for each client), a run from a new model gives:

```
coordinator-1  | ... round 1/10: train loss 0.9683, test loss 1.3049, test accuracy 68.13%, ...
coordinator-1  | ... round 5/10: train loss 0.1843, test loss 0.4149, test accuracy 86.67%, ...
coordinator-1  | ... round 10/10: train loss 0.1147, test loss 0.1597, test accuracy 94.96%, ...
coordinator-1  | ... end: saved LeNet_MNIST.pt
```

Your numbers can differ a little: they depend on the number of threads PyTorch
uses, which follows the CPU (here 6).

To change the number of clients, set `CLIENTS`:

```bash
CLIENTS=2 docker compose up --build
```

The next run goes on from the saved model, so its numbers are higher. To start
again from a new model, delete `outputs/LeNet_MNIST.pt` first (see
[Outputs](#outputs)).

The coordinator, the server and the clients exit when the run is finished. Stop
RabbitMQ with `Ctrl+C`. To run again, use `docker compose up`; to remove the
containers, use `docker compose down`. If you ran version 2.0.0 before, add
`--remove-orphans` once, to remove its `head` and `tail` containers.

## Settings

The settings are in [config.toml](config.toml). Only the coordinator reads them;
it sends them to the server and the clients.

| Setting | Meaning |
|---|---|
| `name`, `dataset` | the model and the dataset, written exactly as listed in the file; valid now: `LeNet` with `MNIST` |
| `lr` | learning rate of the server and the clients |
| `momentum` | SGD momentum of the server and the clients |
| `batch_size` | images in one training step; keep it under 800 |
| `clients` | number of clients; the coordinator waits until as many have registered. In Docker, `CLIENTS` replaces it |
| `partition` | how the training images are shared out: `iid` or `dirichlet` (non-IID) |
| `alpha` | only for `dirichlet`: the smaller, the more uneven the shares |
| `rounds` | rounds of training, one turn of every client in each; the coordinator tests after each round |
| `steps` | training steps of each client in one round |
| `cut` | last layer of the clients, 1 to 11; the server has the layers after it |

`--clients`, `--rounds` and `--steps` of the coordinator override the file. To
keep several sets of settings, copy the file and name the one to use in
`CONFIG_FILE`:

```bash
CONFIG_FILE=other.toml docker compose up
```

In Docker the settings file is mounted into the coordinator container, so changing
it needs no rebuild. After changing the code, run `docker compose up --build`.
If you run Docker with `sudo`, write the variable after it:
`sudo CONFIG_FILE=other.toml docker compose up`. The same goes for `CLIENTS`.

### IID and non-IID data

With `iid`, every client gets the same number of images, with about the same mix
of classes. With `dirichlet`, the clients have different numbers of images and
each has many of some classes and few of others. The log shows how many images
of each class every client has.

Test accuracy after each of 3 rounds, from a new model, with `lr = 0.01`,
`batch_size = 64`, `steps = 50` and `cut = 3`:

| Clients | Data | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| 1 | all | 75.59% | 90.47% | 92.01% |
| 2 | `iid` | 91.50% | 94.39% | 96.01% |
| 4 | `iid` | 93.90% | 96.32% | 96.45% |
| 2 | `dirichlet`, `alpha = 0.5` | 82.22% | 86.10% | 93.20% |
| 4 | `dirichlet`, `alpha = 0.5` | 77.22% | 92.08% | 87.16% |

More clients also means more training steps in a round, so compare rows with the
same number of clients. With non-IID data the accuracy can also fall from one
round to the next. When you compare settings, delete the `.pt` file before every
run.

## Outputs

The coordinator writes two files to `outputs/`, named after the model and the
dataset:

| File | Content |
|---|---|
| `LeNet_MNIST.pt` | the weights of the whole model, with the model, dataset and settings they were trained with, the test loss, the accuracy and the time they were saved |
| `LeNet_MNIST.log` | when a run starts, its settings and the images of every client; after every round, one line for the round and one for every client; one line when the run ends |

If the `.pt` file exists when a run starts, training goes on from its weights,
whatever `cut` is; otherwise it starts from a new model. The file is written
only after the last round: if a run stops earlier, the file stays as it was. To
start again from a new model, delete it.

The log is never overwritten, so it keeps every run:

```
2026-12-23 11:26:08 run 00bbfc0e start: new model, settings {'model': 'LeNet', ...}
2026-12-23 11:26:08 run 00bbfc0e client 1: 20819 images, per class [3716, 1686, 1134, ...]
...
2026-12-23 11:26:12 run 00bbfc0e round 1/10: train loss 0.9683, test loss 1.3049, test accuracy 68.13%, training 2.6 s (whole round 3.5 s), clients sent 30.5 MB, received 30.4 MB
2026-12-23 11:26:12 run 00bbfc0e round 1/10 client 1: train loss 1.5181, training 0.7 s
2026-12-23 11:26:12 run 00bbfc0e round 1/10 client 2: train loss 1.0688, training 0.6 s
...
2026-12-23 11:26:45 run 00bbfc0e end: saved LeNet_MNIST.pt
```

The train loss is the average of the round, or of the turn of one client. Each
client measures its own training time, and the line of the round has their sum;
the time of the whole round also counts sending the weights. If a client stops
during its turn, or the coordinator is stopped, the whole run stops and the log
gets a `failed` line. A log without the `end` line belongs to a run that stopped
before saving.

To use the trained model:

```python
import torch
from model.LeNet import LeNet_MNIST

saved = torch.load("outputs/LeNet_MNIST.pt", weights_only=True)
model = LeNet_MNIST()
model.load_state_dict(saved["weights"])
print(saved["accuracy"], saved["settings"])
```

**Files written by Docker belong to root**, because the containers run as root.
Delete them with `sudo rm outputs/LeNet_MNIST.pt`, or make them yours again:

```bash
sudo chown -R $USER outputs/
```

Do this also before running the coordinator without Docker after a run with Docker:
otherwise it cannot overwrite the files and fails after the last round.

## Limiting CPU and bandwidth

[docker-compose.limits.yml](docker-compose.limits.yml) gives the
coordinator, the server and each client their own CPU, memory and bandwidth
limits, to stand for devices and links of different strength:

```bash
docker compose -f docker-compose.yml -f docker-compose.limits.yml up --build
```

As set in the file, every client is a weak device (1 CPU), the server a strong
machine (4 CPUs) and the coordinator in between (2 CPUs), all with links of
50 Mbit/s. All clients have the same limits. Set them in that file; changing them
needs no rebuild:

| In the file | Limits |
|---|---|
| `cpus` | CPU cores the container may use, for example `0.5` |
| `OMP_NUM_THREADS` | threads of PyTorch: `cpus` rounded up |
| `mem_limit` | memory |
| `rate` | speed of what the container sends: the batches of a client, the gradients of the server, the weights of the coordinator |
| `delay` | extra latency, for example `delay 10ms` after the rate |

Docker sets the CPU and memory limits, `tc netem` inside the containers the
bandwidth, so this works on a Linux kernel with the `sch_netem` module. RabbitMQ
is not limited.

The limits also change the number of threads, and with it the numbers after a few
rounds: 4 clients with IID data, for example, ended at 96.99% with 4 threads
instead of 96.45%.

The log shows the training time of every client and the size of what the clients
sent and received, to compare runs. With `cut = 3` and batches of 64, one
training step sends about 0.3 MB in each direction between a client and the
server; the coordinator only sends and gets the weights, once for every turn.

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
default login of a new installation, and start the coordinator, the server and
as many clients as `clients` in config.toml says, in separate terminals and in
any order:

```bash
export RABBITMQ_URL=amqp://guest:guest@localhost:5672/%2F    # in all terminals
python -m split_learning.coordinator
python -m split_learning.server
python -m split_learning.client    # once for every client
```

To start four clients in one terminal:

```bash
for i in 1 2 3 4; do python -m split_learning.client & done; wait
```

Instead of setting `RABBITMQ_URL`, you can edit the login and address in
[config.py](split_learning/config.py). The queues are `sl.coordinator`,
`sl.server` and one `sl.client.<id>` for every client, which is deleted when the
client ends. Pass another `--name` to all processes to run a second set at the
same time. Two sets with the same model and dataset write to the same files in
`outputs/`.

## How it works

Every client has its share of the data and the layers up to the cut; the server
has the other layers and no data. Only one client trains at a time. When its turn
is over, its weights go through the coordinator to the next client, so one set of
weights passes through all clients and nothing is averaged. The coordinator does
no training: it reads the settings, shares out the data and the weights, and
tests the whole model once a round, after the last client.

Only the output of the cut layer (smashed), the labels and the gradients pass
between a client and the server, not the images. All messages go through
RabbitMQ.

```mermaid
flowchart LR
    C["<b>coordinator</b><br/>config.toml, test set<br/>joins and tests the model"]
    S["<b>server</b><br/>no data<br/>layers after cut"]
    K["<b>clients 1 to N</b>, one at a time<br/>each with its share of the data<br/>layers 1 to cut"]
    C <-->|"weights, once a round"| S
    C <-->|"weights, once a turn"| K
    K -->|"smashed, labels<br/>every step"| S
    S -->|"gradient<br/>every step"| K
```

A run, with the names of the messages:

```mermaid
sequenceDiagram
    participant C as coordinator
    participant S as server
    participant K as client i

    Note over C: reads model, dataset and settings from config.toml<br/>loads outputs/#lt;model#gt;_#lt;dataset#gt;.pt or builds a new model<br/>cuts it at cut, shares out the training images
    S->>C: register
    K->>C: register, every client
    C->>S: config, settings
    C->>K: config, settings, number and indices of its images
    loop every round
        C->>S: weights of the server's part
        loop every client, 1 to N
            C->>K: weights, it is its turn
            loop every step
                Note over K: forward through its layers
                K->>S: forward, smashed and labels
                Note over S: forward, loss, backward, update
                S->>K: gradient
                Note over K: backward, update
            end
            K->>C: update, weights, time and bytes sent
        end
        C->>S: collect
        S->>C: update, weights and the loss of every step
        Note over C: joins the parts, tests on the test set<br/>writes to the log
    end
    C->>S: stop
    C->>K: stop, every client
    Note over C: saves outputs/#lt;model#gt;_#lt;dataset#gt;.pt
```

The clients are numbered in the order in which they register, and train in that
order in every round. The number decides the share of the data, not the machine,
so the result does not depend on which client registers first. The coordinator
sends every client the list of its images; the clients read the images from their
own copy of the dataset. The model is saved only after the last round.

In its turn, a client takes the next `steps × batch_size` images of its share,
shuffled with a fixed seed, and goes back to the first image of the share after
the last one. The server and every client keep their optimizer, with its
momentum, from round to round; only the weights are passed on. A new run starts
again from the first image.

Each process has its own queue. The server and the clients repeat their
registration every 5 seconds until the coordinator answers, so all can start in
any order. The messages are described in [the channel module](split_learning/channel.py).

## Using the parts

Each model takes `start_layer` and `end_layer` and builds only the layers in
between (`start_layer` excluded, `end_layer` included):

```python
from model.LeNet import LeNet_MNIST

head = LeNet_MNIST(end_layer=3)    # layer1 ... layer3
tail = LeNet_MNIST(start_layer=3)  # layer4 ... layer12
output = tail(head(images))
```

The layers have the same names in the parts and in the whole model, so the
state_dicts of the two parts together are the state_dict of the whole model.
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
