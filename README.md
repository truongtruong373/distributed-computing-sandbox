# distributed-computing-sandbox

Simulate federated learning (FL), split learning (SL) and other distributed
computing schemes on a single machine, with each client and server running as a
Docker container.

**Work in progress.** So far there are the models, the data loading, a split
learning example that runs in a single process, and split learning over
RabbitMQ with a server and two clients, which can also run in Docker
containers. Federated learning is not implemented yet.

## Current status

| Part | Status |
|---|---|
| Models: LeNet, VGG16, ResNet18, all splittable at any layer | done |
| Data: MNIST and CIFAR10 loaders, IID and non-IID partitioning | done |
| Sequential split learning with several clients (LeNet on MNIST) | done, single process |
| Split learning over RabbitMQ: a server and two clients, each client with a part of the model | done, LeNet on MNIST |
| Rounds of training, with test accuracy and a log line after each round | done |
| Saving the trained model and going on from it in the next run | done |
| Server and clients in Docker containers | done |
| CPU, memory and bandwidth limits, with training time | done |
| Several pairs of clients, federated learning | planned |

## Layout

```
model/           LeNet.py (MNIST), Vgg16.py and ResNet18.py (CIFAR10)
dataset/         Mnist.py, Cifar10.py, partition.py
examples/        split_learning_lenet_mnist.py
split_learning/  server, client head, client tail and the channel between them
config.toml      settings of split_learning: model, dataset and training
Dockerfile, docker-compose.yml   containers for split_learning
docker-compose.limits.yml        CPU, memory and bandwidth limits
data/            downloaded datasets (not in Git)
outputs/         trained models and logs of split_learning (not in Git)
```

## Quick start with Docker

This needs only Docker with Compose. [docker-compose.yml](docker-compose.yml)
starts its own RabbitMQ, the server and the two clients:

```bash
git clone https://github.com/truongtruong373/distributed-computing-sandbox.git
cd distributed-computing-sandbox
docker compose up --build
```

The first build downloads PyTorch and takes a while; the three images share
the layer with PyTorch. MNIST is downloaded to `data/` if it is missing.

With [config.toml](config.toml) as it is (3 rounds of 50 steps), a run from a
new model ends with:

```
server-1  | ... round 1/3: train loss 1.5184, test loss 0.7241, test accuracy 75.59%, ...
server-1  | ... round 2/3: train loss 0.3581, test loss 0.3153, test accuracy 90.47%, ...
server-1  | ... round 3/3: train loss 0.2712, test loss 0.2410, test accuracy 92.01%, ...
server-1  | ... end: saved LeNet_MNIST.pt
tail-1    | tail done: 150 steps, last loss 0.3632633686
head-1    | head done: 3 rounds
```

A round of 50 steps uses 3,200 training images; one epoch is 938 steps.

The next run goes on from the saved model, so its numbers are higher. To start
again from a new model, delete `outputs/LeNet_MNIST.pt` first (see
[Outputs](#outputs)).

The server and the clients exit when the run is finished. Stop RabbitMQ with
`Ctrl+C`. To run again, use `docker compose up`; to remove the containers, use
`docker compose down`.

## Settings

The settings are in [config.toml](config.toml). Only the server reads them; it
sends them to the clients.

| Setting | Meaning |
|---|---|
| `name`, `dataset` | the model and the dataset, written exactly as listed in the file; valid now: `LeNet` with `MNIST` |
| `lr` | learning rate of both clients |
| `momentum` | SGD momentum of both clients |
| `batch_size` | images in one training step; keep it under 800 |
| `rounds` | rounds of training; the server tests after each round |
| `steps` | training steps in one round |
| `cut` | last layer of client head, 1 to 11; client tail has the layers after it |

`--rounds` and `--steps` of the server override the file. To keep several sets
of settings, copy the file and name the one to use in `CONFIG_FILE`:

```bash
CONFIG_FILE=other.toml docker compose up
```

In Docker the settings file is mounted into the server container, so changing
it needs no rebuild. After changing the code, run `docker compose up --build`.
If you run Docker with `sudo`, write the variable after it:
`sudo CONFIG_FILE=other.toml docker compose up`.

## Outputs

The server writes two files to `outputs/`, named after the model and the
dataset:

| File | Content |
|---|---|
| `LeNet_MNIST.pt` | the weights of the whole model, with the model, dataset and settings they were trained with, the test loss, the accuracy and the time they were saved |
| `LeNet_MNIST.log` | one line when a run starts, one after every round and one when the run ends |

If the `.pt` file exists when a run starts, training goes on from its weights,
whatever `cut` is; otherwise it starts from a new model. The file is written
only after the last round: if a run stops earlier, the file stays as it was. To
start again from a new model, delete it.

The log is never overwritten, so it keeps every run:

```
2026-12-22 10:10:03 run 062dba70 start: new model, settings {'model': 'LeNet', ...}
2026-12-22 10:10:06 run 062dba70 round 1/3: train loss 1.5184, test loss 0.7241, test accuracy 75.59%, training 0.9 s (server 1.7 s), head sent 15.2 MB, received 15.1 MB
...
2026-12-22 10:10:10 run 062dba70 end: saved LeNet_MNIST.pt
```

The train loss is the average of the round. The training time is measured by
client head; the time of the server also counts sending the weights. A log
without the `end` line belongs to a run that stopped before saving.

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

Do this also before running the server without Docker after a run with Docker:
otherwise it cannot overwrite the files and fails after the last round.

## Limiting CPU and bandwidth

[docker-compose.limits.yml](docker-compose.limits.yml) gives the server and
each client their own CPU, memory and bandwidth limits, to stand for devices
and links of different strength:

```bash
docker compose -f docker-compose.yml -f docker-compose.limits.yml up --build
```

As set in the file, client head is a weak device (1 CPU), client tail a strong
machine (4 CPUs) and the server in between (2 CPUs), all with links of 50 Mbit/s.
Set the limits of each container in that file; changing them needs no rebuild:

| In the file | Limits |
|---|---|
| `cpus` | CPU cores the container may use, for example `0.5` |
| `OMP_NUM_THREADS` | threads of PyTorch: `cpus` rounded up |
| `mem_limit` | memory |
| `rate` | speed of what the container sends: the batches of head, the gradients of tail, the weights of the server |
| `delay` | extra latency, for example `delay 10ms` after the rate |

Docker sets the CPU and memory limits, `tc netem` inside the containers the
bandwidth, so this works on a Linux kernel with the `sch_netem` module. RabbitMQ
is not limited.

The log shows the training time of every round and the size of what client
head sent and received, to compare runs. With `cut = 3` and batches of 64, one
training step sends about 0.3 MB in each direction between head and tail; the
server only sends and gets the weights once a round.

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
default login of a new installation, and start the three in separate terminals,
in any order:

```bash
export RABBITMQ_URL=amqp://guest:guest@localhost:5672/%2F    # in all three terminals
python -m split_learning.server
python -m split_learning.client_tail
python -m split_learning.client_head
```

Instead of setting `RABBITMQ_URL`, you can edit the login and address in
[config.py](split_learning/config.py). A server and its two clients use the
queues `sl.server`, `sl.head` and `sl.tail`; pass another `--name` to all three
to run a second set at the same time. Two sets with the same model and dataset
write to the same files in `outputs/`.

## How it works

Client head has the data and the layers up to the cut; client tail has the
other layers. Only the output of the cut layer, the labels and the gradients
pass between them, not the images. The server has no part of the model to
train: it reads the settings, hands out the weights and tests the whole model.
All messages go through RabbitMQ.

```mermaid
flowchart LR
    S["<b>server</b><br/>config.toml, test set<br/>joins and tests the model"]
    H["<b>client head</b><br/>training data<br/>layers 1 to cut"]
    T["<b>client tail</b><br/>no data<br/>layers after cut"]
    S <-->|"weights, once a round"| H
    S <-->|"weights, once a round"| T
    H -->|"smashed, labels<br/>every step"| T
    T -->|"gradient<br/>every step"| H
```

A run, with the names of the messages:

```mermaid
sequenceDiagram
    participant S as server
    participant H as client head
    participant T as client tail

    Note over S: reads model, dataset and settings from config.toml<br/>loads outputs/#lt;model#gt;_#lt;dataset#gt;.pt or builds a new model<br/>cuts it at cut
    H->>S: register
    T->>S: register
    loop every round
        S->>T: config, settings and weights of tail
        S->>H: config, settings and weights of head
        loop every step
            Note over H: forward through its layers
            H->>T: forward, smashed and labels
            Note over T: forward, loss, backward, update
            T->>H: gradient
            Note over H: backward, update
        end
        H->>T: end, the round is over
        H->>S: update, weights, time and bytes sent
        T->>S: update, weights and train loss
        Note over S: joins the parts, tests on the test set<br/>writes a line to the log
    end
    S->>H: stop
    S->>T: stop
    Note over S: saves outputs/#lt;model#gt;_#lt;dataset#gt;.pt
```

The server sends config to tail first, because head starts sending to tail as
soon as it has its own. The model is saved only after the last round.

Each round, head takes the next `steps × batch_size` training images, shuffled
with a fixed seed, and goes back to the first image after the last one. Each
client keeps its optimizer, with its momentum, from round to round. A new run
starts again from the first image.

Each process has its own queue. The clients repeat their registration every 5
seconds until the server answers, so the three can start in any order. The
messages are described in [the channel module](split_learning/channel.py).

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
