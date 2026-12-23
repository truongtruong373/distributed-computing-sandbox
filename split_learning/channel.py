"""RabbitMQ mailboxes of the coordinator, the split learning server and its client.

Each process has an inbox, the queue <name>.<role> with role coordinator,
server or client, and can send to the inbox of the others. A mailbox has
send(to, msg), recv(), purge() and close(). A message is a dict of tensors,
numbers and strings, sent as bytes. recv() raises TimeoutError if nothing
arrives in time.

The login and address of the broker are set in config.py.

Messages, all but register with the id of the run in "run":

    server, client -> coordinator   register   role, id
                                    update     role, round, weights, and from
                                               the server losses; from the
                                               client seconds, sent, received
    coordinator -> server, client   config     id, train
                                    weights    round, weights
                                    stop
    coordinator -> server           collect    round
    client -> server                forward    step, smashed, labels
    server -> client                gradient   step, grad

"id" is a random id that the server and the client pick when they start,
"train" the settings of config.toml, and "weights" the state_dict of the part
of the model that the process trains.

A run: the server and the client register and get config. Then, for every
round, the coordinator sends weights to the server and to the client. For the
client this means that it is its turn: for every step it sends forward and gets
gradient, and at the end it sends update. The coordinator then sends collect to
the server, which answers with update. After the last round the coordinator
sends stop.
"""

import io
import time
import uuid

import pika
import torch

from split_learning.config import RABBITMQ_URL

ROLES = ("coordinator", "server", "client")


def pack(msg):
    buffer = io.BytesIO()
    torch.save(msg, buffer)
    return buffer.getvalue()


def unpack(data):
    return torch.load(io.BytesIO(data), weights_only=True)


class RabbitMailbox:
    """The inbox of one process, and its way to the others. Every process needs its own.

    timeout is how long recv() waits by default, in seconds.
    """

    def __init__(self, name, role, timeout=300):
        assert role in ROLES, role
        parameters = pika.URLParameters(RABBITMQ_URL)
        parameters.heartbeat = 600  # a long computation must not drop the connection
        self.connection = pika.BlockingConnection(parameters)
        self.channel = self.connection.channel()
        self.queues = {other: f"{name}.{other}" for other in ROLES}
        self.inbox = self.queues[role]
        self.timeout = timeout
        # size of the messages, without the overhead of AMQP and the network
        self.bytes_sent, self.bytes_received = 0, 0
        for queue in self.queues.values():
            self.channel.queue_declare(queue, durable=True)
        self.channel.confirm_delivery()  # send() returns once the broker has the message
        self.channel.basic_qos(prefetch_count=1)
        # wakes up every second, so that recv() can wait for any time it is given
        self.messages = self.channel.consume(self.inbox, inactivity_timeout=1)

    def send(self, to, msg):
        body = pack(msg)
        self.channel.basic_publish("", self.queues[to], body, mandatory=True)
        self.bytes_sent += len(body)

    def recv(self, timeout=None):
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        method, _, body = next(self.messages)
        while method is None:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"nothing arrived in {self.inbox}")
            method, _, body = next(self.messages)
        self.channel.basic_ack(method.delivery_tag)
        self.bytes_received += len(body)
        return unpack(body)

    def purge(self):
        """Drops what an earlier run left in the inbox."""
        self.channel.queue_purge(self.inbox)

    def close(self):
        self.channel.cancel()
        self.connection.close()


def register(mailbox, role, retry=5, timeout=300):
    """Registers the process with the coordinator and returns the config it sends back.

    It first empties its inbox: nobody sends it anything before it has
    registered. It repeats register every <retry> seconds, because the
    coordinator drops what arrived before it started. Raises TimeoutError if no
    config comes within <timeout> seconds.
    """
    id_ = uuid.uuid4().hex
    mailbox.purge()
    deadline = time.monotonic() + timeout
    while True:
        mailbox.send("coordinator", {"type": "register", "role": role, "id": id_})
        try:
            msg = mailbox.recv(timeout=retry)
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise TimeoutError("no config from the coordinator") from None
            continue
        if msg["type"] == "config" and msg["id"] == id_:
            return msg


def receive(mailbox, run, types, timeout=None):
    """Returns the next message of this run, which must be of one of the types.

    Repeated registers and leftovers of an earlier run are ignored.
    """
    msg = mailbox.recv(timeout)
    while msg["type"] == "register" or msg["run"] != run:
        msg = mailbox.recv(timeout)
    if msg["type"] not in types:
        raise RuntimeError(f"got {msg['type']} instead of {' or '.join(types)}")
    return msg
