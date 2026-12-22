"""RabbitMQ mailboxes of the split learning server and its two clients.

Each process has an inbox, the queue <name>.<role> with role server, head or
tail, and can send to the inbox of the others. A mailbox has send(to, msg),
recv(), purge() and close(). A message is a dict of tensors, numbers and
strings, sent as bytes. recv() raises TimeoutError if nothing arrives in time.

The login and address of the broker are set in config.py.

Messages, all but register with the id of the run in "run":

    head, tail -> server   register   role, client
                           update     role, round, weights, and from head
                                      seconds, sent, received; from tail loss
    server -> head, tail   config     role, client, round, train, weights
                           stop
    head -> tail           forward    step, smashed, labels
                           end
    tail -> head           gradient   step, grad

"client" is a random id that each client picks when it starts, "train" the
settings of config.toml, and "weights" the state_dict of the client's part:
the weights to start the round from in config, the trained ones in update.

A run: both clients register; then, for every round, the server sends config,
head and tail train until head sends end, and both send update; at last the
server sends stop.
"""

import io
import time
import uuid

import pika
import torch

from split_learning.config import RABBITMQ_URL

ROLES = ("server", "head", "tail")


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
    """Registers a client with the server and returns the config it sends back.

    The client first empties its inbox: nobody sends it anything before it has
    registered. It repeats register every <retry> seconds, because the server
    drops what arrived before it started. Raises TimeoutError if no config
    comes within <timeout> seconds.
    """
    client = uuid.uuid4().hex
    mailbox.purge()
    deadline = time.monotonic() + timeout
    while True:
        mailbox.send("server", {"type": "register", "role": role, "client": client})
        try:
            msg = mailbox.recv(timeout=retry)
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise TimeoutError("no config from the server") from None
            continue
        if msg["type"] == "config" and msg["client"] == client:
            return msg


def wait_for_server(mailbox, run):
    """Returns the next message of the server in this run: config or stop."""
    msg = mailbox.recv()
    while msg.get("run") != run or msg["type"] not in ("config", "stop"):
        msg = mailbox.recv()
    return msg
