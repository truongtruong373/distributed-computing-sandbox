"""RabbitMQ mailboxes of the coordinator, the split learning server and its clients.

Each process has an inbox, the queue <name>.<address>, and can send to the
inbox of any other whose address it knows. The addresses are "coordinator",
"server" and, for every client, "client.<random id>". The inbox of a client is
deleted when the client ends or loses its connection.

A mailbox has send(to, msg), recv(), alive(address), purge() and close(). A
message is a dict of tensors, numbers and strings, sent as bytes. recv() raises
TimeoutError if nothing arrives in time.

The login and address of the broker are set in config.py.

Messages, all but register with the id of the run in "run":

    server, client -> coordinator   register   role, id, address
                                    update     role, round, weights, and from
                                               the server losses; from a
                                               client seconds, sent, received
    coordinator -> server, client   config     id, train, and for a client
                                               number, indices
                                    weights    round, weights
                                    stop       error, if the run has failed
    coordinator -> server           collect    round
    client -> server                forward    client, step, smashed, labels
    server -> client                gradient   step, grad

"id" is a random id that the server and the clients pick when they start,
"number" the place of a client in the order of training, from 1, "indices" the
training images of its share, "client" its address, "train" the settings of
config.toml, and "weights" the state_dict of the part of the model that the
process trains.

A run: the server and all clients register and get config. Then, for every
round, the coordinator sends weights to the server and to client 1. For a
client this means that it is its turn: for every step it sends forward and gets
gradient, and at the end it sends update. The coordinator sends the weights in
it to the next client. After the last client, the coordinator sends collect to
the server, which answers with update. After the last round the coordinator
sends stop to all.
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
        self.name = name
        self.id = uuid.uuid4().hex
        self.address = f"client.{self.id}" if role == "client" else role
        self.inbox = self.queue(self.address)
        self.timeout = timeout
        # size of the messages, without the overhead of AMQP and the network
        self.bytes_sent, self.bytes_received = 0, 0
        for address in ("coordinator", "server"):
            self.channel.queue_declare(self.queue(address), durable=True)
        if role == "client":
            # exclusive: the broker deletes it when this connection ends
            self.channel.queue_declare(self.inbox, exclusive=True)
        self.channel.confirm_delivery()  # send() returns once the broker has the message
        self.channel.basic_qos(prefetch_count=1)
        # wakes up every second, so that recv() can wait for any time it is given
        self.messages = self.channel.consume(self.inbox, inactivity_timeout=1)

    def queue(self, address):
        return f"{self.name}.{address}"

    def send(self, to, msg):
        """Raises ConnectionError if the inbox does not exist: that client has ended."""
        body = pack(msg)
        try:
            self.channel.basic_publish("", self.queue(to), body, mandatory=True)
        except pika.exceptions.UnroutableError:
            raise ConnectionError(f"{to} has ended") from None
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

    def alive(self, address):
        """Whether the inbox exists. That of a client does as long as the client runs."""
        # on a channel of its own, because the broker closes it if the answer is
        # 404, no such queue, or 405, the queue of another connection
        channel = self.connection.channel()
        try:
            channel.queue_declare(self.queue(address), passive=True)
        except pika.exceptions.ChannelClosedByBroker as error:
            if error.reply_code not in (404, 405):
                raise
            return error.reply_code == 405
        channel.close()
        return True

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
    mailbox.purge()
    deadline = time.monotonic() + timeout
    while True:
        mailbox.send("coordinator", {"type": "register", "role": role, "id": mailbox.id,
                                     "address": mailbox.address})
        try:
            msg = mailbox.recv(timeout=retry)
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise TimeoutError("no config from the coordinator") from None
            continue
        if msg["type"] == "config" and msg["id"] == mailbox.id:
            return msg


def receive(mailbox, run, types, timeout=None):
    """Returns the next message of this run, which must be of one of the types.

    Repeated registers and leftovers of an earlier run are ignored, and do not
    make the wait longer than timeout. Raises RuntimeError if the coordinator
    says that the run has failed.
    """
    deadline = time.monotonic() + (mailbox.timeout if timeout is None else timeout)
    while True:
        msg = mailbox.recv(max(0, deadline - time.monotonic()))
        if msg["type"] != "register" and msg["run"] == run:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"no {' or '.join(types)} arrived")
    if msg["type"] == "stop" and "error" in msg:
        raise RuntimeError(f"the coordinator has stopped the run: {msg['error']}")
    if msg["type"] not in types:
        raise RuntimeError(f"got {msg['type']} instead of {' or '.join(types)}")
    return msg
