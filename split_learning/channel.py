"""The RabbitMQ channel between a split learning client and server.

A channel is one side of the link and has send(msg), recv() and close().
A message is a dict of tensors, numbers and strings, sent as bytes. recv() raises
TimeoutError if nothing arrives in time.

The login and address of the broker are set in config.py.

Messages, all with the id of the run in "run":

    client -> server   start
                       forward    step, smashed, labels
                       test       step, smashed, labels
                       stop
    server -> client   gradient   step, grad
                       score      step, loss, correct
"""

import io

import pika
import torch

from split_learning.config import RABBITMQ_URL


def pack(msg):
    buffer = io.BytesIO()
    torch.save(msg, buffer)
    return buffer.getvalue()


def unpack(data):
    return torch.load(io.BytesIO(data), weights_only=True)


class RabbitChannel:
    """One side of the link. Every process needs its own."""

    def __init__(self, send_queue, recv_queue, timeout):
        parameters = pika.URLParameters(RABBITMQ_URL)
        parameters.heartbeat = 600  # a long computation must not drop the connection
        self.connection = pika.BlockingConnection(parameters)
        self.channel = self.connection.channel()
        self.send_queue = send_queue
        self.recv_queue = recv_queue
        # size of the messages, without the overhead of AMQP and the network
        self.bytes_sent, self.bytes_received = 0, 0
        for name in (send_queue, recv_queue):
            self.channel.queue_declare(name, durable=True)
        self.channel.confirm_delivery()
        self.channel.basic_qos(prefetch_count=1)
        self.messages = self.channel.consume(recv_queue, inactivity_timeout=timeout)

    def send(self, msg):
        body = pack(msg)
        self.channel.basic_publish("", self.send_queue, body, mandatory=True)
        self.bytes_sent += len(body)

    def recv(self):
        method, _, body = next(self.messages)
        if method is None:
            raise TimeoutError("no message from the other side")
        self.channel.basic_ack(method.delivery_tag)
        self.bytes_received += len(body)
        return unpack(body)

    def purge(self):
        """Drops what an earlier run left in both queues.

        Only the client may call this, before its first message: the server
        never speaks first, so nothing of the current run can be lost.
        """
        for name in (self.send_queue, self.recv_queue):
            self.channel.queue_purge(name)

    def close(self):
        self.channel.cancel()
        self.connection.close()


def rabbit_client(name, timeout=60):
    return RabbitChannel(f"{name}.uplink", f"{name}.downlink", timeout)


def rabbit_server(name, timeout=300):
    """The long timeout lets the server wait for the client to be started."""
    return RabbitChannel(f"{name}.downlink", f"{name}.uplink", timeout)
