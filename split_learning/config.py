"""Settings of the split learning client and server."""

import os
from urllib.parse import quote

# RabbitMQ login and address
RABBITMQ_USER = "truongtd"
RABBITMQ_PASSWORD = "truongtd"
RABBITMQ_HOST = "localhost"
RABBITMQ_PORT = 5672

# The environment variable RABBITMQ_URL, if set, replaces the four values above
RABBITMQ_URL = os.getenv("RABBITMQ_URL") or (
    f"amqp://{quote(RABBITMQ_USER, safe='')}:{quote(RABBITMQ_PASSWORD, safe='')}"
    f"@{RABBITMQ_HOST}:{RABBITMQ_PORT}/%2F")

# The client and the server must agree on these

CUT = 3     # last layer of the client; the server has the layers after it
LR = 0.01   # learning rate of both parts
