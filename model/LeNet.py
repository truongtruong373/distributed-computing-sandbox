"""LeNet-5 for MNIST (28x28 grayscale images) in PyTorch, splittable between client and server."""

import torch
from torch import nn


def init_weights(model):
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            nn.init.zeros_(module.bias)


class LeNet_MNIST(nn.Module):
    """LeNet-5 for 28x28 images, split into layer1 ... layer12.

    This is the common modern form of LeNet-5: ReLU and max pooling instead of
    the tanh and average pooling of the original paper.

    Only the layers in (start_layer, end_layer] are created: start_layer is
    excluded, end_layer is included. For split learning with a cut after
    layer k, the client is LeNet_MNIST(0, k) and the server is
    LeNet_MNIST(k, 12). Layer names are the same in every part, so the
    state_dicts of the parts add up to the state_dict of the full model.
    """

    def __init__(self, start_layer=0, end_layer=12, num_classes=10, in_channels=1):
        super().__init__()
        assert 0 <= start_layer < end_layer <= 12, (start_layer, end_layer)
        self.start_layer = start_layer
        self.end_layer = end_layer

        # Convolution block 1: 28x28 -> 14x14 (padding=2 makes up for MNIST being 28x28, not 32x32)
        if start_layer < 1 <= end_layer:
            self.layer1 = nn.Conv2d(in_channels, 6, kernel_size=5, stride=1, padding=2)
        if start_layer < 2 <= end_layer:
            self.layer2 = nn.ReLU()
        if start_layer < 3 <= end_layer:
            self.layer3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Convolution block 2: 14x14 -> 5x5
        if start_layer < 4 <= end_layer:
            self.layer4 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        if start_layer < 5 <= end_layer:
            self.layer5 = nn.ReLU()
        if start_layer < 6 <= end_layer:
            self.layer6 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classifier
        if start_layer < 7 <= end_layer:
            self.layer7 = nn.Flatten(1, -1)
        if start_layer < 8 <= end_layer:
            self.layer8 = nn.Linear(16 * 5 * 5, 120)
        if start_layer < 9 <= end_layer:
            self.layer9 = nn.ReLU()
        if start_layer < 10 <= end_layer:
            self.layer10 = nn.Linear(120, 84)
        if start_layer < 11 <= end_layer:
            self.layer11 = nn.ReLU()
        if start_layer < 12 <= end_layer:
            self.layer12 = nn.Linear(84, num_classes)

        init_weights(self)

    def forward(self, x):
        if self.start_layer < 1 <= self.end_layer:
            x = self.layer1(x)
        if self.start_layer < 2 <= self.end_layer:
            x = self.layer2(x)
        if self.start_layer < 3 <= self.end_layer:
            x = self.layer3(x)

        if self.start_layer < 4 <= self.end_layer:
            x = self.layer4(x)
        if self.start_layer < 5 <= self.end_layer:
            x = self.layer5(x)
        if self.start_layer < 6 <= self.end_layer:
            x = self.layer6(x)

        if self.start_layer < 7 <= self.end_layer:
            x = self.layer7(x)
        if self.start_layer < 8 <= self.end_layer:
            x = self.layer8(x)
        if self.start_layer < 9 <= self.end_layer:
            x = self.layer9(x)
        if self.start_layer < 10 <= self.end_layer:
            x = self.layer10(x)
        if self.start_layer < 11 <= self.end_layer:
            x = self.layer11(x)
        if self.start_layer < 12 <= self.end_layer:
            x = self.layer12(x)

        return x


if __name__ == "__main__":
    cut = 3  # the client keeps the first convolution block
    client = LeNet_MNIST(end_layer=cut)
    server = LeNet_MNIST(start_layer=cut)

    smashed = client(torch.randn(2, 1, 28, 28))
    output = server(smashed)

    for name, part, result in (("Client", client, smashed), ("Server", server, output)):
        count = sum(p.numel() for p in part.parameters())
        print(f"{name}: output {tuple(result.shape)}, {count:,} parameters")
