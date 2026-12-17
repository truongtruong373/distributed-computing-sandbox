"""ResNet18 for CIFAR10 (32x32 images) in PyTorch, splittable between client and server."""

import torch
from torch import nn

# Normalization layers for ResNet18_CIFAR10, each built from a number of channels.
NORM_LAYERS = {
    "batch": nn.BatchNorm2d,
    "group": lambda channels: nn.GroupNorm(32, channels),
}


class ResidualAdd(nn.Module):
    """Adds the shortcut of a residual block to the output of its main branch.

    When the block changes the shape, the shortcut first goes through a 1x1
    convolution and a normalization layer (downsample).
    """

    def __init__(self, in_channels, out_channels, stride, norm_layer):
        super().__init__()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                norm_layer(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x, identity):
        return x + self.downsample(identity)


def init_weights(model):
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.01)
            nn.init.zeros_(module.bias)


class ResNet18_CIFAR10(nn.Module):
    """ResNet18 for 32x32 images, split into layer1 ... layer62.

    Only the layers in (start_layer, end_layer] are created: start_layer is
    excluded, end_layer is included. For split learning with a cut after
    layer k, the client is ResNet18_CIFAR10(0, k) and the server is
    ResNet18_CIFAR10(k, 62). Layer names are the same in every part, so the
    state_dicts of the parts add up to the state_dict of the full model.

    A cut inside a residual block (after its first layer, before its
    ResidualAdd) also needs the block's shortcut: forward then returns the
    tuple (x, identity), and the next part takes that tuple as its input.

    norm is "batch" (BatchNorm) or "group" (GroupNorm, no running statistics).
    """

    def __init__(self, start_layer=0, end_layer=62, num_classes=10,
                 in_channels=3, norm="batch"):
        super().__init__()
        assert 0 <= start_layer < end_layer <= 62, (start_layer, end_layer)
        norm_layer = NORM_LAYERS[norm]
        self.start_layer = start_layer
        self.end_layer = end_layer

        # Stem (no max pooling: the images are only 32x32)
        if start_layer < 1 <= end_layer:
            self.layer1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 2 <= end_layer:
            self.layer2 = norm_layer(64)
        if start_layer < 3 <= end_layer:
            self.layer3 = nn.ReLU()

        # Stage 1, block 1: layer4 ... layer10
        if start_layer < 4 <= end_layer:
            self.layer4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 5 <= end_layer:
            self.layer5 = norm_layer(64)
        if start_layer < 6 <= end_layer:
            self.layer6 = nn.ReLU()
        if start_layer < 7 <= end_layer:
            self.layer7 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 8 <= end_layer:
            self.layer8 = norm_layer(64)
        if start_layer < 9 <= end_layer:
            self.layer9 = ResidualAdd(64, 64, 1, norm_layer)
        if start_layer < 10 <= end_layer:
            self.layer10 = nn.ReLU()

        # Stage 1, block 2: layer11 ... layer17
        if start_layer < 11 <= end_layer:
            self.layer11 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 12 <= end_layer:
            self.layer12 = norm_layer(64)
        if start_layer < 13 <= end_layer:
            self.layer13 = nn.ReLU()
        if start_layer < 14 <= end_layer:
            self.layer14 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 15 <= end_layer:
            self.layer15 = norm_layer(64)
        if start_layer < 16 <= end_layer:
            self.layer16 = ResidualAdd(64, 64, 1, norm_layer)
        if start_layer < 17 <= end_layer:
            self.layer17 = nn.ReLU()

        # Stage 2, block 1: layer18 ... layer24
        if start_layer < 18 <= end_layer:
            self.layer18 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
        if start_layer < 19 <= end_layer:
            self.layer19 = norm_layer(128)
        if start_layer < 20 <= end_layer:
            self.layer20 = nn.ReLU()
        if start_layer < 21 <= end_layer:
            self.layer21 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 22 <= end_layer:
            self.layer22 = norm_layer(128)
        if start_layer < 23 <= end_layer:
            self.layer23 = ResidualAdd(64, 128, 2, norm_layer)
        if start_layer < 24 <= end_layer:
            self.layer24 = nn.ReLU()

        # Stage 2, block 2: layer25 ... layer31
        if start_layer < 25 <= end_layer:
            self.layer25 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 26 <= end_layer:
            self.layer26 = norm_layer(128)
        if start_layer < 27 <= end_layer:
            self.layer27 = nn.ReLU()
        if start_layer < 28 <= end_layer:
            self.layer28 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 29 <= end_layer:
            self.layer29 = norm_layer(128)
        if start_layer < 30 <= end_layer:
            self.layer30 = ResidualAdd(128, 128, 1, norm_layer)
        if start_layer < 31 <= end_layer:
            self.layer31 = nn.ReLU()

        # Stage 3, block 1: layer32 ... layer38
        if start_layer < 32 <= end_layer:
            self.layer32 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False)
        if start_layer < 33 <= end_layer:
            self.layer33 = norm_layer(256)
        if start_layer < 34 <= end_layer:
            self.layer34 = nn.ReLU()
        if start_layer < 35 <= end_layer:
            self.layer35 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 36 <= end_layer:
            self.layer36 = norm_layer(256)
        if start_layer < 37 <= end_layer:
            self.layer37 = ResidualAdd(128, 256, 2, norm_layer)
        if start_layer < 38 <= end_layer:
            self.layer38 = nn.ReLU()

        # Stage 3, block 2: layer39 ... layer45
        if start_layer < 39 <= end_layer:
            self.layer39 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 40 <= end_layer:
            self.layer40 = norm_layer(256)
        if start_layer < 41 <= end_layer:
            self.layer41 = nn.ReLU()
        if start_layer < 42 <= end_layer:
            self.layer42 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 43 <= end_layer:
            self.layer43 = norm_layer(256)
        if start_layer < 44 <= end_layer:
            self.layer44 = ResidualAdd(256, 256, 1, norm_layer)
        if start_layer < 45 <= end_layer:
            self.layer45 = nn.ReLU()

        # Stage 4, block 1: layer46 ... layer52
        if start_layer < 46 <= end_layer:
            self.layer46 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False)
        if start_layer < 47 <= end_layer:
            self.layer47 = norm_layer(512)
        if start_layer < 48 <= end_layer:
            self.layer48 = nn.ReLU()
        if start_layer < 49 <= end_layer:
            self.layer49 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 50 <= end_layer:
            self.layer50 = norm_layer(512)
        if start_layer < 51 <= end_layer:
            self.layer51 = ResidualAdd(256, 512, 2, norm_layer)
        if start_layer < 52 <= end_layer:
            self.layer52 = nn.ReLU()

        # Stage 4, block 2: layer53 ... layer59
        if start_layer < 53 <= end_layer:
            self.layer53 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 54 <= end_layer:
            self.layer54 = norm_layer(512)
        if start_layer < 55 <= end_layer:
            self.layer55 = nn.ReLU()
        if start_layer < 56 <= end_layer:
            self.layer56 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False)
        if start_layer < 57 <= end_layer:
            self.layer57 = norm_layer(512)
        if start_layer < 58 <= end_layer:
            self.layer58 = ResidualAdd(512, 512, 1, norm_layer)
        if start_layer < 59 <= end_layer:
            self.layer59 = nn.ReLU()

        # Classifier
        if start_layer < 60 <= end_layer:
            self.layer60 = nn.AdaptiveAvgPool2d(1)
        if start_layer < 61 <= end_layer:
            self.layer61 = nn.Flatten(1, -1)
        if start_layer < 62 <= end_layer:
            self.layer62 = nn.Linear(512, num_classes)

        init_weights(self)

    def forward(self, x):
        # identity is the shortcut of the residual block that is still open
        identity = None
        if isinstance(x, tuple):
            x, identity = x

        # Stem (no max pooling: the images are only 32x32)
        if self.start_layer < 1 <= self.end_layer:
            x = self.layer1(x)
        if self.start_layer < 2 <= self.end_layer:
            x = self.layer2(x)
        if self.start_layer < 3 <= self.end_layer:
            x = self.layer3(x)

        # Stage 1, block 1: layer4 ... layer10
        if self.start_layer < 4 <= self.end_layer:
            identity = x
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
            x = self.layer9(x, identity)
            identity = None
        if self.start_layer < 10 <= self.end_layer:
            x = self.layer10(x)

        # Stage 1, block 2: layer11 ... layer17
        if self.start_layer < 11 <= self.end_layer:
            identity = x
            x = self.layer11(x)
        if self.start_layer < 12 <= self.end_layer:
            x = self.layer12(x)
        if self.start_layer < 13 <= self.end_layer:
            x = self.layer13(x)
        if self.start_layer < 14 <= self.end_layer:
            x = self.layer14(x)
        if self.start_layer < 15 <= self.end_layer:
            x = self.layer15(x)
        if self.start_layer < 16 <= self.end_layer:
            x = self.layer16(x, identity)
            identity = None
        if self.start_layer < 17 <= self.end_layer:
            x = self.layer17(x)

        # Stage 2, block 1: layer18 ... layer24
        if self.start_layer < 18 <= self.end_layer:
            identity = x
            x = self.layer18(x)
        if self.start_layer < 19 <= self.end_layer:
            x = self.layer19(x)
        if self.start_layer < 20 <= self.end_layer:
            x = self.layer20(x)
        if self.start_layer < 21 <= self.end_layer:
            x = self.layer21(x)
        if self.start_layer < 22 <= self.end_layer:
            x = self.layer22(x)
        if self.start_layer < 23 <= self.end_layer:
            x = self.layer23(x, identity)
            identity = None
        if self.start_layer < 24 <= self.end_layer:
            x = self.layer24(x)

        # Stage 2, block 2: layer25 ... layer31
        if self.start_layer < 25 <= self.end_layer:
            identity = x
            x = self.layer25(x)
        if self.start_layer < 26 <= self.end_layer:
            x = self.layer26(x)
        if self.start_layer < 27 <= self.end_layer:
            x = self.layer27(x)
        if self.start_layer < 28 <= self.end_layer:
            x = self.layer28(x)
        if self.start_layer < 29 <= self.end_layer:
            x = self.layer29(x)
        if self.start_layer < 30 <= self.end_layer:
            x = self.layer30(x, identity)
            identity = None
        if self.start_layer < 31 <= self.end_layer:
            x = self.layer31(x)

        # Stage 3, block 1: layer32 ... layer38
        if self.start_layer < 32 <= self.end_layer:
            identity = x
            x = self.layer32(x)
        if self.start_layer < 33 <= self.end_layer:
            x = self.layer33(x)
        if self.start_layer < 34 <= self.end_layer:
            x = self.layer34(x)
        if self.start_layer < 35 <= self.end_layer:
            x = self.layer35(x)
        if self.start_layer < 36 <= self.end_layer:
            x = self.layer36(x)
        if self.start_layer < 37 <= self.end_layer:
            x = self.layer37(x, identity)
            identity = None
        if self.start_layer < 38 <= self.end_layer:
            x = self.layer38(x)

        # Stage 3, block 2: layer39 ... layer45
        if self.start_layer < 39 <= self.end_layer:
            identity = x
            x = self.layer39(x)
        if self.start_layer < 40 <= self.end_layer:
            x = self.layer40(x)
        if self.start_layer < 41 <= self.end_layer:
            x = self.layer41(x)
        if self.start_layer < 42 <= self.end_layer:
            x = self.layer42(x)
        if self.start_layer < 43 <= self.end_layer:
            x = self.layer43(x)
        if self.start_layer < 44 <= self.end_layer:
            x = self.layer44(x, identity)
            identity = None
        if self.start_layer < 45 <= self.end_layer:
            x = self.layer45(x)

        # Stage 4, block 1: layer46 ... layer52
        if self.start_layer < 46 <= self.end_layer:
            identity = x
            x = self.layer46(x)
        if self.start_layer < 47 <= self.end_layer:
            x = self.layer47(x)
        if self.start_layer < 48 <= self.end_layer:
            x = self.layer48(x)
        if self.start_layer < 49 <= self.end_layer:
            x = self.layer49(x)
        if self.start_layer < 50 <= self.end_layer:
            x = self.layer50(x)
        if self.start_layer < 51 <= self.end_layer:
            x = self.layer51(x, identity)
            identity = None
        if self.start_layer < 52 <= self.end_layer:
            x = self.layer52(x)

        # Stage 4, block 2: layer53 ... layer59
        if self.start_layer < 53 <= self.end_layer:
            identity = x
            x = self.layer53(x)
        if self.start_layer < 54 <= self.end_layer:
            x = self.layer54(x)
        if self.start_layer < 55 <= self.end_layer:
            x = self.layer55(x)
        if self.start_layer < 56 <= self.end_layer:
            x = self.layer56(x)
        if self.start_layer < 57 <= self.end_layer:
            x = self.layer57(x)
        if self.start_layer < 58 <= self.end_layer:
            x = self.layer58(x, identity)
            identity = None
        if self.start_layer < 59 <= self.end_layer:
            x = self.layer59(x)

        # Classifier
        if self.start_layer < 60 <= self.end_layer:
            x = self.layer60(x)
        if self.start_layer < 61 <= self.end_layer:
            x = self.layer61(x)
        if self.start_layer < 62 <= self.end_layer:
            x = self.layer62(x)

        return x if identity is None else (x, identity)


if __name__ == "__main__":
    # cut 3: after the stem; cut 6: inside the first residual block
    for cut in (3, 6):
        client = ResNet18_CIFAR10(end_layer=cut)
        server = ResNet18_CIFAR10(start_layer=cut)

        smashed = client(torch.randn(2, 3, 32, 32))
        output = server(smashed)

        print(f"Cut after layer{cut}")
        for name, part, result in (("Client", client, smashed), ("Server", server, output)):
            results = result if isinstance(result, tuple) else (result,)
            shapes = ", ".join(str(tuple(r.shape)) for r in results)
            count = sum(p.numel() for p in part.parameters())
            print(f"  {name}: output {shapes}, {count:,} parameters")
