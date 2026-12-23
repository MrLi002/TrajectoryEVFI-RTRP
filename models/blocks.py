"""Convolution blocks retained from the CBMNet authors' implementation."""

from torch import nn


def conv1x1(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, 1, stride, bias=True)


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=True)


class ResBlock(nn.Module):
    def __init__(self, in_chs):
        super().__init__()
        self.main_branch = nn.Sequential(conv3x3(in_chs, in_chs), nn.ReLU(), conv3x3(in_chs, in_chs))

    def forward(self, x):
        return self.main_branch(x) + x


def conv_resblock_one(in_channels, out_channels, stride=1):
    return nn.Sequential(conv3x3(in_channels, out_channels, stride), nn.ReLU(), ResBlock(out_channels))


def conv_resblock_two(in_channels, out_channels, stride=1):
    return nn.Sequential(
        conv3x3(in_channels, out_channels, stride),
        nn.ReLU(),
        ResBlock(out_channels),
        ResBlock(out_channels),
    )


def conv3x3_leaky_relu(in_channels, out_channels, stride=1):
    return nn.Sequential(conv3x3(in_channels, out_channels, stride), nn.LeakyReLU(0.1))
