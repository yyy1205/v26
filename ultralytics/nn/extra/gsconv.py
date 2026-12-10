"""Experiment A: GSConv neck downsampling (Slim-neck by GSConv).

Reference: https://github.com/AlanLi1997/slim-neck-by-gsconv
Preserves the reference standard-conv/depthwise-5x5 branches and shuffle.
Uses the project's SiLU Conv instead of the reference YOLOv5 Mish Conv,
so the baseline activation remains unchanged. No VoVGSCSP is introduced.
"""
import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv


class GSConv(nn.Module):
    """Generate half the channels densely, then cheap features and shuffle."""

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        if c2 <= 0 or c2 % 2:
            raise ValueError('GSConv requires a positive even output channel count')
        half = c2 // 2
        self.cv1 = Conv(c1, half, k, s, g=g, act=act)
        self.cv2 = Conv(half, half, 5, 1, g=half, act=act)

    def forward(self, x):
        dense = self.cv1(x)
        features = torch.cat((dense, self.cv2(dense)), dim=1)
        b, c, h, w = features.shape
        # Official GSConv permutation (not the alternative GSConvns variant).
        shuffled = features.reshape(b * c // 2, 2, h * w).permute(1, 0, 2)
        shuffled = shuffled.reshape(2, b, c // 2, h, w)
        return torch.cat((shuffled[0], shuffled[1]), dim=1)
