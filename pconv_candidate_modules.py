"""FasterNet-style screening block: partial 3x3 + pointwise MLP + residual.

Design reference: https://github.com/JierunChen/FasterNet/blob/master/models/fasternet.py
Uses n_div=4, MLP ratio=2, ReLU, no drop path or layer scale.
"""
import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv


class PartialSpatialConv(nn.Module):
    def __init__(self,channels,n_div=4):
        super().__init__()
        self.active=channels//n_div
        self.passive=channels-self.active
        assert self.active>0
        self.conv=nn.Conv2d(self.active,self.active,3,padding=1,bias=False)

    def forward(self,x):
        active,passive=torch.split(x,[self.active,self.passive],dim=1)
        return torch.cat((self.conv(active),passive),dim=1)


class FasterInnerBlock(nn.Module):
    def __init__(self,channels,n_div=4,mlp_ratio=2):
        super().__init__()
        self.spatial=PartialSpatialConv(channels,n_div)
        hidden=int(channels*mlp_ratio)
        self.mlp=nn.Sequential(Conv(channels,hidden,1,act=nn.ReLU(inplace=True)),
                               nn.Conv2d(hidden,channels,1,bias=False))

    def forward(self,x):
        return x+self.mlp(self.spatial(x))
