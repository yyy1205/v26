"""Fast normalized fusion inspired by EfficientDet; YOLO P3-P5 adaptation."""
import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv

class WeightedFusion(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.align=nn.ModuleList(Conv(c,out,1,act=False) if c!=out else nn.Identity() for c in channels)
        self.weight=nn.Parameter(torch.ones(len(channels)))

    def forward(self,x):
        w=self.weight.relu()
        w=w/(w.sum()+1e-4)
        return sum(w[i]*align(v) for i,(align,v) in enumerate(zip(self.align,x)))
