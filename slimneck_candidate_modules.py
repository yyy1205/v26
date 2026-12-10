"""Slim-neck forward topology from upstream models_inPaper.py.

Adaptations: project SiLU Conv instead of Mish; omit upstream VoVGSCSP.res
because it is never called by forward. One GSBottleneck per VoVGSCSP, e=0.5.
Reference: https://github.com/AlanLi1997/slim-neck-by-gsconv/blob/master/models_inPaper.py
"""
import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv


class SlimGSConv(nn.Module):
    def __init__(self,c1,c2,k=1,s=1,act=True):
        super().__init__()
        assert c2%2==0
        c=c2//2
        self.cv1=Conv(c1,c,k,s,act=act)
        self.cv2=Conv(c,c,5,1,g=c,act=act)

    def forward(self,x):
        a=self.cv1(x)
        z=torch.cat((a,self.cv2(a)),1)
        b,c,h,w=z.shape
        return z.reshape(b,2,c//2,h,w).permute(0,2,1,3,4).reshape(b,c,h,w)


class GSBottleneck(nn.Module):
    def __init__(self,c1,c2):
        super().__init__()
        self.conv_lighting=nn.Sequential(SlimGSConv(c1,c2//2,1),SlimGSConv(c2//2,c2,3,act=False))
        self.shortcut=Conv(c1,c2,1,act=False)

    def forward(self,x):
        return self.conv_lighting(x)+self.shortcut(x)


class VoVGSCSP(nn.Module):
    def __init__(self,c1,c2,e=.5):
        super().__init__()
        c=int(c2*e)
        self.cv1=Conv(c1,c,1)
        self.cv2=Conv(c1,c,1)
        self.gsb=GSBottleneck(c,c)
        self.cv3=Conv(2*c,c2,1)

    def forward(self,x):
        return self.cv3(torch.cat((self.cv2(x),self.gsb(self.cv1(x))),1))
