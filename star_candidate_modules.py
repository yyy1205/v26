"""StarNet-style block, ratio=3, 7x7 depthwise, no stochastic depth.
Design reference: https://github.com/ma-xu/Rewrite-the-Stars/blob/main/imagenet/starnet.py
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


class StarInnerBlock(nn.Module):
    def __init__(self,c,ratio=3):
        super().__init__()
        self.c=c
        self.dw1=nn.Sequential(nn.Conv2d(c,c,7,padding=3,groups=c,bias=True),nn.BatchNorm2d(c))
        self.f1=nn.Conv2d(c,ratio*c,1,bias=True)
        self.f2=nn.Conv2d(c,ratio*c,1,bias=True)
        self.act=nn.ReLU6()
        self.project=nn.Sequential(nn.Conv2d(ratio*c,c,1,bias=True),nn.BatchNorm2d(c))
        self.dw2=nn.Conv2d(c,c,7,padding=3,groups=c,bias=True)

    def forward(self,x):
        z=self.dw1(x)
        z=self.act(self.f1(z))*self.f2(z)
        return x+self.dw2(self.project(z))

    @torch.no_grad()
    def switch_to_deploy(self):
        assert not self.training
        if isinstance(self.dw1,nn.Sequential):
            self.dw1=fuse_conv_bn_eval(self.dw1[0],self.dw1[1])
            self.project=fuse_conv_bn_eval(self.project[0],self.project[1])


def verify_and_deploy(model):
    checks=[]
    for name,m in model.named_modules():
        if not isinstance(m,StarInnerBlock):continue
        m.eval()
        probe=deepcopy(m)
        with torch.no_grad():
            for bn in probe.modules():
                if isinstance(bn,nn.BatchNorm2d):
                    bn.running_mean.uniform_(-.2,.2);bn.running_var.uniform_(.5,1.5)
                    bn.weight.uniform_(.5,1.5);bn.bias.uniform_(-.2,.2)
            x=torch.randn(2,m.c,17,19,device=next(m.parameters()).device)
            a=probe(x);probe.switch_to_deploy();b=probe(x)
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
            actual=m(x);m.switch_to_deploy();after=m(x)
            torch.testing.assert_close(actual,after,rtol=1e-4,atol=1e-5)
            checks.append(dict(module=name,random_bn_max_abs=float((a-b).abs().max()),
                               actual_max_abs=float((actual-after).abs().max())))
    return checks
