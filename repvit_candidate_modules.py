"""RepViT-style stride-one block, no SE, expansion=2, GELU.

Design: https://github.com/THU-MIG/RepViT/blob/main/model/repvit.py
Explicit deployment fusion for the spatial branches and both pointwise Conv-BNs.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def conv_bn(c1,c2,k=1,groups=1,zero=False):
    m=nn.Sequential(nn.Conv2d(c1,c2,k,padding=k//2,groups=groups,bias=False),nn.BatchNorm2d(c2))
    if zero:nn.init.zeros_(m[1].weight)
    return m


class RepSpatial(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.branch3=conv_bn(c,c,3,c)
        self.branch1=nn.Conv2d(c,c,1,groups=c,bias=True)
        self.bn=nn.BatchNorm2d(c)

    def forward(self,x):
        if hasattr(self,'deploy_conv'):return self.deploy_conv(x)
        return self.bn(self.branch3(x)+self.branch1(x)+x)

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self,'deploy_conv'):return
        assert not self.training
        merged=fuse_conv_bn_eval(self.branch3[0],self.branch3[1])
        merged.weight.add_(torch.nn.functional.pad(self.branch1.weight,(1,1,1,1)))
        merged.weight[:,:,1,1].add_(1.)
        merged.bias.add_(self.branch1.bias)
        self.deploy_conv=fuse_conv_bn_eval(merged,self.bn)
        del self.branch3,self.branch1,self.bn


class RepViTInnerBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.spatial=RepSpatial(c)
        self.pw1=conv_bn(c,2*c)
        self.act=nn.GELU()
        self.pw2=conv_bn(2*c,c,zero=True)

    def forward(self,x):
        x=self.spatial(x)
        return x+self.pw2(self.act(self.pw1(x)))

    @torch.no_grad()
    def switch_to_deploy(self):
        assert not self.training
        self.spatial.switch_to_deploy()
        if isinstance(self.pw1,nn.Sequential):
            self.pw1=fuse_conv_bn_eval(self.pw1[0],self.pw1[1])
            self.pw2=fuse_conv_bn_eval(self.pw2[0],self.pw2[1])


def verify_and_deploy(model):
    checks=[]
    for name,m in model.named_modules():
        if not isinstance(m,RepViTInnerBlock):continue
        m.eval()
        device=next(m.parameters()).device
        # Nontrivial BN statistics, including nonzero final scale: avoid a trivial
        # zero-initialized channel branch masking errors in fusion verification.
        probe=deepcopy(m)
        with torch.no_grad():
            for bn in probe.modules():
                if isinstance(bn,nn.BatchNorm2d):
                    bn.running_mean.uniform_(-.2,.2);bn.running_var.uniform_(.5,1.5)
                    bn.weight.uniform_(.5,1.5);bn.bias.uniform_(-.2,.2)
            x=torch.randn(2,m.spatial.c,17,19,device=device)
            before=probe(x)
            probe.switch_to_deploy()
            after=probe(x)
            torch.testing.assert_close(before,after,rtol=1e-4,atol=1e-5)
            actual_before=m(x)
            m.switch_to_deploy()
            actual_after=m(x)
            torch.testing.assert_close(actual_before,actual_after,rtol=1e-4,atol=1e-5)
            checks.append(dict(module=name,random_bn_max_abs=float((before-after).abs().max()),
                               actual_max_abs=float((actual_before-actual_after).abs().max())))
    return checks
