"""Group-convolution RFAConv, following Liuchen1997/RFAConv model.py.

Uses reshape/permute instead of einops; preserves official ReLU and biases.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


class RFAConv(nn.Module):
    def __init__(self, c1, c2, kernel_size=3, stride=1):
        super().__init__()
        self.c = c1
        self.k = kernel_size
        n = kernel_size ** 2
        self.get_weight = nn.Sequential(
            nn.AvgPool2d(kernel_size, stride, kernel_size // 2),
            nn.Conv2d(c1, c1*n, 1, groups=c1, bias=False))
        self.generate_feature = nn.Sequential(
            nn.Conv2d(c1, c1*n, kernel_size, stride, kernel_size//2, groups=c1, bias=False),
            nn.BatchNorm2d(c1*n), nn.ReLU())
        self.conv = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size, kernel_size), nn.BatchNorm2d(c2), nn.ReLU())

    def forward(self, x):
        b,c = x.shape[:2]
        w = self.get_weight(x)
        h,s = w.shape[2:]
        w = w.reshape(b,c,self.k*self.k,h,s).softmax(2)
        f = self.generate_feature(x).reshape(b,c,self.k*self.k,h,s)
        z = (f*w).reshape(b,c,self.k,self.k,h,s)
        z = z.permute(0,1,4,2,5,3).reshape(b,c,h*self.k,s*self.k)
        return self.conv(z)

    def switch_to_deploy(self):
        for seq in (self.generate_feature, self.conv):
            if isinstance(seq[1], nn.BatchNorm2d):
                seq[0] = fuse_conv_bn_eval(seq[0], seq[1])
                seq[1] = nn.Identity()


def verify_and_deploy(model):
    tf32=torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32=False
    checks=[]
    for name,m in model.named_modules():
        if not isinstance(m,RFAConv): continue
        probe=deepcopy(m).eval()
        with torch.no_grad():
            for bn in probe.modules():
                if isinstance(bn,nn.BatchNorm2d):
                    bn.running_mean.uniform_(-.2,.2)
                    bn.running_var.uniform_(.5,1.5)
                    bn.weight.uniform_(.5,1.5)
                    bn.bias.uniform_(-.2,.2)
            x=torch.randn(2,m.c,17,19,device=next(m.parameters()).device)
            a=probe(x); probe.switch_to_deploy(); b=probe(x)
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
            a0=m(x); m.switch_to_deploy(); b0=m(x)
            torch.testing.assert_close(a0,b0,rtol=1e-4,atol=1e-5)
            checks.append(dict(module=name,max_abs=float((a-b).abs().max())))
    torch.backends.cudnn.allow_tf32=tf32
    return checks
