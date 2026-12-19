"""Residual U-Net of paper Fig. 3.

Fig. 3: 4 down-sampling levels, channels 64-128-256-512-1024, double-conv blocks
  conv3x3 + BN + LeakyReLU -> conv3x3 + BN -> (1x1 conv shortcut) add -> LeakyReLU,
  max-pool 2x2, up-conv 2x2 stride 2, skip concatenation, 1x1 conv + softmax.
Unstated (our choice): LeakyReLU slope 0.01, bias-free convs before BN.
`base` lets the quick-test mode shrink the network; base=64 is the paper's.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, cin, cout, slope=0.01):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(slope, True))
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.short = nn.Conv2d(cin, cout, 1, bias=False)
        self.act = nn.LeakyReLU(slope, True)

    def forward(self, x):
        return self.act(self.c2(self.c1(x)) + self.short(x))


class ResUNet(nn.Module):
    def __init__(self, in_ch=7, n_classes=3, base=64, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.downs = nn.ModuleList([DoubleConv(in_ch, ch[0])] + [DoubleConv(ch[i], ch[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.upconvs = nn.ModuleList([DoubleConv(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], n_classes, 1)
        self.depth = depth

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, conv in zip(self.ups, self.upconvs):
            x = up(x)
            x = conv(torch.cat([skips.pop(), x], 1))
        return self.head(x)[..., :H, :W]
