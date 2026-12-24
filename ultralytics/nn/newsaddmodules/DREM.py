import torch
import torch.nn as nn
from ultralytics.nn.modules import C3

__all__ = ['DREM', 'GRE', 'LRE', 'C2f_DREM', 'C3k2_DREM']


class ConvBlock(nn.Module):
    """
    Depthwise 3×3 convolution → BN → LeakyReLU
    → Pointwise 1×1 convolution → BN → LeakyReLU
    """

    def __init__(self, in_channels, out_channels=None):
        super().__init__()
    
        if out_channels is None:
            out_channels = in_channels
    
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=3, padding=1,
            groups=in_channels, bias=False
        )
    
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, bias=False
        )
    
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
    
        self.act = nn.LeakyReLU(
            negative_slope=0.01, inplace=True
        )
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.act(x)
    
        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.act(x)
    
        return x


class GRE(nn.Module):
    """Global Response Enhancement (GRE)."""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
    
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
    
        self.fc = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels // reduction,
                kernel_size=1,
                bias=False
            ),
            nn.SiLU(),
            nn.Conv2d(
                in_channels // reduction,
                in_channels,
                kernel_size=1,
                bias=False
            ),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
    
        # Global response weights
        mc = avg_out + max_out
    
        return x * mc


class LRE(nn.Module):
    """Local Response Enhancement (LRE)."""

    def __init__(self):
        super().__init__()
    
        self.conv = nn.Sequential(
            nn.Conv2d(
                4, 1,
                kernel_size=7,
                padding=3,
                groups=1
            ),
            nn.SiLU(),
            nn.Conv2d(
                1, 1,
                kernel_size=1
            ),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Channel-wise statistical descriptors
        mean_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        min_out, _ = torch.min(x, dim=1, keepdim=True)
        sum_out = torch.sum(x, dim=1, keepdim=True)
    
        pool = torch.cat(
            [mean_out, max_out, min_out, sum_out],
            dim=1
        )
    
        # Local response weights
        ms = self.conv(pool)
    
        return x * ms


class DREM(nn.Module):
    """
    Discriminative Response Enhancement Module (DREM).
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()
    
        self.convblock = ConvBlock(
            in_channels, in_channels
        )
    
        self.gre = GRE(in_channels, reduction)
        self.lre = LRE()
    
    def forward(self, x):
        # Feature refinement
        x = self.convblock(x)
    
        # Global response enhancement
        gre_out = self.gre(x)
    
        # Local response enhancement
        lre_out = self.lre(x)
    
        # Element-wise addition
        return gre_out + lre_out


def autopad(k, p=None, d=1):
    """Pad to same-shape outputs."""

    if d > 1:
        k = (
            d * (k - 1) + 1
            if isinstance(k, int)
            else [d * (x - 1) + 1 for x in k]
        )
    
    if p is None:
        p = (
            k // 2
            if isinstance(k, int)
            else [x // 2 for x in k]
        )
    
    return p


class Conv(nn.Module):
    """Standard convolution block."""

    default_act = nn.SiLU()
    
    def __init__(
        self, c1, c2, k=1, s=1,
        p=None, g=1, d=1, act=True
    ):
        super().__init__()
    
        self.conv = nn.Conv2d(
            c1, c2, k, s,
            autopad(k, p, d),
            groups=g,
            dilation=d,
            bias=False
        )
    
        self.bn = nn.BatchNorm2d(c2)
    
        self.act = (
            self.default_act
            if act is True
            else act if isinstance(act, nn.Module)
            else nn.Identity()
        )
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
    
    def forward_fuse(self, x):
        return self.act(self.conv(x))


class Bottleneck_DREM(nn.Module):
    """Bottleneck with DREM."""

    def __init__(
        self, c1, c2, shortcut=True,
        g=1, k=(3, 3), e=0.5
    ):
        super().__init__()
    
        c_ = int(c2 * e)
    
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
    
        self.add = shortcut and c1 == c2
        self.drem = DREM(c2)
    
    def forward(self, x):
        out = self.drem(self.cv2(self.cv1(x)))
    
        return x + out if self.add else out


class C2f_DREM(nn.Module):
    """C2f module with DREM."""

    def __init__(
        self, c1, c2, n=1,
        shortcut=False, g=1, e=0.5
    ):
        super().__init__()
    
        self.c = int(c2 * e)
    
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
    
        self.m = nn.ModuleList(
            Bottleneck_DREM(
                self.c,
                self.c,
                shortcut,
                g,
                k=((3, 3), (3, 3)),
                e=1.0
            )
            for _ in range(n)
        )
    
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
    
        y.extend(m(y[-1]) for m in self.m)
    
        return self.cv2(torch.cat(y, 1))
    
    def forward_split(self, x):
        y = list(
            self.cv1(x).split((self.c, self.c), 1)
        )
    
        y.extend(m(y[-1]) for m in self.m)
    
        return self.cv2(torch.cat(y, 1))


class C3k(C3):
    """C3k module with DREM bottlenecks."""

    def __init__(
        self, c1, c2, n=1,
        shortcut=True, g=1, e=0.5, k=3
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
    
        c_ = int(c2 * e)
    
        self.m = nn.Sequential(
            *(
                Bottleneck_DREM(
                    c_,
                    c_,
                    shortcut,
                    g,
                    k=((3, 3), (3, 3)),
                    e=1.0
                )
                for _ in range(n)
            )
        )


class C3k2_DREM(C2f_DREM):
    """C3k2 module with DREM."""

    def __init__(
        self, c1, c2, n=1,
        c3k=False, e=0.5,
        g=1, shortcut=True
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
    
        self.m = nn.ModuleList(
            C3k(
                self.c, self.c, 2, shortcut, g
            )
            if c3k else Bottleneck_DREM(
                self.c,
                self.c,
                shortcut,
                g,
                k=((3, 3), (3, 3)),
                e=1.0
            )
            for _ in range(n)
        )
