import torch
import torch.nn as nn
from timm.models.layers import DropPath
from ultralytics.nn.modules import C3k2, Conv
from ultralytics.nn.modules.block import C3k


BNNorm2d = nn.BatchNorm2d
LNNorm = nn.LayerNorm
Activation = nn.GELU

__all__ = [
    'LSB_down_or_up',
    'GM',
    'DB',
    'GDIM',
    'C2f_GDIM',
    'C3k_GDIM',
    'C3k2_GDIM'
]


class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()

        self.up = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode='bilinear',
                align_corners=True
            ),
            nn.Conv2d(
                ch_in, ch_out,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            BNNorm2d(ch_out),
            Activation()
        )
    
    def forward(self, x):
        return self.up(x)


class down_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()

        self.down = nn.Sequential(
            nn.Conv2d(
                ch_in, ch_out,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            BNNorm2d(ch_out),
            Activation()
        )
    
    def forward(self, x):
        return self.down(x)


class ResBlock(nn.Module):
    def __init__(self, inplanes, planes, groups=1):
        super().__init__()

        self.inplanes = inplanes
        self.planes = planes
    
        self.conv1 = nn.Conv2d(
            inplanes, planes, 3,
            stride=1, padding=1
        )
    
        self.bn1 = BNNorm2d(planes)
        self.act = Activation()
    
        self.conv2 = nn.Conv2d(
            planes, planes, 3,
            stride=1,
            groups=groups,
            padding=1
        )
    
        self.bn2 = BNNorm2d(planes)
    
        if self.inplanes != self.planes:
            self.down = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride=1),
                BNNorm2d(planes)
            )
    
    def forward(self, x):
        identity = x
    
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
    
        out = self.conv2(out)
    
        if self.inplanes != self.planes:
            identity = self.down(x)
    
        out = self.bn2(out) + identity
        out = self.act(out)
    
        return out


class LSB_down_or_up(nn.Module):
    def __init__(
        self, inplanes, outplanes,
        down_or_up=None, groups=4
    ):
        super().__init__()

        hidden_planes = 2 * inplanes
    
        if down_or_up is None:
            self.BasicBlock = nn.Sequential(
                ResBlock(
                    inplanes=inplanes,
                    planes=hidden_planes,
                    groups=groups
                )
            )
    
        elif down_or_up == 'down':
            self.BasicBlock = nn.Sequential(
                ResBlock(
                    inplanes=inplanes,
                    planes=hidden_planes,
                    groups=groups
                ),
                down_conv(hidden_planes, outplanes)
            )
    
        elif down_or_up == 'up':
            self.BasicBlock = nn.Sequential(
                ResBlock(
                    inplanes=inplanes,
                    planes=hidden_planes,
                    groups=groups
                ),
                up_conv(hidden_planes, outplanes)
            )
    
    def forward(self, x):
        return self.BasicBlock(x)


class Pooling(nn.Module):
    """Original pooling helper, unused by GDIM."""

    def __init__(self, pool_size=3):
        super().__init__()
    
        self.pool = nn.AvgPool2d(
            pool_size,
            stride=1,
            padding=pool_size // 2,
            count_include_pad=False
        )
    
    def forward(self, x):
        return self.pool(x) - x


class GroupNorm(nn.GroupNorm):
    """Group normalization with one group."""

    def __init__(self, num_channels, **kwargs):
        super().__init__(1, num_channels, **kwargs)


class Mlp(nn.Module):
    """Channel expansion and compression."""

    def __init__(
        self, in_features, hidden_features,
        out_features, drop=0.
    ):
        super().__init__()
    
        self.fc1 = nn.Conv2d(
            in_features, hidden_features, 1
        )
    
        self.act = Activation()
    
        self.fc2 = nn.Conv2d(
            hidden_features, out_features, 1
        )
    
        self.drop = nn.Dropout(drop)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
    
        x = self.fc2(x)
        x = self.drop(x)
    
        return x


# ============================================================
# Detail Branch (DB)
# ============================================================

class DB(nn.Module):
    """
    Detail Branch (DB).

    Local difference extraction followed by depthwise
    and pointwise convolutions.
    """
    
    def __init__(self, channels, pool_size=3):
        super().__init__()
    
        # Local average pooling
        self.pool = nn.AvgPool2d(
            pool_size,
            stride=1,
            padding=pool_size // 2,
            count_include_pad=False
        )
    
        # Depthwise convolution
        self.dwconv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False
        )
    
        # Pointwise convolution
        self.pwconv = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=False
        )
    
    def forward(self, z):
        # Local difference extraction
        detail = z - self.pool(z)
    
        # Detail reconstruction
        detail = self.dwconv(detail)
        d = self.pwconv(detail)
    
        return d


# ============================================================
# Gating Mechanism (GM)
# ============================================================

class GM(nn.Sequential):
    """
    Gating Mechanism (GM).

    Adaptive regulation of detail injection across
    channels and spatial locations.
    """
    
    def __init__(self, channels):
        super().__init__(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
            ),
            nn.Sigmoid()
        )


# ============================================================
# Gated Detail Injection Module (GDIM)
# ============================================================

class GDIM(nn.Module):
    """
    Gated Detail Injection Module (GDIM).

    Components:
        GM: Gating Mechanism
        DB: Detail Branch
    """
    
    def __init__(
        self,
        in_dim,
        out_dim,
        pool_size=3,
        mlp_ratio=4.,
        drop=0.,
        drop_path=0.,
        sr_ratio=1
    ):
        super().__init__()
    
        # Feature projection
        self.proj = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=3,
            stride=1,
            padding=1
        )
    
        # Group normalization
        self.norm1 = GroupNorm(out_dim)
    
        # Detail Branch (DB)
        self.db = DB(out_dim, pool_size)
    
        # Gating Mechanism (GM)
        self.gm = GM(out_dim)
    
        # Stochastic depth
        self.drop_path = (
            DropPath(drop_path)
            if drop_path > 0.
            else nn.Identity()
        )
    
        # Channel transformation
        self.norm2 = GroupNorm(out_dim)
    
        hidden = max(int(out_dim * mlp_ratio), 1)
    
        self.mlp = Mlp(
            out_dim,
            hidden,
            out_dim,
            drop=drop
        )
    
    def forward(self, x):
    
        # Eq. (1): Feature projection and normalization
        f0 = self.proj(x)
        z = self.norm1(f0)
    
        # Eq. (2): Detail extraction and reconstruction
        d = self.db(z)
    
        # Eq. (3): Gated detail injection
        g = self.gm(z)
    
        f_prime = f0 + self.drop_path(d * g)
    
        # Eq. (4): Channel transformation and residual addition
        f_out = f_prime + self.drop_path(
            self.mlp(self.norm2(f_prime))
        )
    
        return f_out


# ============================================================
# C2f-GDIM
# ============================================================

class C2f_GDIM(nn.Module):
    """C2f module with GDIM."""

    def __init__(
        self,
        c1,
        c2,
        n=1,
        size=None,
        shortcut=False,
        g=1,
        e=0.5
    ):
        super().__init__()
    
        self.c = int(c2 * e)
    
        self.cv1 = Conv(
            c1, 2 * self.c, 1, 1
        )
    
        self.cv2 = Conv(
            (2 + n) * self.c, c2, 1
        )
    
        self.m = nn.ModuleList(
            GDIM(self.c, self.c)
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


# ============================================================
# C3k-GDIM
# ============================================================

class C3k_GDIM(C3k):
    """C3k module with GDIM."""

    def __init__(
        self,
        c1,
        c2,
        n=1,
        size=None,
        shortcut=False,
        g=1,
        e=0.5,
        k=3
    ):
        super().__init__(
            c1, c2, n, shortcut, g, e, k
        )
    
        c_ = int(c2 * e)
    
        self.m = nn.Sequential(
            *(GDIM(c_, c_) for _ in range(n))
        )


# ============================================================
# C3k2-GDIM
# ============================================================

class C3k2_GDIM(C3k2):
    """C3k2 module with GDIM."""

    def __init__(
        self,
        c1,
        c2,
        n=1,
        size=None,
        c3k=False,
        e=0.5,
        g=1,
        shortcut=True
    ):
        super().__init__(
            c1, c2, n, c3k, e, g, shortcut
        )
    
        self.m = nn.ModuleList(
            C3k_GDIM(
                self.c,
                self.c,
                2,
                size,
                shortcut,
                g
            )
            if c3k else GDIM(self.c, self.c)
            for _ in range(n)
        )
