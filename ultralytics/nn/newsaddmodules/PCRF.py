import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ['PCRF', 'CRB', 'SRB', 'DC']


# ============================================================
# Channel Recalibration Branch (CRB)
# ============================================================

class CRB(nn.Module):
    """
    Channel Recalibration Branch (CRB).

    Channel recalibration using global average pooling
    and global max pooling with shared convolutions.
    """
    
    def __init__(self, in_planes, ratio=16):
        super().__init__()
    
        hidden = max(in_planes // ratio, 1)
    
        # Global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
    
        # Global max pooling
        self.max_pool = nn.AdaptiveMaxPool2d(1)
    
        # Shared channel transformation
        self.fc1 = nn.Conv2d(
            in_planes,
            hidden,
            kernel_size=1,
            bias=False
        )
    
        self.relu1 = nn.ReLU()
    
        self.fc2 = nn.Conv2d(
            hidden,
            in_planes,
            kernel_size=1,
            bias=False
        )
    
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
    
        # Global average pooling descriptor
        avg_out = self.fc2(
            self.relu1(
                self.fc1(self.avg_pool(x))
            )
        )
    
        # Global max pooling descriptor
        max_out = self.fc2(
            self.relu1(
                self.fc1(self.max_pool(x))
            )
        )
    
        # Eq. (6): Channel recalibration weights
        mc = self.sigmoid(avg_out + max_out)
    
        return mc


# ============================================================
# Spatial Recalibration Branch (SRB)
# ============================================================

class SRB(nn.Module):
    """
    Spatial Recalibration Branch (SRB).

    Spatial recalibration using average and maximum
    responses across channels.
    """
    
    def __init__(self, kernel_size=7):
        super().__init__()
    
        self.conv1 = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )
    
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
    
        # Average pooling across channels
        avg_out = torch.mean(
            x, dim=1, keepdim=True
        )
    
        # Max pooling across channels
        max_out, _ = torch.max(
            x, dim=1, keepdim=True
        )
    
        # Channel-wise concatenation
        spatial = torch.cat(
            [avg_out, max_out],
            dim=1
        )
    
        # Eq. (7): Spatial recalibration weights
        ms = self.sigmoid(self.conv1(spatial))
    
        return ms


# ============================================================
# Detail Compensation (DC)
# ============================================================

class DC(nn.Module):
    """
    Detail Compensation (DC).

    Local detail extraction and compensation
    with a bounded learnable gain.
    """
    
    def __init__(self):
        super().__init__()
    
        # Learnable scalar initialized to zero
        self.gamma = nn.Parameter(
            torch.tensor(0.0)
        )
    
    def forward(self, f2):
    
        # Local average pooling
        low = F.avg_pool2d(
            f2,
            kernel_size=3,
            stride=1,
            padding=1
        )
    
        # Eq. (10): Local detail residual
        f_h = f2 - low
    
        # Eq. (11): Bounded learnable gain
        alpha = 0.25 * torch.tanh(self.gamma)
    
        # Detail compensation
        f2_prime = f2 + alpha * f_h
    
        return f2_prime


# ============================================================
# Residual Block
# ============================================================

class Res_CBAM_block(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):
        super().__init__()
    
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1
        )
    
        self.bn1 = nn.BatchNorm2d(out_channels)
    
        self.relu = nn.ReLU(inplace=True)
    
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )
    
        self.bn2 = nn.BatchNorm2d(out_channels)
    
        self.shortcut = (
            None
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride
                ),
                nn.BatchNorm2d(out_channels)
            )
        )
    
        self.crb = CRB(out_channels)
        self.srb = SRB()
    
    def forward(self, x):
    
        residual = (
            x if self.shortcut is None
            else self.shortcut(x)
        )
    
        out = self.relu(
            self.bn1(self.conv1(x))
        )
    
        out = self.bn2(self.conv2(out))
    
        out = self.crb(out) * out
        out = self.srb(out) * out
    
        return self.relu(out + residual)


# ============================================================
# Progressive Cross-Modal Recalibration Fusion Module (PCRF)
# ============================================================

class PCRF(nn.Module):
    """
    Progressive Cross-Modal Recalibration Fusion Module (PCRF).

    Components:
        CRB: Channel Recalibration Branch
        SRB: Spatial Recalibration Branch
        DC: Detail Compensation
    
    Stage 1:
        Cross-modal recalibration.
    
    Stage 2:
        Fused feature recalibration.
    """
    
    def __init__(self, channels):
        super().__init__()
    
        # Independent channel recalibration branches
        self.crb1 = CRB(channels * 2)
        self.crb2 = CRB(channels)
    
        # Shared spatial recalibration branch
        self.srb = SRB()
    
        self.relu = nn.ReLU(inplace=True)
    
        # Residual projection for Stage 1
        self.shortcut1 = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels * 2,
                kernel_size=1
            ),
            nn.BatchNorm2d(channels * 2)
        )
    
        # Residual projection for Stage 2
        self.shortcut2 = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
            ),
            nn.BatchNorm2d(channels)
        )
    
        # Cross-modal feature reconstruction
        self.reconstruction = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
    
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(channels)
        )
    
        # Detail Compensation
        self.dc = DC()
    
    def forward(self, DATA):
    
        # Visible and infrared features
        f_vis, f_ir = DATA
    
        # Eq. (5): Channel-wise concatenation
        f0 = torch.cat(
            (f_vis, f_ir),
            dim=1
        )
    
        # ----------------------------------------------------
        # Stage 1: Cross-modal recalibration
        # ----------------------------------------------------
    
        # Channel recalibration weights
        mc1 = self.crb1(f0)
    
        # Spatial recalibration weights
        ms1 = self.srb(f0)
    
        # Eq. (8): Cross-modal feature recalibration
        f1 = mc1 * ms1 * f0
    
        # Residual projection
        f1 = f1 + self.shortcut1(f0)
    
        # ----------------------------------------------------
        # Cross-modal feature reconstruction
        # ----------------------------------------------------
    
        # Eq. (9): Feature reconstruction
        f2 = self.reconstruction(f1)
    
        # ----------------------------------------------------
        # Detail Compensation
        # ----------------------------------------------------
    
        # Eqs. (10)-(11): Detail compensation
        f2_prime = self.dc(f2)
    
        # ----------------------------------------------------
        # Stage 2: Fused feature recalibration
        # ----------------------------------------------------
    
        # Channel recalibration weights
        mc2 = self.crb2(f2_prime)
    
        # Shared spatial recalibration weights
        ms2 = self.srb(f2_prime)
    
        # Eq. (12): Fused feature recalibration
        f_out = mc2 * ms2 * f2_prime
    
        # Residual projection and activation
        f_out = self.relu(
            f_out + self.shortcut2(f2_prime)
        )
    
        return f_out