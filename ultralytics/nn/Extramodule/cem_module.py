"""Reviewer-aware Circular Enhancement Module.

This file intentionally does not replace the original ``cem_module.py``.
It provides a more explicit and reproducible version of CEM for the
reviewers' concerns:

1. The geometric prior is local and fully convolutional.  For each feature-map
   location, the local coordinate center is the current cell plus a learnable
   sub-cell offset.  It is therefore not tied to the image/tile center.
2. The circular prior is generalized to an anisotropic bivariate Gaussian, so
   mildly elliptical kurgans can be represented by different sigma_x/sigma_y
   and a learnable rotation angle.
3. Radial/elliptic support and angular boundary responses are explicitly
   computed from the feature saliency map, then fused with channel attention.
4. The public module keeps the same high-level calling convention as the
   original CircularEnhancementModule: it accepts either a tensor or a list of
   tensors and returns a tensor with the channel count and spatial size of the
   last input feature map.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


TensorOrTensors = Union[torch.Tensor, Sequence[torch.Tensor]]


def _make_divisible_channels(channels: int, reduction: int) -> int:
    """Return a safe reduced channel count for small models."""
    return max(1, channels // reduction)


class LayerNorm2d(nn.Module):
    """LayerNorm over channels for a 4D tensor in BCHW format."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvBNAct(nn.Module):
    """Depthwise-separable convolution followed by BatchNorm and SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                stride,
                padding,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ChannelGate(nn.Module):
    """Squeeze-and-excitation style channel gate."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = _make_divisible_channels(channels, reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)


class LocalEllipticGaussianPrior(nn.Module):
    """A local anisotropic Gaussian prior used as a convolution kernel.

    Let the local coordinate of a feature-map cell be (u, v), where
    u, v in [-1, 1] inside a k x k neighborhood.  For each spatial location
    (i, j), the local prior center is defined as

        (x_c, y_c) = (i, j) + (delta_x, delta_y),

    where delta_x and delta_y are learnable sub-cell offsets constrained by
    tanh.  The kernel is a bivariate Gaussian with learnable sigma_x,
    sigma_y and rotation theta.  Because the same kernel is applied
    convolutionally to all spatial locations, the module remains translation
    equivariant and does not assume that targets lie near the image center.
    """

    def __init__(
        self,
        kernel_size: int = 9,
        init_sigma: float = 0.45,
        min_sigma: float = 0.05,
        max_center_offset: float = 0.35,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for a well-defined local center.")
        self.kernel_size = kernel_size
        self.min_sigma = min_sigma
        self.max_center_offset = max_center_offset

        # Inverse softplus initialization keeps sigma positive during training.
        init_raw = torch.log(torch.exp(torch.tensor(init_sigma - min_sigma)) - 1.0)
        self.raw_sigma_x = nn.Parameter(init_raw.clone())
        self.raw_sigma_y = nn.Parameter(init_raw.clone())
        self.theta = nn.Parameter(torch.zeros(()))
        self.center_offset = nn.Parameter(torch.zeros(2))

        coord = torch.linspace(-1.0, 1.0, kernel_size)
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        self.register_buffer("xx", xx, persistent=False)
        self.register_buffer("yy", yy, persistent=False)

    def sigma(self) -> Tuple[torch.Tensor, torch.Tensor]:
        sigma_x = F.softplus(self.raw_sigma_x) + self.min_sigma
        sigma_y = F.softplus(self.raw_sigma_y) + self.min_sigma
        return sigma_x, sigma_y

    def forward(self) -> torch.Tensor:
        sigma_x, sigma_y = self.sigma()
        dx, dy = torch.tanh(self.center_offset) * self.max_center_offset

        x = self.xx - dx
        y = self.yy - dy
        cos_t = torch.cos(self.theta)
        sin_t = torch.sin(self.theta)
        x_rot = cos_t * x + sin_t * y
        y_rot = -sin_t * x + cos_t * y

        exponent = -0.5 * ((x_rot / sigma_x) ** 2 + (y_rot / sigma_y) ** 2)
        kernel = torch.exp(exponent)
        kernel = kernel / kernel.sum().clamp_min(1e-6)
        return kernel.view(1, 1, self.kernel_size, self.kernel_size)

    @torch.no_grad()
    def parameter_dict(self) -> dict:
        """Return current prior parameters for logging or visualization."""
        sigma_x, sigma_y = self.sigma()
        offset = torch.tanh(self.center_offset) * self.max_center_offset
        return {
            "sigma_x": float(sigma_x.detach().cpu()),
            "sigma_y": float(sigma_y.detach().cpu()),
            "theta_rad": float(self.theta.detach().cpu()),
            "delta_x": float(offset[0].detach().cpu()),
            "delta_y": float(offset[1].detach().cpu()),
        }


class LocalGeometricAttention(nn.Module):
    """Fuse spatial saliency with radial/elliptic and angular responses."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 9,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        hidden = _make_divisible_channels(channels, reduction)

        self.spatial_logits = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1, bias=True),
        )
        self.prior = LocalEllipticGaussianPrior(kernel_size=kernel_size)

        # Fixed Sobel filters estimate angular boundary energy from the
        # saliency map.  These are buffers, not trainable parameters.
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

        self.angular_fuse = nn.Sequential(
            nn.Conv2d(3, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # Learnable fusion among raw spatial saliency, radial/elliptic support,
        # and angular boundary response.
        self.fusion_logits = nn.Parameter(torch.zeros(3))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        saliency = torch.sigmoid(self.spatial_logits(x))

        kernel = self.prior().to(device=x.device, dtype=x.dtype)
        padding = self.prior.kernel_size // 2
        radial = F.conv2d(saliency, kernel, padding=padding)
        radial = radial / radial.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)

        grad_x = F.conv2d(saliency, self.sobel_x.to(x.dtype), padding=1)
        grad_y = F.conv2d(saliency, self.sobel_y.to(x.dtype), padding=1)
        grad_mag = torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)
        angular = self.angular_fuse(torch.cat([grad_x.abs(), grad_y.abs(), grad_mag], dim=1))

        weights = F.softmax(self.fusion_logits, dim=0)
        attention = weights[0] * saliency + weights[1] * radial + weights[2] * angular
        attention = torch.sigmoid(attention)
        return attention, radial

    @torch.no_grad()
    def prior_parameter_dict(self) -> dict:
        return self.prior.parameter_dict()


class GeometricPriorBlock(nn.Module):
    """CEM enhancement block with channel and local geometric attention."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 9,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        self.pre = ConvBNAct(channels, channels, 3)
        self.geo_att = LocalGeometricAttention(channels, kernel_size, reduction)
        self.channel_gate = ChannelGate(channels, reduction)
        self.post = nn.Sequential(
            ConvBNAct(channels, channels, 3),
            LayerNorm2d(channels),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pre(x)
        spatial_att, _ = self.geo_att(feat)
        channel_att = self.channel_gate(feat)
        enhanced = feat * spatial_att * channel_att
        enhanced = self.post(enhanced)
        return x + self.gamma * enhanced

    @torch.no_grad()
    def prior_parameter_dict(self) -> dict:
        return self.geo_att.prior_parameter_dict()


class MultiScaleAlignedFusion(nn.Module):
    """Align multiple feature maps and fuse them with learnable weights."""

    def __init__(self, in_channels_list: Sequence[int], out_channels: int) -> None:
        super().__init__()
        self.in_channels_list = list(in_channels_list)
        self.out_channels = out_channels
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBNAct(in_ch, out_channels, kernel_size=1),
                    LayerNorm2d(out_channels),
                )
                for in_ch in self.in_channels_list
            ]
        )
        self.scale_logits = nn.Parameter(torch.zeros(len(self.in_channels_list)))
        self.refine = nn.Sequential(
            ConvBNAct(out_channels, out_channels, 3),
            ConvBNAct(out_channels, out_channels, 3),
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(features) != len(self.adapters):
            raise ValueError(
                f"Expected {len(self.adapters)} feature maps, got {len(features)}."
            )

        target_size = features[-1].shape[2:]
        aligned: List[torch.Tensor] = []
        for feat, adapter in zip(features, self.adapters):
            feat = adapter(feat)
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            aligned.append(feat)

        weights = F.softmax(self.scale_logits, dim=0)
        fused = sum(w * feat for w, feat in zip(weights, aligned))
        return self.refine(fused)


class CircularEnhancementModuleV2(nn.Module):
    """Reviewer-aware replacement candidate for the original CEM.

    Args:
        c1: Input channel count or list of input channel counts.
        c2: Internal fusion channel count.
        kernel_size: Odd local window size for the elliptic Gaussian prior.

    Forward:
        - If x is a tensor, return a tensor with the same shape as x.
        - If x is a list/tuple, align and fuse all features to the spatial size
          of the last feature map, then return a tensor with the same channel
          count and spatial size as the last feature map.
    """

    def __init__(
        self,
        c1: Union[int, Sequence[int]],
        c2: int,
        kernel_size: int = 9,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels: List[int] = [c1] if isinstance(c1, int) else list(c1)
        if len(self.in_channels) == 0:
            raise ValueError("c1 must contain at least one channel count.")
        self.out_channels = c2
        self.residual_channels = self.in_channels[-1]

        self.fusion = MultiScaleAlignedFusion(self.in_channels, c2)
        self.enhance = GeometricPriorBlock(c2, kernel_size=kernel_size, reduction=reduction)
        self.project = nn.Sequential(
            ConvBNAct(c2, c2, 3),
            nn.Conv2d(c2, self.residual_channels, 1, bias=False),
            nn.BatchNorm2d(self.residual_channels),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: TensorOrTensors) -> torch.Tensor:
        features = list(x) if isinstance(x, (list, tuple)) else [x]
        fused = self.fusion(features)
        enhanced = self.enhance(fused)
        projected = self.project(enhanced)

        residual = features[-1]
        if projected.shape[2:] != residual.shape[2:]:
            projected = F.interpolate(
                projected,
                size=residual.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        return residual + self.residual_scale * projected

    @torch.no_grad()
    def prior_parameter_dict(self) -> dict:
        """Expose current elliptic prior parameters for logs/figures."""
        return self.enhance.prior_parameter_dict()


# Descriptive alias for paper/reviewer experiments.
ReviewerAwareCircularEnhancementModule = CircularEnhancementModuleV2

# Same-name alias for isolated experiments that import this file directly.
# Do not import this alias together with the original cem_module.py unless the
# experiment intentionally wants the reviewer-aware implementation to take
# precedence.
CircularEnhancementModule = CircularEnhancementModuleV2


if __name__ == "__main__":
    # Minimal shape checks; this block is not used during training.
    module = CircularEnhancementModuleV2([128, 256, 512], 256)
    xs = [
        torch.randn(2, 128, 80, 80),
        torch.randn(2, 256, 40, 40),
        torch.randn(2, 512, 20, 20),
    ]
    y = module(xs)
    print("output:", tuple(y.shape))
    print("prior:", module.prior_parameter_dict())
