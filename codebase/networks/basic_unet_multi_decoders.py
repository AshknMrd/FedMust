"""Basic U-Net building blocks with a shared encoder and multiple decoders."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch
import torch.nn as nn
from monai.networks.blocks import Convolution, UpSample
from monai.networks.layers.factories import Conv, Pool
from monai.utils import ensure_tuple_rep


class TwoConv(nn.Sequential):
    """Apply two convolution blocks with the same output channel count."""

    def __init__(
        self,
        spatial_dims: int,
        in_chns: int,
        out_chns: int,
        act: str | tuple,
        norm: str | tuple,
        bias: bool,
        dropout: float | tuple = 0.0,
    ):
        super().__init__()
        conv_0 = Convolution(
            spatial_dims,
            in_chns,
            out_chns,
            act=act,
            norm=norm,
            dropout=dropout,
            bias=bias,
            padding=1,
        )
        conv_1 = Convolution(
            spatial_dims,
            out_chns,
            out_chns,
            act=act,
            norm=norm,
            dropout=dropout,
            bias=bias,
            padding=1,
        )
        self.add_module("conv_0", conv_0)
        self.add_module("conv_1", conv_1)


class Down(nn.Sequential):
    """Downsample once and refine the result with two convolutions."""

    def __init__(
        self,
        spatial_dims: int,
        in_chns: int,
        out_chns: int,
        act: str | tuple,
        norm: str | tuple,
        bias: bool,
        dropout: float | tuple = 0.0,
    ):
        super().__init__()
        max_pooling = Pool["MAX", spatial_dims](kernel_size=2)
        convs = TwoConv(spatial_dims, in_chns, out_chns, act, norm, bias, dropout)
        self.add_module("max_pooling", max_pooling)
        self.add_module("convs", convs)


class UpCat(nn.Module):
    """Upsample a decoder tensor, concatenate a skip tensor, and refine it."""

    def __init__(
        self,
        spatial_dims: int,
        in_chns: int,
        cat_chns: int,
        out_chns: int,
        act: str | tuple,
        norm: str | tuple,
        bias: bool,
        dropout: float | tuple = 0.0,
        upsample: str = "deconv",
        pre_conv: nn.Module | str | None = "default",
        interp_mode: str = "linear",
        align_corners: bool | None = True,
        halves: bool = True,
        is_pad: bool = True,
    ):
        super().__init__()
        if upsample == "nontrainable" and pre_conv is None:
            up_chns = in_chns
        else:
            up_chns = in_chns // 2 if halves else in_chns
        self.upsample = UpSample(
            spatial_dims,
            in_chns,
            up_chns,
            2,
            mode=upsample,
            pre_conv=pre_conv,
            interp_mode=interp_mode,
            align_corners=align_corners,
        )
        self.convs = TwoConv(
            spatial_dims,
            cat_chns + up_chns,
            out_chns,
            act,
            norm,
            bias,
            dropout,
        )
        self.is_pad = is_pad

    def forward(self, x: torch.Tensor, x_e: Optional[torch.Tensor]):
        """Decode ``x`` and combine it with the encoder feature ``x_e``."""

        x_0 = self.upsample(x)
        if x_e is not None and torch.jit.isinstance(x_e, torch.Tensor):
            if self.is_pad:
                # Max pooling can leave a one-voxel mismatch for odd input sizes.
                dimensions = len(x.shape) - 2
                sp = [0] * (dimensions * 2)
                for i in range(dimensions):
                    if x_e.shape[-i - 1] != x_0.shape[-i - 1]:
                        sp[i * 2 + 1] = 1
                x_0 = torch.nn.functional.pad(x_0, sp, "replicate")
            x = self.convs(torch.cat([x_e, x_0], dim=1))
        else:
            x = self.convs(x_0)
        return x


class BasicUNetMultiDecoder(nn.Module):
    """Basic U-Net with one shared encoder and independent decoder paths."""

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        out_channels: int = 2,
        num_decoders: int = 1,
        features: Sequence[int] = (32, 32, 64, 128, 256, 32),
        act: str | tuple = ("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
        norm: str | tuple = ("instance", {"affine": True}),
        bias: bool = True,
        dropout: float | tuple = 0.0,
        upsample: str = "deconv",
    ):
        """
        Args:
            spatial_dims: Number of spatial dimensions. Defaults to 3 for 3D inputs.
            in_channels: Number of input channels. Defaults to 1.
            out_channels: Number of output channels per decoder. Defaults to 2.
            num_decoders: Number of independent decoder paths. Defaults to 1.
            features: Six integers defining the feature channel counts.
                Defaults to ``(32, 32, 64, 128, 256, 32)``,

                - The first five values define the five encoder levels.
                - The final value defines the last decoder feature size.

            act: Activation type and arguments. Defaults to LeakyReLU.
            norm: Feature normalization type and arguments. Defaults to instance norm.
            bias: Whether convolution blocks include a bias term. Defaults to True.
                According to the
                `Performance Tuning Guide <https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html>`_,
                if a convolution is followed by batch normalization, its bias
                should be False.
            dropout: Dropout ratio. Defaults to no dropout.
            upsample: Upsampling mode. Available options are
                ``"deconv"``, ``"pixelshuffle"``, ``"nontrainable"``.
        """
        super().__init__()
        fea = ensure_tuple_rep(features, 6)
        print(f"BasicUNetMultiDecoder features: {fea}.")

        self.num_decoders = num_decoders
        self.conv_0 = TwoConv(
            spatial_dims, in_channels, features[0], act, norm, bias, dropout
        )
        self.down_1 = Down(
            spatial_dims, fea[0], fea[1], act, norm, bias, dropout
        )
        self.down_2 = Down(
            spatial_dims, fea[1], fea[2], act, norm, bias, dropout
        )
        self.down_3 = Down(
            spatial_dims, fea[2], fea[3], act, norm, bias, dropout
        )
        self.down_4 = Down(
            spatial_dims, fea[3], fea[4], act, norm, bias, dropout
        )

        self.upcat_4 = nn.ModuleList()
        self.upcat_3 = nn.ModuleList()
        self.upcat_2 = nn.ModuleList()
        self.upcat_1 = nn.ModuleList()
        self.final_conv = nn.ModuleList()
        for decoder_idx in range(num_decoders):
            self.upcat_4.append(
                UpCat(
                    spatial_dims,
                    fea[4],
                    fea[3],
                    fea[3],
                    act,
                    norm,
                    bias,
                    dropout,
                    upsample,
                )
            )
            self.upcat_3.append(
                UpCat(
                    spatial_dims,
                    fea[3],
                    fea[2],
                    fea[2],
                    act,
                    norm,
                    bias,
                    dropout,
                    upsample,
                )
            )
            self.upcat_2.append(
                UpCat(
                    spatial_dims,
                    fea[2],
                    fea[1],
                    fea[1],
                    act,
                    norm,
                    bias,
                    dropout,
                    upsample,
                )
            )
            self.upcat_1.append(
                UpCat(
                    spatial_dims,
                    fea[1],
                    fea[0],
                    fea[5],
                    act,
                    norm,
                    bias,
                    dropout,
                    upsample,
                    halves=False,
                )
            )
            self.final_conv.append(
                Conv["conv", spatial_dims](
                    fea[5], out_channels, kernel_size=1
                )
            )

    def forward(self, x: torch.Tensor, feature_out=False):
        """Run all decoders and optionally return their final feature maps.

        A single decoder returns tensors directly. Multiple decoders return lists
        ordered by decoder index.
        """

        x0 = self.conv_0(x)
        x1 = self.down_1(x0)
        x2 = self.down_2(x1)
        x3 = self.down_3(x2)
        x4 = self.down_4(x3)

        out_final = []
        out_features = [] if feature_out else None
        for decoder_idx in range(self.num_decoders):
            u4 = self.upcat_4[decoder_idx](x4, x3)
            u3 = self.upcat_3[decoder_idx](u4, x2)
            u2 = self.upcat_2[decoder_idx](u3, x1)
            u1 = self.upcat_1[decoder_idx](u2, x0)
            logits = self.final_conv[decoder_idx](u1)

            if feature_out:
                out_features.append(u1)
            out_final.append(logits)

        if feature_out:
            return (
                (out_final[0], out_features[0])
                if self.num_decoders == 1
                else (out_final, out_features)
            )
        return out_final[0] if self.num_decoders == 1 else out_final
