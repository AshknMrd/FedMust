# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-head U-Net components derived from MONAI network building blocks.

The local convolution classes retain custom child-module prefixes so existing
multi-head checkpoints use stable parameter names.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch
import torch.nn as nn
from monai.networks.layers.simplelayers import SkipConnection
import numpy as np
from monai.networks.blocks import ADN
from monai.networks.layers.convutils import same_padding, stride_minus_kernel_padding
from monai.networks.layers.factories import Conv, Act, Norm


class Convolution(nn.Sequential):
    """
    Construct a convolution with normalization, optional dropout, and optional
    activation layers::

        -- (Conv|ConvTrans) -- (Norm -- Dropout -- Acti) --

    if ``conv_only`` set to ``True``::

        -- (Conv|ConvTrans) --

    For example:

    .. code-block:: python

        from monai.networks.blocks import Convolution

        conv = Convolution(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            adn_ordering="ADN",
            act=("prelu", {"init": 0.2}),
            dropout=0.1,
            norm=("layer", {"normalized_shape": (10, 10, 10)}),
        )
        print(conv)

    output::

        Convolution(
          (conv): Conv3d(1, 1, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
          (adn): ADN(
            (A): PReLU(num_parameters=1)
            (D): Dropout(p=0.1, inplace=False)
            (N): LayerNorm((10, 10, 10), eps=1e-05, elementwise_affine=True)
          )
        )

    Args:
        spatial_dims: number of spatial dimensions.
        in_channels: number of input channels.
        out_channels: number of output channels.
        strides: convolution stride. Defaults to 1.
        kernel_size: convolution kernel size. Defaults to 3.
        adn_ordering: a string representing the ordering of activation,
            normalization, and dropout. Defaults to "NDA".
        act: activation type and arguments. Defaults to PReLU.
        norm: feature normalization type and arguments. Defaults to instance norm.
        dropout: dropout ratio. Defaults to no dropout.
        dropout_dim: determine the spatial dimensions of dropout. Defaults to 1.

            - When dropout_dim = 1, randomly zeroes individual elements in
              each channel.
            - When dropout_dim = 2, randomly zeroes entire channels
              (a channel is a 2D feature map).
            - When dropout_dim = 3, randomly zeroes entire channels
              (a channel is a 3D feature map).

            ``dropout_dim`` should not exceed ``spatial_dims``.
        dilation: dilation rate. Defaults to 1.
        groups: controls the connections between inputs and outputs. Defaults to 1.
        bias: whether to have a bias term. Defaults to True.
        conv_only: whether to use the convolutional layer only. Defaults to False.
        is_transposed: if True uses ConvTrans instead of Conv. Defaults to False.
        padding: controls the implicit zero-padding on both sides of every
            dimension. Defaults to None.
        output_padding: controls the additional size added to one side of the
            output shape. Defaults to None.
        prefix: optional prefix applied to this block's registered child names.

    See also:

        :py:class:`monai.networks.layers.Conv`
        :py:class:`monai.networks.blocks.ADN`

    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        strides: Sequence[int] | int = 1,
        kernel_size: Sequence[int] | int = 3,
        adn_ordering: str = "NDA",
        act: tuple | str | None = "PRELU",
        norm: tuple | str | None = "INSTANCE",
        dropout: tuple | str | float | None = None,
        dropout_dim: int | None = 1,
        dilation: Sequence[int] | int = 1,
        groups: int = 1,
        bias: bool = True,
        conv_only: bool = False,
        is_transposed: bool = False,
        padding: Sequence[int] | int | None = None,
        output_padding: Sequence[int] | int | None = None,
        prefix: str = None,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.is_transposed = is_transposed
        if padding is None:
            padding = same_padding(kernel_size, dilation)
        conv_type = Conv[
            Conv.CONVTRANS if is_transposed else Conv.CONV, self.spatial_dims
        ]

        conv: nn.Module
        if is_transposed:
            if output_padding is None:
                output_padding = stride_minus_kernel_padding(1, strides)
            conv = conv_type(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=strides,
                padding=padding,
                output_padding=output_padding,
                groups=groups,
                bias=bias,
                dilation=dilation,
            )
        else:
            conv = conv_type(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=strides,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
            )
        if prefix is None:
            self.add_module("conv", conv)
        else:
            self.add_module(prefix + "conv", conv)

        if conv_only:
            return
        if act is None and norm is None and dropout is None:
            return
        if prefix is None:
            adn_name = "adn"
        else:
            adn_name = prefix + "adn"
        self.add_module(
            adn_name,
            ADN(
                ordering=adn_ordering,
                in_channels=out_channels,
                act=act,
                norm=norm,
                norm_dim=self.spatial_dims,
                dropout=dropout,
                dropout_dim=dropout_dim,
            ),
        )


class ResidualUnit(nn.Module):
    """
    Residual module with multiple convolutions and a residual connection.

    For example:

    .. code-block:: python

        from monai.networks.blocks import ResidualUnit

        convs = ResidualUnit(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            adn_ordering="AN",
            act=("prelu", {"init": 0.2}),
            norm=("layer", {"normalized_shape": (10, 10, 10)}),
        )
        print(convs)

    output::

        ResidualUnit(
          (conv): Sequential(
            (unit0): Convolution(
              (conv): Conv3d(1, 1, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
              (adn): ADN(
                (A): PReLU(num_parameters=1)
                (N): LayerNorm((10, 10, 10), eps=1e-05, elementwise_affine=True)
              )
            )
            (unit1): Convolution(
              (conv): Conv3d(1, 1, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
              (adn): ADN(
                (A): PReLU(num_parameters=1)
                (N): LayerNorm((10, 10, 10), eps=1e-05, elementwise_affine=True)
              )
            )
          )
          (residual): Identity()
        )

    Args:
        spatial_dims: number of spatial dimensions.
        in_channels: number of input channels.
        out_channels: number of output channels.
        strides: convolution stride. Defaults to 1.
        kernel_size: convolution kernel size. Defaults to 3.
        subunits: number of convolutions. Defaults to 2.
        adn_ordering: a string representing the ordering of activation,
            normalization, and dropout. Defaults to "NDA".
        act: activation type and arguments. Defaults to PReLU.
        norm: feature normalization type and arguments. Defaults to instance norm.
        dropout: dropout ratio. Defaults to no dropout.
        dropout_dim: determine the dimensions of dropout. Defaults to 1.

            - When dropout_dim = 1, randomly zeroes individual elements in
              each channel.
            - When dropout_dim = 2, randomly zeroes entire channels
              (a channel is a 2D feature map).
            - When dropout_dim = 3, randomly zeroes entire channels
              (a channel is a 3D feature map).

            The value of dropout_dim should be no larger than the value of `dimensions`.
        dilation: dilation rate. Defaults to 1.
        bias: whether to have a bias term. Defaults to True.
        last_conv_only: for the last subunit, whether to use only the
            convolutional layer. Defaults to False.
        padding: controls the implicit zero-padding on both sides of every
            dimension. Defaults to None.
        prefix: optional prefix applied to registered convolution child names.

    See also:

        :py:class:`monai.networks.blocks.Convolution`

    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        strides: Sequence[int] | int = 1,
        kernel_size: Sequence[int] | int = 3,
        subunits: int = 2,
        adn_ordering: str = "NDA",
        act: tuple | str | None = "PRELU",
        norm: tuple | str | None = "INSTANCE",
        dropout: tuple | str | float | None = None,
        dropout_dim: int | None = 1,
        dilation: Sequence[int] | int = 1,
        bias: bool = True,
        last_conv_only: bool = False,
        padding: Sequence[int] | int | None = None,
        prefix: str = None,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Sequential()
        self.residual = nn.Identity()
        if not padding:
            padding = same_padding(kernel_size, dilation)
        schannels = in_channels
        sstrides = strides
        subunits = max(1, subunits)

        for su in range(subunits):
            conv_only = last_conv_only and su == (subunits - 1)
            unit = Convolution(
                self.spatial_dims,
                schannels,
                out_channels,
                strides=sstrides,
                kernel_size=kernel_size,
                adn_ordering=adn_ordering,
                act=act,
                norm=norm,
                dropout=dropout,
                dropout_dim=dropout_dim,
                dilation=dilation,
                bias=bias,
                conv_only=conv_only,
                padding=padding,
            )
            if prefix is None:
                self.conv.add_module(f"unit{su:d}", unit)
            else:
                self.conv.add_module(prefix + f"unit{su:d}", unit)
            # Only the first subunit changes resolution or the channel count.
            schannels = out_channels
            sstrides = 1

        # Project the residual when its shape does not match the main path.
        if np.prod(strides) != 1 or in_channels != out_channels:
            rkernel_size = kernel_size
            rpadding = padding

            # A 1x1 projection is sufficient when only channels must change.
            if np.prod(strides) == 1:
                rkernel_size = 1
                rpadding = 0

            conv_type = Conv[Conv.CONV, self.spatial_dims]
            self.residual = conv_type(
                in_channels,
                out_channels,
                rkernel_size,
                strides,
                rpadding,
                bias=bias,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the projected residual to the convolution path."""

        res: torch.Tensor = self.residual(x)
        cx: torch.Tensor = self.conv(x)
        return cx + res


__all__ = ["MHUNet", "MHUnet"]


class MHUNet(nn.Module):
    """U-Net whose decoder-specific paths reuse shared encoder modules.

    Each element of ``self.model`` is a complete input-to-output path. Encoder
    and bottleneck module objects are shared across those paths, while the
    upsampling modules are created independently for each decoder.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        num_decoders: int,
        channels: Sequence[int],
        strides: Sequence[int],
        kernel_size: Sequence[int] | int = 3,
        up_kernel_size: Sequence[int] | int = 3,
        num_res_units: int = 0,
        act: tuple | str = Act.PRELU,
        norm: tuple | str = Norm.INSTANCE,
        dropout: float = 0.0,
        bias: bool = True,
        adn_ordering: str = "NDA",
    ) -> None:
        super().__init__()

        if len(channels) < 2:
            raise ValueError("the length of `channels` should be no less than 2.")
        delta = len(strides) - (len(channels) - 1)
        if delta < 0:
            raise ValueError(
                "the length of `strides` should equal to `len(channels) - 1`."
            )
        if delta > 0:
            warnings.warn(
                f"`len(strides) > len(channels) - 1`, the last {delta} values "
                "of strides will not be used."
            )
        if isinstance(kernel_size, Sequence) and len(kernel_size) != spatial_dims:
            raise ValueError(
                "the length of `kernel_size` should equal to `dimensions`."
            )
        if isinstance(up_kernel_size, Sequence) and len(up_kernel_size) != spatial_dims:
            raise ValueError(
                "the length of `up_kernel_size` should equal to `dimensions`."
            )

        self.dimensions = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = channels
        self.strides = strides
        self.kernel_size = kernel_size
        self.up_kernel_size = up_kernel_size
        self.num_res_units = num_res_units
        self.act = act
        self.norm = norm
        self.dropout = dropout
        self.bias = bias
        self.adn_ordering = adn_ordering

        def _create_block(
            inc: int,
            outc: int,
            channels: Sequence[int],
            strides: Sequence[int],
            is_top: bool,
        ) -> nn.Module:
            """Assemble one complete path for each decoder."""

            down_path = []
            up_paths = []

            # Use the outer model endpoints for every complete decoder path.
            inc = self.in_channels
            outc = self.out_channels
            upc = []
            for i in range(len(self.strides)):
                if i == len(self.strides) - 1:
                    upc.append(channels[-1] + channels[-2])
                else:
                    upc.append(channels[i] * 2)

            for i, s in enumerate(strides):
                is_top = True if i == 0 else False
                down_path.append(
                    self._get_down_layer(
                        inc if is_top else self.channels[i - 1],
                        self.channels[i],
                        s,
                        is_top,
                    )
                )
                up_paths.append(
                    [
                        self._get_up_layer(
                            upc[i],
                            self.channels[i - 1] if not is_top else outc,
                            s,
                            is_top,
                            head_num=head_num,
                        )
                        for head_num in range(num_decoders)
                    ]
                )

            bottle_neck = self._get_bottom_layer(self.channels[-2], self.channels[-1])

            # Reuse down-path and bottleneck module objects across decoder paths.
            paths = []
            for k in range(num_decoders):
                subblock = bottle_neck
                for i in range(len(strides)):
                    subblock = self._get_connection_block(
                        down_path[-(i + 1)], up_paths[-(i + 1)][k], subblock
                    )
                paths.append(subblock)

            return nn.ModuleList(paths)

        self.model = _create_block(
            in_channels, out_channels, self.channels, self.strides, True
        )

    def _get_connection_block(
        self, down_path: nn.Module, up_path: nn.Module, subblock: nn.Module
    ) -> nn.Module:
        """
        Return a U-Net layer that joins the encoder and decoder through a skip
        connection.

        Args:
            down_path: encoding half of the layer
            up_path: decoding half of the layer
            subblock: block defining the next layer in the network.
        Returns:
            A sequence containing the encoder block, skip connection, and
            decoder block.
        """
        return nn.Sequential(down_path, SkipConnection(subblock), up_path)

    def _get_down_layer(
        self, in_channels: int, out_channels: int, strides: int, is_top: bool
    ) -> nn.Module:
        """
        Return the encoding portion of a U-Net layer.

        This block typically downsamples its input. Its output feeds the next
        encoder layer and later forms the corresponding decoder skip connection.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
            strides: convolution stride.
            is_top: True if this is the top block.
        """
        mod: nn.Module
        if self.num_res_units > 0:
            mod = ResidualUnit(
                self.dimensions,
                in_channels,
                out_channels,
                strides=strides,
                kernel_size=self.kernel_size,
                subunits=self.num_res_units,
                act=self.act,
                norm=self.norm,
                dropout=self.dropout,
                bias=self.bias,
                adn_ordering=self.adn_ordering,
            )
            return mod
        mod = Convolution(
            self.dimensions,
            in_channels,
            out_channels,
            strides=strides,
            kernel_size=self.kernel_size,
            act=self.act,
            norm=self.norm,
            dropout=self.dropout,
            bias=self.bias,
            adn_ordering=self.adn_ordering,
        )
        return mod

    def _get_bottom_layer(self, in_channels: int, out_channels: int) -> nn.Module:
        """
        Return the bottleneck that links the encoder and decoder paths.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
        """
        return self._get_down_layer(in_channels, out_channels, 1, False)

    def _get_up_layer(
        self,
        in_channels: int,
        out_channels: int,
        strides: int,
        is_top: bool,
        head_num: int,
    ) -> nn.Module:
        """
        Return the decoding portion of a U-Net layer.

        This block typically upsamples its input for the next decoder level.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
            strides: convolution stride.
            is_top: True if this is the top block.
            head_num: decoder index used to prefix registered child names.
        """
        conv: Convolution | nn.Sequential

        conv = Convolution(
            self.dimensions,
            in_channels,
            out_channels,
            strides=strides,
            kernel_size=self.up_kernel_size,
            act=self.act,
            norm=self.norm,
            dropout=self.dropout,
            bias=self.bias,
            conv_only=is_top and self.num_res_units == 0,
            is_transposed=True,
            adn_ordering=self.adn_ordering,
            prefix=f"UpHead{head_num}",
        )

        if self.num_res_units > 0:
            ru = ResidualUnit(
                self.dimensions,
                out_channels,
                out_channels,
                strides=1,
                kernel_size=self.kernel_size,
                subunits=1,
                act=self.act,
                norm=self.norm,
                dropout=self.dropout,
                bias=self.bias,
                last_conv_only=is_top,
                adn_ordering=self.adn_ordering,
                prefix=f"UpHead{head_num}",
            )
            conv = nn.Sequential(conv, ru)

        return conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one output tensor per decoder path."""

        out = []
        for model_i in self.model:
            out_temp = model_i(x)
            out.append(out_temp)
        return out


MHUnet = MHUNet


class MHUNet_features(nn.Module):
    """Multi-head U-Net wrapper that can expose pre-projection features.

    ``MHUNet`` produces ``feature_channels`` for each decoder. A decoder-specific
    3D transposed convolution then projects those features to ``out_channels``.
    With one decoder, outputs are returned as tensors; with multiple decoders,
    outputs are returned as lists ordered by decoder index.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        feature_channels: int,
        num_decoders: int,
        channels: Sequence[int],
        strides: Sequence[int],
        kernel_size: Sequence[int] | int = 3,
        up_kernel_size: Sequence[int] | int = 3,
        num_res_units: int = 0,
        act: tuple | str = Act.PRELU,
        norm: tuple | str = Norm.INSTANCE,
        dropout: float = 0.0,
        bias: bool = True,
        adn_ordering: str = "NDA",
    ) -> None:
        super().__init__()

        self.dimensions = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.feature_channels = feature_channels
        self.num_decoders = num_decoders
        self.channels = channels
        self.strides = strides
        self.kernel_size = kernel_size
        self.up_kernel_size = up_kernel_size
        self.num_res_units = num_res_units
        self.act = act
        self.norm = norm
        self.dropout = dropout
        self.bias = bias
        self.adn_ordering = adn_ordering

        self.model = MHUNet(
            spatial_dims,
            in_channels,
            feature_channels,
            num_decoders,
            channels,
            strides,
            kernel_size,
            up_kernel_size,
            num_res_units,
            act,
            norm,
            dropout,
            bias,
            adn_ordering,
        )

        self.UpHead_final_conv = nn.ModuleDict(
            {
                f"UpHead{i}": nn.ConvTranspose3d(
                    feature_channels, out_channels, kernel_size=1
                )
                for i in range(num_decoders)
            }
        )

    def forward(self, x: torch.Tensor, feature_out: bool = False) -> tuple:
        """Project decoder features and optionally return the features as well."""

        out = []
        feat = []

        for model_i, fc in zip(self.model.model, self.UpHead_final_conv.values()):
            out_feat = model_i(x)
            out_temp = fc(out_feat)
            out.append(out_temp)

            if feature_out:
                feat.append(out_feat)

        if feature_out:
            return (out[0], feat[0]) if self.num_decoders == 1 else (out, feat)
        return out[0] if self.num_decoders == 1 else out
