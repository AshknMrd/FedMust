"""DynUNet variant with one shared decoder and multiple segmentation heads."""

from typing import Optional, Sequence, Union

import torch.nn as nn
from monai.networks.blocks.dynunet_block import (
    UnetBasicBlock,
    UnetResBlock,
    UnetUpBlock,
)
from monai.networks.blocks.dynunet_block import get_conv_layer


class UnetSegBlock(nn.Module):
    """Refine a head-specific feature map and project it to segmentation channels.

    ``act`` configures the activation after the final projection. Examples
    include ``("leakyrelu", {"inplace": True, "negative_slope": 0.01})`` and
    ``("softmax", {"dim": 1})``.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        act: tuple | str | None = None,
        dropout: tuple | str | float | None = None,
    ):
        super().__init__()
        self.seg_conv = get_conv_layer(
            spatial_dims,
            in_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            dropout=dropout,
            bias=True,
            act=("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
            norm="INSTANCE",
            conv_only=False,
        )
        self.final_conv = get_conv_layer(
            spatial_dims,
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            dropout=dropout,
            bias=True,
            act=act,
            norm=None,
            conv_only=False,
        )

    def forward(self, inp):
        """Convert a head-specific feature map into a segmentation output."""

        x = self.seg_conv(inp)
        return self.final_conv(x)


class UnetFeatBlock(nn.Module):
    """Create a head-specific feature map from the shared decoder output."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        dropout: tuple | str | float | None = None,
    ):
        super().__init__()
        self.feat_conv = get_conv_layer(
            spatial_dims,
            in_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            dropout=dropout,
            bias=True,
            act=("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
            norm="INSTANCE",
            conv_only=False,
        )

    def forward(self, inp):
        """Return the feature map produced for one segmentation head."""

        return self.feat_conv(inp)


class DynUNetMultiSegHead(nn.Module):
    """DynUNet with a shared encoder-decoder trunk and multiple output heads.

    The network omits deep-supervision heads. A single decoder reconstructs a
    shared full-resolution feature map, which each feature block then adapts for
    its corresponding segmentation head.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: Sequence[Union[Sequence[int], int]],
        strides: Sequence[Union[Sequence[int], int]],
        upsample_kernel_size: Sequence[Union[Sequence[int], int]],
        filters: Optional[Sequence[int]] = None,
        dropout: Optional[Union[str, float]] = None,
        norm_name: Union[tuple, str] = ("INSTANCE", {"affine": True}),
        act_name: Union[tuple, str] = (
            "leakyrelu",
            {"inplace": True, "negative_slope": 0.01},
        ),
        num_decoders: int = 1,
        act_seg_heads: tuple | str | None = None,
        res_block: bool = False,
        trans_bias: bool = False,
    ):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.upsample_kernel_size = upsample_kernel_size
        self.norm_name = norm_name
        self.act_name = act_name
        self.dropout = dropout
        self.num_decoders = num_decoders
        self.act_seg_heads = act_seg_heads
        self.conv_block = UnetResBlock if res_block else UnetBasicBlock
        self.trans_bias = trans_bias

        if filters is not None:
            self.filters = filters
            self.check_filters()
        else:
            self.filters = [
                min(2 ** (5 + i), 320 if spatial_dims == 3 else 512)
                for i in range(len(strides))
            ]

        # Only the feature and output blocks are head-specific.
        self.input_block = self.get_input_block()
        self.downsamples = self.get_downsamples()
        self.bottleneck = self.get_bottleneck()
        self.upsamples = self.get_upsamples()
        self.feat_blocks = self.get_feat_blocks(0, self.num_decoders)
        self.output_blocks = self.get_output_blocks(
            0, self.num_decoders, self.act_seg_heads
        )

        self.apply(self.initialize_weights)
        self.check_kernel_stride()

    def check_kernel_stride(self):
        """Validate kernel and stride dimensions after module construction."""

        kernels, strides = self.kernel_size, self.strides
        if len(kernels) != len(strides) or len(kernels) < 3:
            raise ValueError(
                "length of kernel_size and strides should be the same, "
                "and no less than 3."
            )

        for idx, k_i in enumerate(kernels):
            kernel, stride = k_i, strides[idx]
            if not isinstance(kernel, int) and len(kernel) != self.spatial_dims:
                raise ValueError(
                    f"length of kernel_size in block {idx} should be the same "
                    "as spatial_dims."
                )
            if not isinstance(stride, int) and len(stride) != self.spatial_dims:
                raise ValueError(
                    f"length of stride in block {idx} should be the same "
                    "as spatial_dims."
                )

    def check_filters(self):
        """Validate and trim the configured filter sequence."""

        if len(self.filters) < len(self.strides):
            raise ValueError(
                "length of filters should be no less than the length of strides."
            )
        else:
            self.filters = self.filters[: len(self.strides)]

    def forward(self, x, feature_out=False):
        """Run all segmentation heads and optionally return their feature maps.

        A single head returns tensors directly. Multiple heads return lists
        ordered by head index.
        """

        down_outs = []
        out = self.input_block(x)
        down_outs.append(out)

        for downsample in self.downsamples:
            out = downsample(out)
            down_outs.append(out)

        out = self.bottleneck(out)
        for idx, upsample in enumerate(self.upsamples):
            skip = down_outs[-(idx + 1)]
            out = upsample(out, skip)

        out_upsample = out
        out_final = []
        out_features = [] if feature_out else None
        for feat_block, output_block in zip(self.feat_blocks, self.output_blocks):
            out = feat_block(out_upsample)
            if feature_out:
                out_features.append(out)
            out = output_block(out)
            out_final.append(out)

        if feature_out:
            return (
                (out_final[0], out_features[0])
                if self.num_decoders == 1
                else (out_final, out_features)
            )
        return out_final[0] if self.num_decoders == 1 else out_final

    def get_input_block(self):
        """Build the first encoder block."""

        return self.conv_block(
            self.spatial_dims,
            self.in_channels,
            self.filters[0],
            self.kernel_size[0],
            self.strides[0],
            self.norm_name,
            self.act_name,
            dropout=self.dropout,
        )

    def get_bottleneck(self):
        """Build the shared bottleneck block."""

        return self.conv_block(
            self.spatial_dims,
            self.filters[-2],
            self.filters[-1],
            self.kernel_size[-1],
            self.strides[-1],
            self.norm_name,
            self.act_name,
            dropout=self.dropout,
        )

    def get_output_blocks(
        self, idx: int, num_decoders: int, act_seg_heads: tuple | str
    ):
        """Build one segmentation output block per head."""

        self.output_blocks = nn.ModuleList()
        for _ in range(num_decoders):
            self.output_blocks.append(
                UnetSegBlock(
                    self.spatial_dims,
                    self.filters[idx],
                    self.out_channels,
                    act=act_seg_heads,
                    dropout=self.dropout,
                )
            )
        return self.output_blocks

    def get_feat_blocks(self, idx: int, num_decoders: int):
        """Build one feature-adaptation block per head."""

        self.feat_blocks = nn.ModuleList()
        for _ in range(num_decoders):
            self.feat_blocks.append(
                UnetFeatBlock(
                    self.spatial_dims, self.filters[idx], dropout=self.dropout
                )
            )
        return self.feat_blocks

    def get_downsamples(self):
        """Build the encoder blocks between the input and bottleneck."""

        inp, out = self.filters[:-2], self.filters[1:-1]
        strides, kernel_size = self.strides[1:-1], self.kernel_size[1:-1]
        return self.get_module_list(inp, out, kernel_size, strides, self.conv_block)

    def get_upsamples(self):
        """Build the single decoder's upsampling path."""

        inp, out = self.filters[1:][::-1], self.filters[:-1][::-1]
        strides, kernel_size = self.strides[1:][::-1], self.kernel_size[1:][::-1]
        upsample_kernel_size = self.upsample_kernel_size[::-1]
        return self.get_module_list(
            inp, out, kernel_size, strides, UnetUpBlock, upsample_kernel_size
        )

    def get_module_list(
        self,
        in_channels: list[int],
        out_channels: list[int],
        kernel_size: Sequence[Union[Sequence[int], int]],
        strides: Sequence[Union[Sequence[int], int]],
        conv_block: nn.Module,
        upsample_kernel_size: Optional[Sequence[Union[Sequence[int], int]]] = None,
        trans_bias: bool = False,
    ):
        """Build a sequence of encoder or decoder blocks from parallel specs."""

        layers = []
        if upsample_kernel_size is not None:
            for in_c, out_c, kernel, stride, up_kernel in zip(
                in_channels, out_channels, kernel_size, strides, upsample_kernel_size
            ):
                params = {
                    "spatial_dims": self.spatial_dims,
                    "in_channels": in_c,
                    "out_channels": out_c,
                    "kernel_size": kernel,
                    "stride": stride,
                    "norm_name": self.norm_name,
                    "act_name": self.act_name,
                    "dropout": self.dropout,
                    "upsample_kernel_size": up_kernel,
                    "trans_bias": trans_bias,
                }
                layer = conv_block(**params)
                layers.append(layer)
        else:
            for in_c, out_c, kernel, stride in zip(
                in_channels, out_channels, kernel_size, strides
            ):
                params = {
                    "spatial_dims": self.spatial_dims,
                    "in_channels": in_c,
                    "out_channels": out_c,
                    "kernel_size": kernel,
                    "stride": stride,
                    "norm_name": self.norm_name,
                    "act_name": self.act_name,
                    "dropout": self.dropout,
                }
                layer = conv_block(**params)
                layers.append(layer)
        return nn.ModuleList(layers)

    @staticmethod
    def initialize_weights(module):
        """Initialize 2D and 3D convolution weights with Kaiming normal values."""

        if isinstance(
            module,
            (nn.Conv3d, nn.Conv2d, nn.ConvTranspose3d, nn.ConvTranspose2d),
        ):
            module.weight = nn.init.kaiming_normal_(module.weight, a=0.01)
            if module.bias is not None:
                module.bias = nn.init.constant_(module.bias, 0)


DynUNetMultiSegHead = DynUNetMultiSegHead
