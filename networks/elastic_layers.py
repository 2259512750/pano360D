import torch
import torch.nn as nn
import torch.nn.functional as F


class ElasticLinear(nn.Linear):
    """Linear layer with AutoFormer-style prefix weight sharing.

    Active subnet weights are always sliced from the largest supernet tensor.
    """

    def forward(self, input, active_out_features=None, active_in_features=None):
        out_features = int(active_out_features or self.out_features)
        in_features = int(active_in_features or self.in_features)

        if in_features > self.in_features or out_features > self.out_features:
            raise ValueError(
                f"ElasticLinear got active shape ({out_features}, {in_features}) larger than "
                f"super shape ({self.out_features}, {self.in_features})."
            )

        weight = self.weight[:out_features, :in_features]
        bias = self.bias[:out_features] if self.bias is not None else None
        return F.linear(input, weight, bias)


class ElasticConv2d(nn.Conv2d):
    """Conv2d with prefix channel slicing.

    Supported cases:
    1) standard convolution (groups = 1)
    2) depthwise convolution (groups = in_channels = out_channels)
    """

    def forward(
        self,
        input,
        active_out_channels=None,
        active_in_channels=None,
        active_groups=None,
    ):
        out_channels = int(active_out_channels or self.out_channels)
        in_channels = int(active_in_channels or self.in_channels)
        groups = int(active_groups or self.groups)

        if out_channels > self.out_channels or in_channels > self.in_channels:
            raise ValueError(
                f"ElasticConv2d got active channels out={out_channels}, in={in_channels} larger than "
                f"super out={self.out_channels}, in={self.in_channels}."
            )

        if self.groups == 1:
            if groups != 1:
                raise ValueError("Standard ElasticConv2d expects active_groups=1.")
            filters = self.weight[:out_channels, :in_channels, :, :]
            actual_groups = 1
        elif self.groups == self.in_channels == self.out_channels:
            # Depthwise convolution.
            if not (groups == in_channels == out_channels):
                raise ValueError(
                    "Depthwise ElasticConv2d requires active_groups == active_in_channels == active_out_channels."
                )
            filters = self.weight[:out_channels, :, :, :]
            actual_groups = groups
        else:
            raise NotImplementedError(
                "ElasticConv2d currently supports only standard or depthwise convolution."
            )

        bias = self.bias[:out_channels] if self.bias is not None else None
        return F.conv2d(
            input,
            filters,
            bias,
            self.stride,
            self.padding,
            self.dilation,
            actual_groups,
        )


class ElasticLayerNorm(nn.LayerNorm):
    """LayerNorm with feature-prefix slicing on the last dimension."""

    def forward(self, input, active_features=None):
        features = int(active_features or self.normalized_shape[0])
        if features > self.normalized_shape[0]:
            raise ValueError(
                f"ElasticLayerNorm got active_features={features} larger than super_features={self.normalized_shape[0]}."
            )

        weight = self.weight[:features] if self.weight is not None else None
        bias = self.bias[:features] if self.bias is not None else None
        return F.layer_norm(input, (features,), weight, bias, self.eps)
