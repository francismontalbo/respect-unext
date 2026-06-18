"""EfficientNeXt encoder and local feature blocks."""

from __future__ import annotations

import math

import tensorflow as tf
from tensorflow.keras import layers

from .activations import respect_act_tf
from .layers import SqueezeExcite3D
from .normalization import _make_norm_layer

@tf.keras.utils.register_keras_serializable(package="respect")
class EfficientNeXtBlock3D(layers.Layer):
    def __init__(
        self,
        filters,
        stride=1,
        kernel=(3, 3, 3),
        bottleneck_ratio=0.75,
        local_ratio=0.75,
        use_start_conv=False,
        use_se=False,
        factorize_large_kernel=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.stride = int(stride)
        self.kernel = tuple(int(v) for v in kernel)
        self.bottleneck_ratio = float(bottleneck_ratio)
        self.local_ratio = float(local_ratio)
        self.use_start_conv = bool(use_start_conv)
        self.use_se = bool(use_se)
        self.factorize_large_kernel = bool(factorize_large_kernel)

    def build(self, input_shape):
        self.in_channels = int(input_shape[-1])
        self.hidden = max(12, int(math.ceil(self.filters * self.bottleneck_ratio)))
        self.local_channels = min(self.hidden, max(8, int(math.ceil(self.hidden * self.local_ratio))))
        self.pass_channels = self.hidden - self.local_channels

        self.reduce = layers.Conv3D(self.hidden, 1, padding="same", use_bias=False, name=f"{self.name}_reduce")
        self.reduce_gn = _make_norm_layer(self.hidden, name=f"{self.name}_reduce_gn")

        if self.use_start_conv:
            start_kernel = tuple(min(v, 3) for v in self.kernel)
            self.start = layers.Conv3D(self.local_channels, start_kernel, padding="same", use_bias=False, name=f"{self.name}_start")
            self.start_gn = _make_norm_layer(self.local_channels, name=f"{self.name}_start_gn")
        else:
            self.start = None
            self.start_gn = None

        self.local_conv = None
        self.local_planar = None
        self.local_planar_gn = None
        self.local_depth = None
        self.local_depth_gn = None

        factorize = self.factorize_large_kernel and max(self.kernel[0], self.kernel[1]) > 3
        if factorize:
            planar_stride = (self.stride, self.stride, 1 if self.kernel[2] > 1 else self.stride)
            self.local_planar = layers.Conv3D(
                self.local_channels,
                (self.kernel[0], self.kernel[1], 1),
                strides=planar_stride,
                padding="same",
                use_bias=False,
                name=f"{self.name}_local_planar",
            )
            self.local_planar_gn = _make_norm_layer(self.local_channels, name=f"{self.name}_local_planar_gn")
            if self.kernel[2] > 1:
                self.local_depth = layers.Conv3D(
                    self.local_channels,
                    (1, 1, self.kernel[2]),
                    strides=(1, 1, self.stride),
                    padding="same",
                    use_bias=False,
                    name=f"{self.name}_local_depth",
                )
                self.local_depth_gn = _make_norm_layer(self.local_channels, name=f"{self.name}_local_depth_gn")
        else:
            self.local_conv = layers.Conv3D(
                self.local_channels,
                self.kernel,
                strides=self.stride,
                padding="same",
                use_bias=False,
                name=f"{self.name}_local_conv",
            )
            self.local_gn = _make_norm_layer(self.local_channels, name=f"{self.name}_local_gn")

        if self.pass_channels > 0 and self.stride > 1:
            self.pass_pool = layers.AveragePooling3D(
                pool_size=(self.stride, self.stride, self.stride),
                strides=(self.stride, self.stride, self.stride),
                padding="same",
                name=f"{self.name}_pass_pool",
            )
        else:
            self.pass_pool = None

        self.se = SqueezeExcite3D(self.hidden, se_ratio=0.25, name=f"{self.name}_se") if self.use_se else None
        self.expand = layers.Conv3D(self.filters, 1, padding="same", use_bias=False, name=f"{self.name}_expand")
        self.expand_gn = _make_norm_layer(self.filters, name=f"{self.name}_expand_gn")

        if self.stride != 1 or self.in_channels != self.filters:
            self.skip = layers.Conv3D(self.filters, 1, strides=self.stride, padding="same", use_bias=False, name=f"{self.name}_skip")
            self.skip_gn = _make_norm_layer(self.filters, name=f"{self.name}_skip_gn")
        else:
            self.skip = None
            self.skip_gn = None
        super().build(input_shape)

    def call(self, x):
        shortcut = x
        x = self.reduce(x)
        x = self.reduce_gn(x)
        x = respect_act_tf(x)

        x_local = x[..., : self.local_channels]
        x_pass = x[..., self.local_channels :] if self.pass_channels > 0 else None

        if self.start is not None:
            x_local = self.start(x_local)
            x_local = self.start_gn(x_local)
            x_local = respect_act_tf(x_local)

        if self.local_planar is not None:
            x_local = self.local_planar(x_local)
            x_local = self.local_planar_gn(x_local)
            x_local = respect_act_tf(x_local)
            if self.local_depth is not None:
                x_local = self.local_depth(x_local)
                x_local = self.local_depth_gn(x_local)
                x_local = respect_act_tf(x_local)
        else:
            x_local = self.local_conv(x_local)
            x_local = self.local_gn(x_local)
            x_local = respect_act_tf(x_local)

        if x_pass is not None:
            if self.pass_pool is not None:
                x_pass = self.pass_pool(x_pass)
            x = tf.concat([x_local, x_pass], axis=-1)
        else:
            x = x_local

        if self.se is not None:
            x = self.se(x)

        x = self.expand(x)
        x = self.expand_gn(x)

        if self.skip is not None:
            shortcut = self.skip(shortcut)
            shortcut = self.skip_gn(shortcut)

        return respect_act_tf(x + shortcut)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "filters": self.filters,
                "stride": self.stride,
                "kernel": self.kernel,
                "bottleneck_ratio": self.bottleneck_ratio,
                "local_ratio": self.local_ratio,
                "use_start_conv": self.use_start_conv,
                "use_se": self.use_se,
                "factorize_large_kernel": self.factorize_large_kernel,
            }
        )
        return config


MirrorMobileBlock3D = EfficientNeXtBlock3D
