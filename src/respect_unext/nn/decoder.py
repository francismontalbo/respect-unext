"""Decoder, skip gating, and residual attention."""

from __future__ import annotations

import math

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from .activations import respect_act_tf
from ..constants import (
    STAGE_CAM_REFINER_INIT,
    STAGE_CAM_REFINER_REDUCTION,
    STAGE_CAM_REFINER_SPATIAL_KERNEL,
    USE_STAGE_CAM_REFINER,
)
from .efficientnext import EfficientNeXtBlock3D
from .layers import project_features
from .normalization import _make_norm_layer

@tf.keras.utils.register_keras_serializable(package="respect")
class StageResidualAttention3D(layers.Layer):
    def __init__(
        self,
        channels,
        context_scale=0.10,
        mix_init=0.12,
        use_refine_gate=None,
        refine_init=None,
        refine_reduction=None,
        spatial_kernel=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.context_scale = float(context_scale)
        self.mix_init = float(mix_init)
        self.use_refine_gate = bool(USE_STAGE_CAM_REFINER if use_refine_gate is None else use_refine_gate)
        self.refine_init = float(STAGE_CAM_REFINER_INIT if refine_init is None else refine_init)
        self.refine_reduction = int(STAGE_CAM_REFINER_REDUCTION if refine_reduction is None else refine_reduction)
        self.spatial_kernel = tuple(int(v) for v in (STAGE_CAM_REFINER_SPATIAL_KERNEL if spatial_kernel is None else spatial_kernel))

    def build(self, input_shape):
        self.source_norm = _make_norm_layer(self.channels, name=f"{self.name}_norm")
        self.context_proj = layers.Dense(self.channels, use_bias=False, name=f"{self.name}_context_proj")
        self.query = self.add_weight(
            name="query",
            shape=(self.channels,),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        mix_init = float(np.clip(self.mix_init, 1e-4, 1.0 - 1e-4))
        self.mix_logit = self.add_weight(
            name="mix_logit",
            shape=(),
            initializer=tf.keras.initializers.Constant(np.log(mix_init / (1.0 - mix_init))),
            trainable=True,
        )
        if self.use_refine_gate:
            hidden = max(8, int(math.ceil(self.channels / max(1, self.refine_reduction))))
            self.cab_reduce = layers.Dense(hidden, use_bias=False, name=f"{self.name}_cab_reduce")
            self.cab_expand = layers.Dense(
                self.channels,
                use_bias=True,
                kernel_initializer="zeros",
                bias_initializer="zeros",
                name=f"{self.name}_cab_expand",
            )
            self.sab_conv = layers.Conv3D(
                1,
                self.spatial_kernel,
                padding="same",
                use_bias=True,
                kernel_initializer="zeros",
                bias_initializer="zeros",
                name=f"{self.name}_sab_conv",
            )
            refine_init = float(np.clip(self.refine_init, 1e-4, 1.0 - 1e-4))
            self.refine_logit = self.add_weight(
                name="refine_logit",
                shape=(),
                initializer=tf.keras.initializers.Constant(np.log(refine_init / (1.0 - refine_init))),
                trainable=True,
            )
        else:
            self.cab_reduce = None
            self.cab_expand = None
            self.sab_conv = None
            self.refine_logit = None
        super().build(input_shape)

    def call(self, inputs):
        if not isinstance(inputs, (list, tuple)) or len(inputs) not in (2, 3):
            raise ValueError("StageResidualAttention3D expects [prev, current] or [prev, current, context].")
        prev = inputs[0]
        current = inputs[1]
        context = inputs[2] if len(inputs) == 3 else None

        prev_desc = tf.reduce_mean(self.source_norm(prev), axis=(1, 2, 3))
        curr_desc = tf.reduce_mean(self.source_norm(current), axis=(1, 2, 3))
        stacked_desc = tf.stack([prev_desc, curr_desc], axis=0)

        query = tf.cast(self.query[None, :], stacked_desc.dtype)
        if context is not None:
            query = query + self.context_scale * tf.tanh(self.context_proj(context))
        logits = tf.einsum("nbc,bc->nb", stacked_desc, query) / tf.cast(math.sqrt(float(self.channels)), stacked_desc.dtype)
        weights = tf.nn.softmax(logits, axis=0)
        prev_w = weights[0][:, None, None, None, None]
        curr_w = weights[1][:, None, None, None, None]
        fused = prev * prev_w + current * curr_w
        mix = tf.nn.sigmoid(tf.cast(self.mix_logit, fused.dtype))
        mixed = current + mix * (fused - current)

        if not self.use_refine_gate:
            return mixed

        avg_desc = tf.reduce_mean(mixed, axis=(1, 2, 3))
        max_desc = tf.reduce_max(mixed, axis=(1, 2, 3))
        channel_logits = self.cab_expand(respect_act_tf(self.cab_reduce(avg_desc)))
        channel_logits = channel_logits + self.cab_expand(respect_act_tf(self.cab_reduce(max_desc)))
        channel_gate = 0.75 + 0.50 * tf.nn.sigmoid(channel_logits)[:, None, None, None, :]

        spatial_stats = tf.concat(
            [
                tf.reduce_mean(mixed, axis=-1, keepdims=True),
                tf.reduce_max(mixed, axis=-1, keepdims=True),
            ],
            axis=-1,
        )
        spatial_gate = 0.75 + 0.50 * tf.nn.sigmoid(self.sab_conv(spatial_stats))

        refined = mixed * channel_gate * spatial_gate
        refine = tf.nn.sigmoid(tf.cast(self.refine_logit, mixed.dtype))
        return mixed + refine * (refined - mixed)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "channels": self.channels,
                "context_scale": self.context_scale,
                "mix_init": self.mix_init,
                "use_refine_gate": self.use_refine_gate,
                "refine_init": self.refine_init,
                "refine_reduction": self.refine_reduction,
                "spatial_kernel": self.spatial_kernel,
            }
        )
        return config


def downsample_project(x, filters, name):
    x = layers.AveragePooling3D(pool_size=(2, 2, 2), strides=(2, 2, 2), padding="same", name=f"{name}_pool")(x)
    x = project_features(x, filters, name=f"{name}_proj")
    return x


def upsample_project(x, filters, name):
    x = layers.UpSampling3D(size=(2, 2, 2), name=f"{name}_up")(x)
    x = project_features(x, filters, name=f"{name}_proj")
    return x


class AttentionGate3D(layers.Layer):
    def __init__(self, num_filters, **kwargs):
        super().__init__(**kwargs)
        self.num_filters = int(num_filters)

    def build(self, input_shape):
        self.wg = layers.Conv3D(self.num_filters, 1, padding="same", use_bias=False, name=f"{self.name}_wg")
        self.ws = layers.Conv3D(self.num_filters, 1, padding="same", use_bias=False, name=f"{self.name}_ws")
        self.psi = layers.Conv3D(1, 1, padding="same", activation="sigmoid", name=f"{self.name}_psi")
        self.skip_proj = layers.Conv3D(self.num_filters, 1, padding="same", use_bias=False, name=f"{self.name}_skip_proj")
        self.skip_gn = _make_norm_layer(self.num_filters, name=f"{self.name}_skip_gn")
        self.channel = layers.Dense(self.num_filters, activation="sigmoid", name=f"{self.name}_channel")
        super().build(input_shape)

    def call(self, inputs):
        g, s, bridge_code = inputs
        fused = tf.nn.relu(self.wg(g) + self.ws(s))
        spatial_gate = 0.50 + 0.50 * self.psi(fused)
        skip = self.skip_proj(s)
        skip = self.skip_gn(skip)
        skip = skip * spatial_gate
        if bridge_code is not None:
            skip = skip * (0.50 + 0.50 * self.channel(bridge_code)[:, None, None, None, :])
        return skip

    def get_config(self):
        config = super().get_config()
        config.update({"num_filters": self.num_filters})
        return config


def decoder_stage(x, skip, bridge_code, filters, kernel=(3, 3, 3), use_start_conv=False, use_se=False, bottleneck_ratio=0.75, local_ratio=0.75, name="decoder"):
    x = layers.UpSampling3D(size=(2, 2, 2), name=f"{name}_up")(x)
    x = project_features(x, filters, name=f"{name}_up_proj")
    skip = AttentionGate3D(filters, name=f"{name}_attn")([x, skip, bridge_code])
    x = layers.Concatenate(name=f"{name}_concat")([x, skip])
    x = EfficientNeXtBlock3D(
        filters,
        stride=1,
        kernel=kernel,
        bottleneck_ratio=bottleneck_ratio,
        local_ratio=local_ratio,
        use_start_conv=use_start_conv,
        use_se=use_se,
        factorize_large_kernel=True,
        name=f"{name}_block",
    )(x)
    return x
