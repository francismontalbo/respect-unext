"""Shared lightweight layers."""

from __future__ import annotations

import math

import tensorflow as tf
from tensorflow.keras import layers

from .activations import respect_act_tf
from .normalization import _make_norm_layer

def project_features(x, filters, name, activate=True):
    x = layers.Conv3D(filters, 1, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = _make_norm_layer(filters, name=f"{name}_gn")(x)
    if activate:
        x = respect_act_tf(x)
    return x


@tf.keras.utils.register_keras_serializable(package="respect")
class SqueezeExcite3D(layers.Layer):
    def __init__(self, channels, se_ratio=0.25, **kwargs):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.se_ratio = float(se_ratio)
        self.hidden = max(8, int(math.ceil(self.channels * self.se_ratio)))

    def build(self, input_shape):
        self.fc1 = layers.Dense(self.hidden, activation=respect_act_tf, name=f"{self.name}_fc1")
        self.fc2 = layers.Dense(self.channels, activation="sigmoid", name=f"{self.name}_fc2")
        super().build(input_shape)

    def call(self, x):
        se = tf.reduce_mean(x, axis=(1, 2, 3))
        se = self.fc1(se)
        se = self.fc2(se)
        return x * se[:, None, None, None, :]

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels, "se_ratio": self.se_ratio})
        return config


@tf.keras.utils.register_keras_serializable(package="respect")
class GlobalResponseNorm3D(layers.Layer):
    def build(self, input_shape):
        channels = int(input_shape[-1])
        self.gamma = self.add_weight(
            name="gamma",
            shape=(1, 1, 1, 1, channels),
            initializer="zeros",
            trainable=True,
        )
        self.beta = self.add_weight(
            name="beta",
            shape=(1, 1, 1, 1, channels),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        gx = tf.sqrt(tf.reduce_sum(tf.square(x), axis=(1, 2, 3), keepdims=True) + 1e-6)
        nx = gx / (tf.reduce_mean(gx, axis=-1, keepdims=True) + 1e-6)
        return x + self.gamma * (x * nx) + self.beta


@tf.keras.utils.register_keras_serializable(package="respect")
class CascadedChunkFFN(layers.Layer):
    def __init__(self, dim, ff_ratio=2.0, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.ff_ratio = float(ff_ratio)
        self.hidden = max(self.dim, int(math.ceil(self.dim * self.ff_ratio)))
        self.out1 = max(8, self.dim // 2)
        self.out2 = self.dim - self.out1

    def build(self, input_shape):
        self.expand = layers.Dense(self.hidden, activation=respect_act_tf, name=f"{self.name}_expand")
        self.chunk1 = layers.Dense(self.out1, activation=respect_act_tf, name=f"{self.name}_chunk1")
        self.chunk2 = layers.Dense(self.out2, activation=respect_act_tf, name=f"{self.name}_chunk2")
        self.project = layers.Dense(self.dim, name=f"{self.name}_project")
        super().build(input_shape)

    def call(self, x):
        h = self.expand(x)
        split1 = self.hidden // 2
        h1 = h[..., :split1]
        h2 = h[..., split1:]
        y1 = self.chunk1(h1)
        y2 = self.chunk2(tf.concat([h2, y1], axis=-1))
        return self.project(tf.concat([y1, y2], axis=-1))

    def get_config(self):
        config = super().get_config()
        config.update({"dim": self.dim, "ff_ratio": self.ff_ratio})
        return config
