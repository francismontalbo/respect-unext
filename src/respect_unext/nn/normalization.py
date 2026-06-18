"""Normalization layers used by ResPECT-UNeXt."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from ..constants import NORM_EPS

def _valid_groups(channels, max_groups=8):
    groups = min(max_groups, int(channels))
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(groups, 1)


@tf.keras.utils.register_keras_serializable(package="respect")
class ChannelGroupNorm3D(layers.Layer):
    def __init__(self, groups=8, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.groups = int(groups)
        self.epsilon = float(epsilon)

    def build(self, input_shape):
        channels = int(input_shape[-1])
        self.groups = _valid_groups(channels, self.groups)
        self.gamma = self.add_weight(name="gamma", shape=(1, 1, 1, 1, channels), initializer="ones", trainable=True)
        self.beta = self.add_weight(name="beta", shape=(1, 1, 1, 1, channels), initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, x):
        x = tf.convert_to_tensor(x)
        shape = tf.shape(x)
        b, h, w, d = shape[0], shape[1], shape[2], shape[3]
        c = tf.shape(x)[4]
        g = tf.minimum(tf.cast(self.groups, tf.int32), c)
        xg = tf.reshape(x, (b, h, w, d, g, c // g))
        mean = tf.reduce_mean(xg, axis=(1, 2, 3, 5), keepdims=True)
        var = tf.reduce_mean(tf.square(xg - mean), axis=(1, 2, 3, 5), keepdims=True)
        xg = (xg - mean) / tf.sqrt(var + self.epsilon)
        x = tf.reshape(xg, shape)
        return x * self.gamma + self.beta

    def get_config(self):
        config = super().get_config()
        config.update({"groups": self.groups, "epsilon": self.epsilon})
        return config


def _make_norm_layer(channels, name, max_groups=8):
    groups = _valid_groups(channels, max_groups=max_groups)
    if hasattr(layers, "GroupNormalization"):
        return layers.GroupNormalization(groups=groups, axis=-1, epsilon=float(NORM_EPS), name=name)
    if tfa is not None and hasattr(tfa.layers, "GroupNormalization"):
        return tfa.layers.GroupNormalization(groups=groups, axis=-1, epsilon=float(NORM_EPS), name=name)
    return ChannelGroupNorm3D(groups=groups, epsilon=float(NORM_EPS), name=name)


def _make_token_norm_layer(dim, name):
    return layers.LayerNormalization(axis=-1, epsilon=1e-6, name=name)
