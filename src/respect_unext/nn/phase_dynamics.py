"""Phase-Dynamics Stem for triphasic P0, P1, and P2 inputs."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .activations import respect_act_tf
from .normalization import _make_norm_layer

@tf.keras.utils.register_keras_serializable(package="respect")
class PhaseDynamicsStem3D(layers.Layer):
    def __init__(self, filters, code_dim=32, dynamics_scale=0.30, **kwargs):
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.code_dim = int(code_dim)
        self.dynamics_scale = float(dynamics_scale)

    def build(self, input_shape):
        self.prompt_hidden = layers.Dense(max(24, 2 * self.filters), activation=respect_act_tf, name=f"{self.name}_prompt_hidden")
        self.prompt_logits = layers.Dense(6, name=f"{self.name}_prompt_logits")
        self.skip = layers.Conv3D(self.filters, 1, padding="same", use_bias=False, name=f"{self.name}_skip")
        self.skip_gn = _make_norm_layer(self.filters, name=f"{self.name}_skip_gn")
        self.conv1 = layers.Conv3D(self.filters, (3, 3, 1), padding="same", use_bias=False, name=f"{self.name}_conv1")
        self.gn1 = _make_norm_layer(self.filters, name=f"{self.name}_gn1")
        self.conv2 = layers.Conv3D(self.filters, (3, 3, 1), padding="same", use_bias=False, name=f"{self.name}_conv2")
        self.gn2 = _make_norm_layer(self.filters, name=f"{self.name}_gn2")
        self.conv3 = layers.Conv3D(self.filters, (1, 1, 3), padding="same", use_bias=False, name=f"{self.name}_conv3")
        self.gn3 = _make_norm_layer(self.filters, name=f"{self.name}_gn3")
        self.mod = layers.Dense(2 * self.filters, name=f"{self.name}_mod")
        self.code = layers.Dense(self.code_dim, activation=respect_act_tf, name=f"{self.name}_code")
        super().build(input_shape)

    def call(self, x):
        p0 = x[..., 0:1]
        p1 = x[..., 1:2]
        p2 = x[..., 2:3]
        d01 = p1 - p0
        d12 = p2 - p1
        d02 = p2 - p0

        dynamics = tf.concat([p0, p1, p2, d01, d12, d02], axis=-1)
        dynamics_desc = tf.concat(
            [
                tf.reduce_mean(tf.concat([p0, p1, p2], axis=-1), axis=(1, 2, 3)),
                tf.reduce_mean(tf.abs(tf.concat([d01, d12, d02], axis=-1)), axis=(1, 2, 3)),
            ],
            axis=-1,
        )
        phase_weights = tf.nn.softmax(self.prompt_logits(self.prompt_hidden(dynamics_desc)), axis=-1)
        dynamics = dynamics * (1.0 + self.dynamics_scale * phase_weights[:, None, None, None, :])

        shortcut = self.skip(dynamics)
        shortcut = self.skip_gn(shortcut)

        y = self.conv1(dynamics)
        y = self.gn1(y)
        y = respect_act_tf(y)
        y = self.conv2(y)
        y = self.gn2(y)
        y = respect_act_tf(y)
        y = self.conv3(y)
        y = self.gn3(y)
        y = respect_act_tf(y + shortcut)

        pooled = tf.reduce_mean(y, axis=(1, 2, 3))
        code_inputs = tf.concat([dynamics_desc, phase_weights, pooled], axis=-1)
        scale, shift = tf.split(self.mod(code_inputs), 2, axis=-1)
        y = y * (1.0 + 0.10 * tf.nn.tanh(scale)[:, None, None, None, :]) + 0.05 * tf.nn.tanh(shift)[:, None, None, None, :]
        phase_code = self.code(code_inputs)
        return y, phase_code

    def get_config(self):
        config = super().get_config()
        config.update({"filters": self.filters, "code_dim": self.code_dim, "dynamics_scale": self.dynamics_scale})
        return config


PhasePromptStem3D = PhaseDynamicsStem3D
