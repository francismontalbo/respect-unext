"""Response-conditioned activation used by ResPECT-UNeXt."""

from __future__ import annotations

import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package="respect")
def respect_act_tf(x):
    x = tf.convert_to_tensor(x)
    x_dtype = x.dtype
    x_float = tf.cast(x, tf.float32)
    rank = x.shape.rank
    if rank is None:
        reduce_axes = tf.range(1, tf.maximum(tf.rank(x_float), 2))
        rms = tf.sqrt(tf.reduce_mean(tf.square(x_float), axis=reduce_axes, keepdims=True) + 1e-6)
    elif rank <= 2:
        rms = tf.sqrt(tf.reduce_mean(tf.square(x_float), axis=-1, keepdims=True) + 1e-6)
    else:
        reduce_axes = tuple(range(1, rank - 1))
        rms = tf.sqrt(tf.reduce_mean(tf.square(x_float), axis=reduce_axes, keepdims=True) + 1e-6)
    rms = tf.cast(rms, x_dtype)
    gate = tf.nn.sigmoid(tf.cast(1.702, x_dtype) * x)
    boost = tf.cast(0.06, x_dtype) * tf.tanh(rms)
    floor = tf.cast(0.02, x_dtype)
    return x * (gate + boost + floor)


ResPECTAct = respect_act_tf
