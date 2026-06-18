"""Training loss helpers for ResPECT-UNeXt experiments."""

from __future__ import annotations

import tensorflow as tf


def dice_loss(y_true, y_pred, eps: float = 1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    axes = tuple(range(1, len(y_pred.shape)))
    inter = tf.reduce_sum(y_true * y_pred, axis=axes)
    denom = tf.reduce_sum(y_true + y_pred, axis=axes)
    return 1.0 - tf.reduce_mean((2.0 * inter + eps) / (denom + eps))


def tversky_loss(y_true, y_pred, alpha: float = 0.60, beta: float = 0.40, eps: float = 1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    axes = tuple(range(1, len(y_pred.shape)))
    tp = tf.reduce_sum(y_true * y_pred, axis=axes)
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=axes)
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
    return 1.0 - tf.reduce_mean((tp + eps) / (tp + alpha * fp + beta * fn + eps))


def balanced_binary_crossentropy(y_true, logits, max_pos_weight: float = 6.0):
    y_true = tf.cast(y_true, tf.float32)
    logits = tf.cast(logits, tf.float32)
    n_pos = tf.reduce_sum(y_true)
    n_neg = tf.reduce_sum(1.0 - y_true)
    pos_weight = tf.clip_by_value(n_neg / (n_pos + 1.0), 1.0, max_pos_weight)
    loss = tf.nn.weighted_cross_entropy_with_logits(y_true, logits, pos_weight=pos_weight)
    return tf.reduce_mean(loss)


def boundary_weighted_bce(y_true, logits, boundary_weight: float = 2.0):
    y_true = tf.cast(y_true, tf.float32)
    logits = tf.cast(logits, tf.float32)
    pooled_min = -tf.nn.max_pool3d(-y_true, ksize=3, strides=1, padding="SAME")
    pooled_max = tf.nn.max_pool3d(y_true, ksize=3, strides=1, padding="SAME")
    boundary = tf.cast(tf.not_equal(pooled_min, pooled_max), tf.float32)
    weights = 1.0 + boundary_weight * boundary
    loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits)
    return tf.reduce_sum(loss * weights) / (tf.reduce_sum(weights) + 1e-6)


def respect_unext_segmentation_loss(y_true, logits):
    prob = tf.nn.sigmoid(logits)
    return (
        0.50 * dice_loss(y_true, prob)
        + 0.30 * tversky_loss(y_true, prob, alpha=0.60, beta=0.40)
        + 0.15 * balanced_binary_crossentropy(y_true, logits)
        + 0.05 * boundary_weighted_bce(y_true, logits)
    )

