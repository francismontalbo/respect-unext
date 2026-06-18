"""ResPE-CCTT Semantic Bridge."""

from __future__ import annotations

import math

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from .activations import respect_act_tf
from ..constants import ATTN_RES_MIX_INIT, ATTN_RES_PHASE_SCALE, USE_ATTN_RES_BRIDGE
from .efficientnext import EfficientNeXtBlock3D
from .layers import CascadedChunkFFN
from .normalization import _make_norm_layer, _make_token_norm_layer

@tf.keras.utils.register_keras_serializable(package="respect")
class PhaseAttnResidualSelector(layers.Layer):
    def __init__(self, dim, phase_scale=0.10, mix_init=0.15, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.phase_scale = float(phase_scale)
        self.mix_init = float(mix_init)

    def build(self, input_shape):
        self.norm = _make_token_norm_layer(self.dim, name=f"{self.name}_ln")
        self.phase_proj = layers.Dense(self.dim, use_bias=False, name=f"{self.name}_phase_proj")
        self.query = self.add_weight(
            name="query",
            shape=(self.dim,),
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
        super().build(input_shape)

    def call(self, states, phase_code):
        if not isinstance(states, (list, tuple)) or len(states) == 0:
            raise ValueError("PhaseAttnResidualSelector expects a non-empty list of states.")
        if len(states) == 1:
            return states[0]
        stacked = tf.stack(states, axis=0)
        keys = self.norm(stacked)
        phase_delta = self.phase_scale * tf.tanh(self.phase_proj(phase_code))
        query = tf.cast(self.query[None, :], keys.dtype) + tf.cast(phase_delta, keys.dtype)
        logits = tf.einsum("nbtd,bd->nbt", keys, query) / tf.cast(math.sqrt(float(self.dim)), keys.dtype)
        weights = tf.nn.softmax(logits, axis=0)
        mixed = tf.reduce_sum(stacked * weights[..., None], axis=0)
        mix = tf.nn.sigmoid(tf.cast(self.mix_logit, mixed.dtype))
        return states[-1] + mix * (mixed - states[-1])

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "dim": self.dim,
                "phase_scale": self.phase_scale,
                "mix_init": self.mix_init,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="respect")
class DenseSemanticMixer3D(layers.Layer):
    def __init__(
        self,
        channels,
        token_dim=64,
        num_heads=1,
        ff_ratio=2.0,
        layer_scale_init=1e-4,
        use_attention_residual=True,
        attention_residual_phase_scale=0.10,
        attention_residual_mix_init=0.15,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.token_dim = int(token_dim)
        self.num_heads = int(num_heads)
        self.ff_ratio = float(ff_ratio)
        self.layer_scale_init = float(layer_scale_init)
        self.use_attention_residual = bool(use_attention_residual)
        self.attention_residual_phase_scale = float(attention_residual_phase_scale)
        self.attention_residual_mix_init = float(attention_residual_mix_init)

    def build(self, input_shape):
        x_shape = input_shape[0]
        spatial = tuple(int(v) for v in x_shape[1:4])
        if any(v is None for v in spatial):
            raise ValueError("DenseSemanticMixer3D requires static spatial dimensions.")

        self.cpe = layers.Conv3D(self.channels, (3, 3, 1), padding="same", use_bias=False, name=f"{self.name}_cpe")
        self.cpe_gn = _make_norm_layer(self.channels, name=f"{self.name}_cpe_gn")

        pool_size = tuple(max(1, v // 2) for v in spatial)
        pooled_spatial = tuple(int(math.ceil(v / p)) for v, p in zip(spatial, pool_size))
        self.pool = layers.AveragePooling3D(pool_size=pool_size, strides=pool_size, padding="same", name=f"{self.name}_pool")
        self.num_regions = int(pooled_spatial[0] * pooled_spatial[1] * pooled_spatial[2])

        self.region_proj = layers.Dense(self.token_dim, use_bias=False, name=f"{self.name}_region_proj")
        self.proto_proj = layers.Dense(self.token_dim, use_bias=False, name=f"{self.name}_proto_proj")
        self.lesion_proj = layers.Dense(self.token_dim, use_bias=False, name=f"{self.name}_lesion_proj")
        self.phase_proj = layers.Dense(self.token_dim, use_bias=False, name=f"{self.name}_phase_proj")

        self.ln0 = _make_token_norm_layer(self.token_dim, name=f"{self.name}_ln0")
        self.pre_ffn = CascadedChunkFFN(self.token_dim, ff_ratio=max(1.5, self.ff_ratio), name=f"{self.name}_pre_ffn")
        self.pre_gamma = self.add_weight(
            name=f"{self.name}_pre_gamma",
            shape=(self.token_dim,),
            initializer=tf.keras.initializers.Constant(self.layer_scale_init),
            trainable=True,
        )

        self.ln1 = _make_token_norm_layer(self.token_dim, name=f"{self.name}_ln1")
        self.attn = layers.MultiHeadAttention(
            num_heads=max(1, self.num_heads),
            key_dim=max(8, self.token_dim // max(1, self.num_heads)),
            dropout=0.0,
            name=f"{self.name}_attn",
        )
        self.attn_gamma = self.add_weight(
            name=f"{self.name}_attn_gamma",
            shape=(self.token_dim,),
            initializer=tf.keras.initializers.Constant(self.layer_scale_init),
            trainable=True,
        )

        self.ln2 = _make_token_norm_layer(self.token_dim, name=f"{self.name}_ln2")
        self.ffn = CascadedChunkFFN(self.token_dim, ff_ratio=self.ff_ratio, name=f"{self.name}_ffn")
        self.ff_gate = layers.Dense(self.token_dim, activation="sigmoid", name=f"{self.name}_ff_gate")
        self.ff_gamma = self.add_weight(
            name=f"{self.name}_ff_gamma",
            shape=(self.token_dim,),
            initializer=tf.keras.initializers.Constant(self.layer_scale_init),
            trainable=True,
        )

        if self.use_attention_residual:
            self.attn_res_attn = PhaseAttnResidualSelector(
                self.token_dim,
                phase_scale=self.attention_residual_phase_scale,
                mix_init=self.attention_residual_mix_init,
                name=f"{self.name}_attn_res_attn",
            )
            self.attn_res_ffn = PhaseAttnResidualSelector(
                self.token_dim,
                phase_scale=self.attention_residual_phase_scale,
                mix_init=self.attention_residual_mix_init,
                name=f"{self.name}_attn_res_ffn",
            )
        else:
            self.attn_res_attn = None
            self.attn_res_ffn = None

        self.bridge_code = layers.Dense(max(48, self.channels), activation=respect_act_tf, name=f"{self.name}_bridge_code")
        self.scale = layers.Dense(self.channels, activation="sigmoid", name=f"{self.name}_scale")
        self.shift = layers.Dense(self.channels, activation="tanh", name=f"{self.name}_shift")
        super().build(input_shape)

    def call(self, inputs):
        x, prototype_tokens, lesion_token, phase_code = inputs
        cpe = self.cpe(x)
        cpe = self.cpe_gn(cpe)
        x = x + cpe

        pooled = self.pool(x)
        region_tokens = tf.reshape(pooled, (-1, self.num_regions, self.channels))
        region_tokens = self.region_proj(region_tokens)
        prototype_tokens = self.proto_proj(prototype_tokens)
        lesion_token = self.lesion_proj(lesion_token)[:, None, :]
        phase_token = self.phase_proj(phase_code)[:, None, :]

        seq0 = tf.concat([lesion_token, region_tokens, prototype_tokens, phase_token], axis=1)
        seq1 = seq0 + self.pre_ffn(self.ln0(seq0)) * self.pre_gamma[None, None, :]

        attn_base = self.attn_res_attn([seq0, seq1], phase_code) if self.attn_res_attn is not None else seq1
        attn_in = self.ln1(attn_base)
        seq2 = attn_base + self.attn(attn_in, attn_in) * self.attn_gamma[None, None, :]

        phase_gate = self.ff_gate(tf.concat([phase_code, tf.squeeze(lesion_token, axis=1)], axis=-1))[:, None, :]
        ffn_base = self.attn_res_ffn([seq0, seq1, seq2], phase_code) if self.attn_res_ffn is not None else seq2
        seq = ffn_base + self.ffn(self.ln2(ffn_base)) * phase_gate * self.ff_gamma[None, None, :]

        lesion_token = seq[:, 0, :]
        region_tokens = seq[:, 1 : 1 + self.num_regions, :]
        prototype_tokens = seq[:, 1 + self.num_regions : -1, :]
        phase_token = seq[:, -1, :]

        bridge_code = self.bridge_code(
            tf.concat(
                [
                    lesion_token,
                    tf.reduce_mean(region_tokens, axis=1),
                    tf.reduce_mean(prototype_tokens, axis=1),
                    phase_token,
                    phase_code,
                ],
                axis=-1,
            )
        )
        scale = 1.0 + 0.15 * self.scale(bridge_code)[:, None, None, None, :]
        shift = 0.05 * self.shift(bridge_code)[:, None, None, None, :]
        x = x * scale + shift
        return x, bridge_code

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "channels": self.channels,
                "token_dim": self.token_dim,
                "num_heads": self.num_heads,
                "ff_ratio": self.ff_ratio,
                "layer_scale_init": self.layer_scale_init,
                "use_attention_residual": self.use_attention_residual,
                "attention_residual_phase_scale": self.attention_residual_phase_scale,
                "attention_residual_mix_init": self.attention_residual_mix_init,
            }
        )
        return config


LiteTokenMixer3D = DenseSemanticMixer3D



@tf.keras.utils.register_keras_serializable(package="respect")
class ResPECTBridgeLite3D(layers.Layer):
    def __init__(
        self,
        channels,
        num_prototypes=4,
        num_support_anchors=1,
        token_dim=64,
        num_heads=1,
        ff_ratio=2.0,
        reference_spacing=(1.0, 1.0, 1.0),
        spacing_scale=16.0,
        bottleneck_ratio=0.75,
        local_ratio=0.75,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.num_prototypes = int(num_prototypes)
        self.num_support_anchors = int(num_support_anchors)
        self.token_dim = int(token_dim)
        self.num_heads = int(num_heads)
        self.ff_ratio = float(ff_ratio)
        self.reference_spacing = tuple(float(v) for v in reference_spacing)
        self.spacing_scale = float(spacing_scale)
        self.bottleneck_ratio = float(bottleneck_ratio)
        self.local_ratio = float(local_ratio)

    def build(self, input_shape):
        self.pre = EfficientNeXtBlock3D(
            self.channels,
            stride=1,
            kernel=(3, 3, 3),
            bottleneck_ratio=self.bottleneck_ratio,
            local_ratio=self.local_ratio,
            use_start_conv=True,
            use_se=True,
            name=f"{self.name}_pre",
        )
        self.post = EfficientNeXtBlock3D(
            self.channels,
            stride=1,
            kernel=(3, 3, 3),
            bottleneck_ratio=self.bottleneck_ratio,
            local_ratio=self.local_ratio,
            use_start_conv=True,
            use_se=True,
            name=f"{self.name}_post",
        )
        self.prior_logits = layers.Conv3D(1, 1, padding="same", name=f"{self.name}_prior_logits")
        self.embed_conv = layers.Conv3D(self.channels, 1, padding="same", use_bias=False, name=f"{self.name}_embed_conv")
        self.embed_gn = _make_norm_layer(self.channels, name=f"{self.name}_embed_gn")
        self.local_proj = layers.Conv3D(self.channels, 1, padding="same", use_bias=False, name=f"{self.name}_local_proj")
        self.local_gn = _make_norm_layer(self.channels, name=f"{self.name}_local_gn")
        self.assign_logits = layers.Conv3D(self.num_prototypes, 1, padding="same", name=f"{self.name}_assign_logits")
        self.proto_gate = layers.Dense(self.channels, activation="sigmoid", name=f"{self.name}_proto_gate")
        self.context_proj = layers.Conv3D(self.channels, 1, padding="same", use_bias=False, name=f"{self.name}_context_proj")
        self.context_gn = _make_norm_layer(self.channels, name=f"{self.name}_context_gn")
        self.transport_gate = layers.Dense(self.channels, activation="sigmoid", name=f"{self.name}_transport_gate")
        self.token_mixer = DenseSemanticMixer3D(
            self.channels,
            token_dim=self.token_dim,
            num_heads=self.num_heads,
            ff_ratio=self.ff_ratio,
            use_attention_residual=bool(USE_ATTN_RES_BRIDGE),
            attention_residual_phase_scale=float(ATTN_RES_PHASE_SCALE),
            attention_residual_mix_init=float(ATTN_RES_MIX_INIT),
            name=f"{self.name}_token_mixer",
        )
        super().build(input_shape)

    def _resolve_spacing(self, x, spacing):
        if spacing is None:
            ref = tf.constant(self.reference_spacing, dtype=tf.float32)
            ref = tf.reshape(ref, (1, 3))
            spacing = tf.broadcast_to(ref, tf.stack([tf.shape(x)[0], 3]))
        else:
            spacing = tf.cast(spacing, tf.float32)
        return spacing * tf.cast(self.spacing_scale, tf.float32)

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)) and len(inputs) == 3:
            x, phase_code, spacing = inputs
        elif isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            x, phase_code = inputs
            spacing = None
        else:
            raise ValueError("ResPECTBridgeLite3D expects [x, phase_code, spacing] or [x, phase_code].")

        x = self.pre(x)

        prior_logits = self.prior_logits(x)
        prior = tf.nn.sigmoid(prior_logits)
        spacing = self._resolve_spacing(x, spacing)
        prior_math = tf.cast(prior, tf.float32)

        shape = tf.shape(x)
        gy = tf.cast(tf.range(shape[1]), tf.float32)
        gx = tf.cast(tf.range(shape[2]), tf.float32)
        gz = tf.cast(tf.range(shape[3]), tf.float32)
        yy, xx, zz = tf.meshgrid(gy, gx, gz, indexing="ij")
        coords = tf.stack([yy, xx, zz], axis=-1)[None, ...]
        coords = coords * spacing[:, None, None, None, :]

        mass = tf.reduce_sum(prior_math, axis=(1, 2, 3), keepdims=True) + 1e-6
        center = tf.reduce_sum(prior_math * coords, axis=(1, 2, 3), keepdims=True) / mass
        variance = tf.reduce_sum(prior_math * tf.square(coords - center), axis=(1, 2, 3), keepdims=True) / mass
        rel_coords = (coords - center) / tf.sqrt(variance + 1e-6)
        dist2 = tf.reduce_sum(tf.square(rel_coords), axis=-1, keepdims=True)
        support = prior_math * tf.nn.sigmoid(4.0 * ((1.8 ** 2) - dist2))
        support_cast = tf.cast(support, x.dtype)

        basis = tf.concat([tf.sin(math.pi * rel_coords), tf.cos(math.pi * rel_coords), prior_math], axis=-1)
        embed = self.embed_conv(basis)
        embed = self.embed_gn(embed)
        x = x + support_cast * embed

        local = self.local_proj(x)
        local = self.local_gn(local)
        local_math = tf.cast(local, tf.float32)

        lesion_mass = tf.reduce_sum(support, axis=(1, 2, 3), keepdims=False) + 1e-6
        lesion_token = tf.reduce_sum(support * local_math, axis=(1, 2, 3)) / lesion_mass

        assign = tf.nn.softmax(
            self.assign_logits(tf.concat([local_math, tf.cast(rel_coords, tf.float32), prior_math], axis=-1)),
            axis=-1,
        )
        weighted_assign = assign * support
        denom = tf.reduce_sum(weighted_assign, axis=(1, 2, 3), keepdims=False) + 1e-6
        prototype_tokens = tf.einsum("bxyzk,bxyzc->bkc", weighted_assign, local_math) / denom[..., None]
        prototype_tokens = prototype_tokens * self.proto_gate(phase_code)[:, None, :]

        context = tf.einsum("bxyzk,bkc->bxyzc", assign, prototype_tokens)
        context = self.context_proj(context)
        context = self.context_gn(context)
        transport_scale = 0.10 + 0.20 * self.transport_gate(phase_code)[:, None, None, None, :]
        x = x + support_cast * transport_scale * (context - local)

        x, bridge_code = self.token_mixer([x, prototype_tokens, lesion_token, phase_code])
        x = self.post(x)
        return x, bridge_code, prior_logits

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "channels": self.channels,
                "num_prototypes": self.num_prototypes,
                "num_support_anchors": self.num_support_anchors,
                "token_dim": self.token_dim,
                "num_heads": self.num_heads,
                "ff_ratio": self.ff_ratio,
                "reference_spacing": self.reference_spacing,
                "spacing_scale": self.spacing_scale,
                "bottleneck_ratio": self.bottleneck_ratio,
                "local_ratio": self.local_ratio,
            }
        )
        return config
