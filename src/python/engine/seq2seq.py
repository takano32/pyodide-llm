"""Pure-NumPy generic Encoder-Decoder (Seq2Seq) runtime helpers (T3076).

Supports:
- Shared Cross-Attention KV cache compatible with ``engine.translation.Context.layers`` (Marian)
- T5 / Flan-T5 / mT5 relative position bucket bias and bias-free RMSNorm encoder/decoder
- BART / NLLB (``m2m_100``) encoder/decoder with forced BOS language-code selection

Implementation split (T3161.1.3):
- ``engine.seq2seq_core``: Shared NumPy primitives, architecture normalization, and KV caches.
- ``engine.seq2seq_t5``: T5 / Flan-T5 / mT5 relative position bias and ``T5Model``.
- ``engine.seq2seq_bart``: BART / NLLB (``m2m_100``) sinusoidal embeddings and ``BartModel``.
"""

from __future__ import annotations

from engine.seq2seq_bart import (
    BartAttentionWeights as BartAttentionWeights,
)
from engine.seq2seq_bart import (
    BartDecoderLayerWeights as BartDecoderLayerWeights,
)
from engine.seq2seq_bart import (
    BartEncoderLayerWeights as BartEncoderLayerWeights,
)
from engine.seq2seq_bart import (
    BartModel as BartModel,
)
from engine.seq2seq_bart import (
    LinearWeights as LinearWeights,
)
from engine.seq2seq_bart import (
    NormWeights as NormWeights,
)
from engine.seq2seq_bart import (
    Seq2SeqConfig as Seq2SeqConfig,
)
from engine.seq2seq_bart import (
    resolve_forced_bos_token_id as resolve_forced_bos_token_id,
)
from engine.seq2seq_bart import (
    sinusoidal_position_embeddings as sinusoidal_position_embeddings,
)
from engine.seq2seq_core import (
    EPS_LN as EPS_LN,
)
from engine.seq2seq_core import (
    EPS_RMS as EPS_RMS,
)
from engine.seq2seq_core import (
    SUPPORTED_ARCHITECTURES as SUPPORTED_ARCHITECTURES,
)
from engine.seq2seq_core import (
    CrossAttentionKVCache as CrossAttentionKVCache,
)
from engine.seq2seq_core import (
    F as F,
)
from engine.seq2seq_core import (
    SelfAttentionKVCache as SelfAttentionKVCache,
)
from engine.seq2seq_core import (
    gelu as gelu,
)
from engine.seq2seq_core import (
    layer_norm as layer_norm,
)
from engine.seq2seq_core import (
    normalize_architecture as normalize_architecture,
)
from engine.seq2seq_core import (
    relu as relu,
)
from engine.seq2seq_core import (
    rms_norm as rms_norm,
)
from engine.seq2seq_core import (
    silu as silu,
)
from engine.seq2seq_core import (
    softmax as softmax,
)
from engine.seq2seq_t5 import (
    T5AttentionWeights as T5AttentionWeights,
)
from engine.seq2seq_t5 import (
    T5Config as T5Config,
)
from engine.seq2seq_t5 import (
    T5DecoderLayerWeights as T5DecoderLayerWeights,
)
from engine.seq2seq_t5 import (
    T5EncoderLayerWeights as T5EncoderLayerWeights,
)
from engine.seq2seq_t5 import (
    T5FFNWeights as T5FFNWeights,
)
from engine.seq2seq_t5 import (
    T5Model as T5Model,
)
from engine.seq2seq_t5 import (
    t5_relative_position_bias as t5_relative_position_bias,
)
from engine.seq2seq_t5 import (
    t5_relative_position_bucket as t5_relative_position_bucket,
)

__all__ = [
    "EPS_LN",
    "EPS_RMS",
    "SUPPORTED_ARCHITECTURES",
    "BartAttentionWeights",
    "BartDecoderLayerWeights",
    "BartEncoderLayerWeights",
    "BartModel",
    "CrossAttentionKVCache",
    "F",
    "LinearWeights",
    "NormWeights",
    "SelfAttentionKVCache",
    "Seq2SeqConfig",
    "T5AttentionWeights",
    "T5Config",
    "T5DecoderLayerWeights",
    "T5EncoderLayerWeights",
    "T5FFNWeights",
    "T5Model",
    "gelu",
    "layer_norm",
    "normalize_architecture",
    "relu",
    "resolve_forced_bos_token_id",
    "rms_norm",
    "silu",
    "sinusoidal_position_embeddings",
    "softmax",
    "t5_relative_position_bias",
    "t5_relative_position_bucket",
]
