"""T1587: Fast, deterministic tiny Hugging Face model fixture builder for conversion unit tests.

Default geometry: vocab_size=256, num_hidden_layers=1, hidden_size=32 (intermediate=64, 4 heads).
Produces valid config.json, model.safetensors, and Unigram tokenizer.json in a temporary directory
in milliseconds for fast end-to-end conversion and engine smoke tests.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import convert_hf
import numpy as np
import numpy.typing as npt
from convert.checkpoint import Writer
from convert.plan import model_plan, permute_heads
from convert.stream import made
from llama2_convert import (
    Safetensors,
    check_config,
    checkpoint_form,
    checkpoint_header,
    checkpoint_size,
    normalize,
    tokenizer_bin,
    tokenizer_json_pieces,
)

DEFAULT_VOCAB_SIZE: Final[int] = 256
DEFAULT_NUM_LAYERS: Final[int] = 1
DEFAULT_HIDDEN_SIZE: Final[int] = 32
DEFAULT_INTERMEDIATE_SIZE: Final[int] = 64
DEFAULT_NUM_HEADS: Final[int] = 4
DEFAULT_NUM_KV_HEADS: Final[int] = 4
DEFAULT_MAX_SEQ_LEN: Final[int] = 64
DEFAULT_SEED: Final[int] = 1587

SafetensorsDtype = Literal["F32", "F16", "BF16"]
ConvertDtype = Literal["float32", "float16", "int8"]


@dataclass(frozen=True)
class TinyModelSpec:
    """Geometry and RNG specification for a tiny Llama-architecture Hugging Face fixture."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    num_hidden_layers: int = DEFAULT_NUM_LAYERS
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE
    num_attention_heads: int = DEFAULT_NUM_HEADS
    num_key_value_heads: int = DEFAULT_NUM_KV_HEADS
    max_position_embeddings: int = DEFAULT_MAX_SEQ_LEN
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    seed: int = DEFAULT_SEED
    safetensors_dtype: SafetensorsDtype = "F32"

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {self.vocab_size}.")
        if self.num_hidden_layers < 1:
            raise ValueError(f"num_hidden_layers must be >= 1, got {self.num_hidden_layers}.")
        if self.hidden_size < 2 or self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_attention_heads < 1 or self.num_key_value_heads < 1:
            raise ValueError("num_attention_heads and num_key_value_heads must be >= 1.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if (self.hidden_size // self.num_attention_heads) % 2 != 0:
            raise ValueError("head_dim (hidden_size // num_attention_heads) must be even for RoPE.")
        if self.intermediate_size < 1 or self.max_position_embeddings < 1:
            raise ValueError("intermediate_size and max_position_embeddings must be >= 1.")
        if self.safetensors_dtype not in ("F32", "F16", "BF16"):
            raise ValueError(f"Unsupported safetensors_dtype {self.safetensors_dtype!r}.")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim


@dataclass(frozen=True)
class TinyModelFixture:
    """Materialized tiny HF model directory and its in-memory metadata."""

    spec: TinyModelSpec
    model_dir: Path
    config_path: Path
    weights_path: Path
    tokenizer_path: Path
    config: dict[str, Any]
    tensors: dict[str, npt.NDArray[np.float32]]
    tokenizer: dict[str, Any]


def build_tiny_config(
    spec: TinyModelSpec | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a minimal valid Hugging Face Llama config.json dictionary."""
    s = spec or TinyModelSpec()
    cfg: dict[str, Any] = {
        "model_type": "llama",
        "hidden_size": s.hidden_size,
        "intermediate_size": s.intermediate_size,
        "num_hidden_layers": s.num_hidden_layers,
        "num_attention_heads": s.num_attention_heads,
        "num_key_value_heads": s.num_key_value_heads,
        "vocab_size": s.vocab_size,
        "max_position_embeddings": s.max_position_embeddings,
        "rms_norm_eps": s.rms_norm_eps,
        "rope_theta": s.rope_theta,
        "tie_word_embeddings": s.tie_word_embeddings,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if overrides:
        cfg.update(overrides)
    return cfg


def build_tiny_weights(spec: TinyModelSpec | None = None) -> dict[str, npt.NDArray[np.float32]]:
    """Generate deterministic float32 Llama weights matching `spec`."""
    s = spec or TinyModelSpec()
    rng = np.random.default_rng(s.seed)
    dim = s.hidden_size
    kv_dim = s.kv_dim
    hidden = s.intermediate_size

    def _w(shape: tuple[int, ...]) -> npt.NDArray[np.float32]:
        return rng.normal(0.0, 0.05, size=shape).astype(np.float32)

    tensors: dict[str, npt.NDArray[np.float32]] = {
        "model.embed_tokens.weight": _w((s.vocab_size, dim)),
        "model.norm.weight": np.ones((dim,), dtype=np.float32),
    }
    for layer in range(s.num_hidden_layers):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = _w((dim, dim))
        tensors[f"{prefix}.self_attn.k_proj.weight"] = _w((kv_dim, dim))
        tensors[f"{prefix}.self_attn.v_proj.weight"] = _w((kv_dim, dim))
        tensors[f"{prefix}.self_attn.o_proj.weight"] = _w((dim, dim))
        tensors[f"{prefix}.mlp.gate_proj.weight"] = _w((hidden, dim))
        tensors[f"{prefix}.mlp.up_proj.weight"] = _w((hidden, dim))
        tensors[f"{prefix}.mlp.down_proj.weight"] = _w((dim, hidden))

    if not s.tie_word_embeddings:
        tensors["lm_head.weight"] = _w((s.vocab_size, dim))

    return tensors


def build_tiny_tokenizer(vocab_size: int = DEFAULT_VOCAB_SIZE) -> dict[str, Any]:
    """Build a minimal valid Hugging Face Unigram tokenizer.json payload."""
    if vocab_size < 4:
        raise ValueError(f"vocab_size must be >= 4, got {vocab_size}.")
    vocab: list[list[Any]] = [
        ["<unk>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
    ]
    vocab.extend([f"\u2581t{i}", round(-1.0 - 0.01 * i, 4)] for i in range(vocab_size - 3))
    return {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
        "normalizer": None,
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": vocab,
        },
    }


def _encode_tensor_bytes(arr: np.ndarray, dtype: SafetensorsDtype) -> bytes:
    if dtype == "F32":
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    if dtype == "F16":
        return np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    if dtype == "BF16":
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        return (u32 >> 16).astype(np.uint16).tobytes()
    raise ValueError(f"Unsupported safetensors dtype {dtype!r}.")


def write_safetensors(
    path: Path,
    tensors: Mapping[str, np.ndarray],
    *,
    dtype: SafetensorsDtype = "F32",
) -> Path:
    """Write a minimal single-shard safetensors file to `path`."""
    header: dict[str, dict[str, Any]] = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = _encode_tensor_bytes(arr, dtype)
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    head_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(head_bytes)) + head_bytes + bytes(body))
    return path


def create_tiny_hf_model(
    tmp_path: Path,
    spec: TinyModelSpec | None = None,
    *,
    dirname: str = "tiny_hf_model",
    config_overrides: Mapping[str, Any] | None = None,
) -> TinyModelFixture:
    """Create a complete tiny HF model directory (config.json, model.safetensors, tokenizer.json)."""
    s = spec or TinyModelSpec()
    model_dir = tmp_path / dirname
    model_dir.mkdir(parents=True, exist_ok=True)

    config = build_tiny_config(s, overrides=config_overrides)
    tensors = build_tiny_weights(s)
    tokenizer = build_tiny_tokenizer(s.vocab_size)

    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    tokenizer_path = model_dir / "tokenizer.json"

    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_safetensors(weights_path, tensors, dtype=s.safetensors_dtype)
    tokenizer_path.write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")

    return TinyModelFixture(
        spec=s,
        model_dir=model_dir,
        config_path=config_path,
        weights_path=weights_path,
        tokenizer_path=tokenizer_path,
        config=config,
        tensors=tensors,
        tokenizer=tokenizer,
    )


def _convert_single_layer_safetensors(
    fixture: TinyModelFixture,
    out_bin: Path,
    dtype: ConvertDtype,
    seq_len: int,
) -> None:
    """Convert a 1-layer HF safetensors fixture using the repo's Writer and model_plan."""
    raw_file = fixture.weights_path.read_bytes()
    source = Safetensors(lambda offset, length: raw_file[offset : offset + length])
    cfg = normalize(fixture.config)
    check_config(cfg)
    header = checkpoint_header(cfg, source, seq_len)
    form = checkpoint_form(cfg, source)
    out = bytearray(checkpoint_size(header, dtype, form))
    writer = Writer(out, header, dtype, form)
    plan, _shapes = model_plan(cfg, source, header, form)
    head_dim = fixture.spec.head_dim

    for index, parts in enumerate(plan):
        if not isinstance(parts, list):
            writer.write(index, 0, made(cfg, header, plan, index))
            continue
        offset = 0
        for name, transform in parts:
            shape = source.shape(name)
            values = source.rows(name, 0, shape[0])
            if transform is not None and transform[0] == "permute":
                values = permute_heads(values, transform[1], head_dim)
            writer.write(index, offset, values)
            offset += values.size

    out_bin.write_bytes(bytes(out))


def convert_tiny_model(
    fixture: TinyModelFixture,
    out_dir: Path,
    *,
    dtype: ConvertDtype = "float32",
    max_seq_len: int | None = None,
) -> tuple[Path, Path]:
    """Convert `fixture` into a binary checkpoint + tokenizer.bin for fast smoke testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_len = max_seq_len if max_seq_len is not None else fixture.spec.max_position_embeddings
    out_bin = out_dir / f"tiny_{dtype}.bin"
    if fixture.spec.num_hidden_layers == 1:
        _convert_single_layer_safetensors(fixture, out_bin, dtype, seq_len)
    else:
        convert_hf.convert(fixture.model_dir, out_bin, np.dtype(dtype), seq_len)

    pieces = list(tokenizer_json_pieces(fixture.tokenizer))
    tok_bytes = tokenizer_bin(pieces, fixture.spec.vocab_size)
    tok_bin = out_dir / "tokenizer.bin"
    tok_bin.write_bytes(tok_bytes)
    return out_bin, tok_bin
