"""T3138.3.1 & T3160.2.2: Unified hybrid linear-attention / SSM runtime abstraction.

Unifies constant-size O(1) recurrent and short-convolution state management across:
- Mamba-2 (SSD + causal depthwise conv1d)
- Gated DeltaNet (Qwen3.5 / linear attention + causal depthwise conv1d)
- RWKV-7 (Goose time-mixing WKV7 + channel-mixing shift state)
- LFM3 / LFM2 short-conv (gated depthwise causal short convolution)

Exposes ``RecurrentFamilyKind``, ``RecurrentStateSpec``, ``RecurrentStateStep``,
``StatefulLayerBase``, ``StatefulLayerRegistry``, ``HybridStatefulRuntime``,
and ``DEFAULT_STATEFUL_REGISTRY`` for clean wiring into ``engine/modelsetup.py`` and
``engine/modelforward.py``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from engine.layers import delta_rule, l2_heads, silu, softplus
from engine.layout import linear_widths
from engine.mamba2 import Mamba2Config, Mamba2State, mamba2_prefill, mamba2_step
from engine.rwkv7 import (
    Rwkv7Config,
    Rwkv7State,
    rwkv7_channel_mix_sequence,
    rwkv7_channel_mix_step,
    rwkv7_time_mix_sequence,
    rwkv7_time_mix_step,
)

Float32Array = NDArray[np.float32]

RecurrentFamilyKind = Literal["mamba2", "rwkv7", "lfm3"]
RECURRENT_FAMILIES: Final[tuple[RecurrentFamilyKind, ...]] = ("mamba2", "rwkv7", "lfm3")

STATEFUL_KIND_MAMBA2: Final[str] = "mamba2"
STATEFUL_KIND_GATED_DELTANET: Final[str] = "gated_deltanet"
STATEFUL_KIND_RWKV7: Final[str] = "rwkv7"
STATEFUL_KIND_LFM3_SHORT_CONV: Final[str] = "lfm3_short_conv"

__all__ = [
    "DEFAULT_STATEFUL_REGISTRY",
    "GatedDeltaNetStatefulLayer",
    "HybridStatefulRuntime",
    "Lfm3ShortConvStatefulLayer",
    "Mamba2StatefulLayer",
    "RECURRENT_FAMILIES",
    "RecurrentFamilyKind",
    "RecurrentStateSpec",
    "RecurrentStateStep",
    "Rwkv7StatefulLayer",
    "STATEFUL_KIND_GATED_DELTANET",
    "STATEFUL_KIND_LFM3_SHORT_CONV",
    "STATEFUL_KIND_MAMBA2",
    "STATEFUL_KIND_RWKV7",
    "StatefulLayerBase",
    "StatefulLayerRegistry",
    "create_stateful_layer",
]


@dataclass(frozen=True)
class RecurrentStateSpec:
    """T3160.2.2: Unified O(1) recurrent state & WGSL dispatch descriptor matching ``stateful.ts``."""

    family_kind: RecurrentFamilyKind
    n_layers: int
    state_bytes_per_layer: int
    total_state_bytes: int
    kv_cache_bytes: int
    shader_key: str
    state_shader_key: str | None
    workgroup_size: int
    binding_count: int
    state_binding: int
    params_u32_len: int
    state_layout: tuple[str, ...]
    params_u32: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_kind": self.family_kind,
            "n_layers": self.n_layers,
            "state_bytes_per_layer": self.state_bytes_per_layer,
            "total_state_bytes": self.total_state_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "shader_key": self.shader_key,
            "state_shader_key": self.state_shader_key,
            "workgroup_size": self.workgroup_size,
            "binding_count": self.binding_count,
            "state_binding": self.state_binding,
            "params_u32_len": self.params_u32_len,
            "state_layout": list(self.state_layout),
            "params_u32": list(self.params_u32),
        }


@runtime_checkable
class RecurrentStateStep(Protocol):
    """T3160.2.2: Unified O(1) recurrent state-update protocol for Mamba-2, RWKV-7, and LFM3."""

    @property
    def family_kind(self) -> RecurrentFamilyKind: ...

    def state_spec(self) -> RecurrentStateSpec: ...

    def state_bytes(self) -> int: ...

    def reset(self) -> None: ...

    def step(
        self,
        layer_idx: int,
        x: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        pos: int | None = None,
    ) -> Float32Array: ...

    def step_sequence(
        self,
        layer_idx: int,
        xs: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        start_pos: int | None = None,
        chunk_size: int | None = None,
    ) -> Float32Array: ...


def _require_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _as_f32_1d(x: Any, name: str = "x") -> Float32Array:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a non-empty finite float32 vector")
    return arr


def _as_f32_2d(xs: Any, expected_dim: int | None = None, name: str = "xs") -> Float32Array:
    arr = np.asarray(xs, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D (seq_len, dim) float32 array, got shape {arr.shape}")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(f"{name} expected width {expected_dim}, got {arr.shape[1]}")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite float32 values")
    return arr


def _depthwise_conv1d_step(
    conv_state_layer: Float32Array,
    taps: Float32Array,
    values: Float32Array,
) -> Float32Array:
    """Causal depthwise 1D convolution updating ``conv_state_layer`` in place."""
    if taps.ndim != 2:
        raise ValueError(f"conv taps must be 2D (kernel, channels), got {taps.shape}")
    if conv_state_layer.shape[0] == 0:
        return (taps[-1] * values).astype(np.float32, copy=False)
    out = (taps[:-1] * conv_state_layer).sum(axis=0) + taps[-1] * values
    if conv_state_layer.shape[0] > 1:
        conv_state_layer[:-1] = conv_state_layer[1:]
    conv_state_layer[-1] = values
    return out.astype(np.float32, copy=False)


class StatefulLayerBase(ABC):
    """Abstract base for O(1)-state recurrent / linear-attention / short-conv layers."""

    kind: str = "base"

    def __init__(self, n_layers: int) -> None:
        self.n_layers = _require_int(n_layers, "n_layers", min_value=1)
        self.pos: int = 0

    def _check_layer_idx(self, layer_idx: int) -> int:
        idx = _require_int(layer_idx, "layer_idx", min_value=0)
        if idx >= self.n_layers:
            raise IndexError(f"layer_idx {idx} out of range [0, {self.n_layers})")
        return idx

    def validate_pos(self, pos: int | None) -> None:
        """Enforce T229/T314 sequential-or-pos0 invariant."""
        if pos is None:
            return
        p = _require_int(pos, "pos", min_value=0)
        if p == 0:
            self.reset()
        elif p != self.pos:
            raise ValueError(
                f"{self.kind} layer expects pos={self.pos} (or 0 to reset), got {p}"
            )

    @abstractmethod
    def reset(self) -> None:
        """Zero all recurrent/conv state buffers and reset ``self.pos`` to 0."""

    @abstractmethod
    def step(
        self,
        layer_idx: int,
        x: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        pos: int | None = None,
    ) -> Float32Array:
        """Execute a single token step for ``layer_idx``, updating recurrent state."""

    def step_sequence(
        self,
        layer_idx: int,
        xs: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        start_pos: int | None = None,
        chunk_size: int | None = None,
    ) -> Float32Array:
        """Execute a `(seq_len, dim)` sequence for ``layer_idx``, updating recurrent state."""
        _ = chunk_size
        self._check_layer_idx(layer_idx)
        arr = _as_f32_2d(xs, name="xs")
        seq_len = arr.shape[0]
        if seq_len == 0:
            return np.empty((0, arr.shape[1]), dtype=np.float32)
        outputs: list[Float32Array] = []
        for t in range(seq_len):
            token_pos = None if start_pos is None else start_pos + t
            outputs.append(self.step(layer_idx, arr[t], weights, pos=token_pos))
        return np.stack(outputs, axis=0).astype(np.float32, copy=False)

    @abstractmethod
    def state_bytes(self) -> int:
        """Return exact bytes of recurrent/conv state currently allocated."""

    @abstractmethod
    def state_arrays(self) -> dict[str, Float32Array]:
        """Return mapping of named state arrays for inspection and pos-0 verification."""

    def is_zeroed(self) -> bool:
        """Return True iff every state buffer is identically zero and ``pos == 0``."""
        return self.pos == 0 and all(
            not bool(np.any(arr != 0)) for arr in self.state_arrays().values()
        )

    def snapshot(self) -> dict[str, Any]:
        """Deep-copy all state arrays and position for rollback/speculative branching."""
        return {
            "kind": self.kind,
            "pos": self.pos,
            "arrays": {k: v.copy() for k, v in self.state_arrays().items()},
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        """Restore state buffers and position from a prior ``snapshot()``."""
        if snap.get("kind") != self.kind:
            raise ValueError(f"Snapshot kind {snap.get('kind')!r} does not match {self.kind!r}")
        arrays = snap.get("arrays")
        if not isinstance(arrays, Mapping):
            raise TypeError("Snapshot missing 'arrays' mapping")
        arrays_map = cast(Mapping[str, Any], arrays)
        current = self.state_arrays()
        for name, dst in current.items():
            if name not in arrays_map:
                raise KeyError(f"Snapshot missing state array {name!r}")
            src: NDArray[Any] = np.asarray(arrays_map[name], dtype=dst.dtype)
            if src.shape != dst.shape:
                raise ValueError(f"Snapshot array {name!r} shape {src.shape} != {dst.shape}")
            dst[...] = src
        self.pos = _require_int(snap.get("pos", 0), "pos", min_value=0)

    def summary(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "n_layers": self.n_layers,
            "pos": self.pos,
            "state_bytes": self.state_bytes(),
        }


class Mamba2StatefulLayer(StatefulLayerBase):
    """Unified runtime adapter for Mamba-2 (SSD + depthwise conv1d) layers."""

    kind: str = STATEFUL_KIND_MAMBA2

    def __init__(
        self,
        config: Mamba2Config | Mapping[str, Any],
        n_layers: int | None = None,
        dim: int | None = None,
    ) -> None:
        if isinstance(config, Mamba2Config):
            cfg = config
        elif isinstance(cast(object, config), Mapping):
            cfg = Mamba2Config(
                d_model=int(config.get("d_model", config.get("dim", dim or (int(config["n_heads"]) * int(config["head_dim"]))))),
                n_layers=int(n_layers if n_layers is not None else config.get("n_layers", 1)),
                n_heads=int(config["n_heads"]),
                head_dim=int(config["head_dim"]),
                state_size=int(config["state_size"]),
                n_groups=int(config.get("n_groups", 1)),
                conv_kernel=int(config.get("conv_kernel", 4)),
                rms_norm_eps=float(config.get("rms_norm_eps", config.get("eps", 1e-5))),
            )
        else:
            raise TypeError(f"Mamba2 config must be Mamba2Config or Mapping, got {type(config).__name__}")
        super().__init__(cfg.n_layers)
        self.cfg = cfg
        self.state = Mamba2State(cfg)

    @property
    def family_kind(self) -> RecurrentFamilyKind:
        return "mamba2"

    def state_spec(self) -> RecurrentStateSpec:
        return RecurrentStateSpec(
            family_kind="mamba2",
            n_layers=self.n_layers,
            state_bytes_per_layer=self.cfg.state_bytes_per_layer,
            total_state_bytes=self.state_bytes(),
            kv_cache_bytes=0,
            shader_key="MAMBA2_STEP",
            state_shader_key=None,
            workgroup_size=64,
            binding_count=9,
            state_binding=6,
            params_u32_len=4,
            state_layout=("conv_state", "ssm_state"),
            params_u32=(self.cfg.n_heads, self.cfg.head_dim, self.cfg.state_size, self.cfg.n_groups),
        )

    def reset(self) -> None:
        self.state.reset()
        self.pos = 0

    def step(
        self,
        layer_idx: int,
        x: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        pos: int | None = None,
    ) -> Float32Array:
        idx = self._check_layer_idx(layer_idx)
        if idx == 0:
            self.validate_pos(pos)
        vec = _as_f32_1d(x, "x")
        out = mamba2_step(vec, weights, self.cfg, self.state, layer_idx=idx)
        if idx == self.n_layers - 1:
            self.pos += 1
            self.state.pos = self.pos
        return np.asarray(out, dtype=np.float32)

    def step_sequence(
        self,
        layer_idx: int,
        xs: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        start_pos: int | None = None,
        chunk_size: int | None = None,
    ) -> Float32Array:
        idx = self._check_layer_idx(layer_idx)
        if idx == 0:
            self.validate_pos(start_pos)
        arr = _as_f32_2d(xs, expected_dim=self.cfg.d_model, name="xs")
        seq_len = arr.shape[0]
        if seq_len == 0:
            return np.empty((0, self.cfg.d_model), dtype=np.float32)
        out = mamba2_prefill(arr, weights, self.cfg, self.state, layer_idx=idx, chunk_size=chunk_size)
        if idx == self.n_layers - 1:
            self.pos += seq_len
            self.state.pos = self.pos
        return np.asarray(out, dtype=np.float32)

    def state_bytes(self) -> int:
        return int(self.state.state_bytes())

    def state_arrays(self) -> dict[str, Float32Array]:
        return {
            "mamba2_conv_state": self.state.conv_state,
            "mamba2_ssm_state": self.state.ssm_state,
        }


class GatedDeltaNetStatefulLayer(StatefulLayerBase):
    """Unified runtime adapter for Gated DeltaNet (Qwen3.5 linear attention) layers."""

    kind: str = STATEFUL_KIND_GATED_DELTANET

    def __init__(
        self,
        config: Mapping[str, Any],
        n_layers: int | None = None,
        dim: int | None = None,
    ) -> None:
        if not isinstance(cast(object, config), Mapping):
            raise TypeError(f"GatedDeltaNet config must be Mapping, got {type(config).__name__}")
        layers = _require_int(
            n_layers if n_layers is not None else config.get("n_layers", 1),
            "n_layers",
            min_value=1,
        )
        super().__init__(layers)
        self.key_heads = _require_int(config["key_heads"], "key_heads", min_value=1)
        self.value_heads = _require_int(config["value_heads"], "value_heads", min_value=1)
        if self.value_heads % self.key_heads != 0:
            raise ValueError(
                f"value_heads ({self.value_heads}) must be divisible by key_heads ({self.key_heads})"
            )
        self.key_dim = _require_int(config["key_dim"], "key_dim", min_value=1)
        self.value_dim = _require_int(config["value_dim"], "value_dim", min_value=1)
        self.conv = _require_int(config.get("conv", 4), "conv", min_value=1)
        self.norm_gate = str(config.get("norm_gate", "silu"))
        self.tiled = bool(config.get("tiled", False))
        self.eps = float(config.get("eps", 1e-6))
        self.dim = int(dim) if dim is not None else int(config.get("dim", self.value_heads * self.value_dim))
        self.qkv_width, self.keys_width, self.values_width = linear_widths(
            {
                "key_heads": self.key_heads,
                "value_heads": self.value_heads,
                "key_dim": self.key_dim,
                "value_dim": self.value_dim,
            }
        )
        self.delta_state: Float32Array = np.zeros(
            (self.n_layers, self.value_heads, self.key_dim, self.value_dim), dtype=np.float32
        )
        self.conv_state: Float32Array = np.zeros(
            (self.n_layers, max(0, self.conv - 1), self.qkv_width), dtype=np.float32
        )

    def reset(self) -> None:
        self.delta_state.fill(0.0)
        self.conv_state.fill(0.0)
        self.pos = 0

    def step(
        self,
        layer_idx: int,
        x: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        pos: int | None = None,
    ) -> Float32Array:
        idx = self._check_layer_idx(layer_idx)
        if idx == 0:
            self.validate_pos(pos)
        xb = _as_f32_1d(x, "x")
        eps = np.float32(self.eps)
        qkv = np.asarray(weights["wqkv"], dtype=np.float32) @ xb
        conv_taps = np.asarray(weights["conv"], dtype=np.float32)
        convolved = silu(_depthwise_conv1d_step(self.conv_state[idx], conv_taps, qkv))

        repeat_factor = self.value_heads // self.key_heads
        q = np.repeat(
            l2_heads(convolved[: self.keys_width], self.key_heads)
            * np.float32(1.0 / math.sqrt(self.key_dim)),
            repeat_factor,
            axis=0,
        )
        k = np.repeat(
            l2_heads(convolved[self.keys_width : 2 * self.keys_width], self.key_heads),
            repeat_factor,
            axis=0,
        )
        v = convolved[2 * self.keys_width :].reshape(self.value_heads, self.value_dim)

        beta_logits = np.asarray(weights["wb"], dtype=np.float32) @ xb
        beta = (np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-beta_logits, -80.0, 80.0)))).astype(
            np.float32
        )
        wa_x = np.asarray(weights["wa"], dtype=np.float32) @ xb + np.asarray(weights["dt_bias"], dtype=np.float32)
        decay = np.exp(np.asarray(weights["decay"], dtype=np.float32) * softplus(wa_x)).astype(np.float32)

        read = delta_rule(self.delta_state[idx], q, k, v, beta, decay)
        delta_norm = np.asarray(weights["delta_norm"], dtype=np.float32)
        read = delta_norm * read / np.sqrt((read * read).mean(axis=1, keepdims=True) + eps)

        z = (np.asarray(weights["wz"], dtype=np.float32) @ xb).reshape(self.value_heads, self.value_dim)
        if self.norm_gate == "sigmoid":
            z_gate = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-z, np.float32(-80.0), np.float32(80.0))))
            read = read * z_gate
        else:
            read = read * silu(z)
        if self.tiled:
            read = read.reshape(self.key_heads, repeat_factor, -1).swapaxes(0, 1)
        out = np.asarray(weights["wout"], dtype=np.float32) @ read.reshape(-1)
        if idx == self.n_layers - 1:
            self.pos += 1
        return out.astype(np.float32, copy=False)

    def state_bytes(self) -> int:
        return int(self.delta_state.nbytes + self.conv_state.nbytes)

    def state_arrays(self) -> dict[str, Float32Array]:
        return {
            "delta_state": self.delta_state,
            "conv_state": self.conv_state,
        }


class Rwkv7StatefulLayer(StatefulLayerBase):
    """Unified runtime adapter for RWKV-7 (Goose) time/channel-mixing layers."""

    kind: str = STATEFUL_KIND_RWKV7

    def __init__(
        self,
        config: Rwkv7Config | Mapping[str, Any],
        n_layers: int | None = None,
        dim: int | None = None,
    ) -> None:
        if isinstance(config, Rwkv7Config):
            cfg = config
        elif isinstance(cast(object, config), Mapping):
            resolved_dim = int(dim if dim is not None else config["dim"])
            cfg = Rwkv7Config(
                dim=resolved_dim,
                n_layers=int(n_layers if n_layers is not None else config.get("n_layers", 1)),
                n_heads=int(config["n_heads"]),
                head_dim=int(config["head_dim"]),
                vocab_size=int(config.get("vocab_size", 1)),
                ffn_dim=int(config.get("ffn_dim", resolved_dim * 4)),
                decay_lora=int(config.get("decay_lora", max(1, resolved_dim // 2))),
                a_lora=int(config.get("a_lora", max(1, resolved_dim // 2))),
                g_lora=int(config.get("g_lora", max(1, resolved_dim // 2))),
                group_norm_eps=float(config.get("group_norm_eps", config.get("eps", 64e-5))),
            )
        else:
            raise TypeError(f"RWKV-7 config must be Rwkv7Config or Mapping, got {type(config).__name__}")
        super().__init__(cfg.n_layers)
        self.cfg = cfg
        self.state = Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)

    @property
    def family_kind(self) -> RecurrentFamilyKind:
        return "rwkv7"

    def state_spec(self) -> RecurrentStateSpec:
        total = self.state_bytes()
        return RecurrentStateSpec(
            family_kind="rwkv7",
            n_layers=self.n_layers,
            state_bytes_per_layer=total // self.n_layers,
            total_state_bytes=total,
            kv_cache_bytes=0,
            shader_key="WKV7_STEP",
            state_shader_key=None,
            workgroup_size=64,
            binding_count=9,
            state_binding=0,
            params_u32_len=4,
            state_layout=("att_x_prev", "wkv_state", "ffn_x_prev"),
            params_u32=(self.cfg.n_heads, self.cfg.head_dim, 0, 0),
        )

    def reset(self) -> None:
        self.state.reset()
        self.pos = 0

    def step(
        self,
        layer_idx: int,
        x: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        pos: int | None = None,
    ) -> Float32Array:
        idx = self._check_layer_idx(layer_idx)
        if idx == 0:
            self.validate_pos(pos)
        vec = _as_f32_1d(x, "x")
        if "att" in weights and "ffn" in weights:
            out = rwkv7_time_mix_step(vec, idx, self.cfg, weights["att"], self.state)
            out = rwkv7_channel_mix_step(out, idx, weights["ffn"], self.state)
        else:
            out = rwkv7_time_mix_step(vec, idx, self.cfg, weights, self.state)
        if idx == self.n_layers - 1:
            self.pos += 1
            self.state.pos = self.pos
        return np.asarray(out, dtype=np.float32)

    def step_sequence(
        self,
        layer_idx: int,
        xs: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        start_pos: int | None = None,
        chunk_size: int | None = None,
    ) -> Float32Array:
        idx = self._check_layer_idx(layer_idx)
        if idx == 0:
            self.validate_pos(start_pos)
        arr = _as_f32_2d(xs, expected_dim=self.cfg.dim, name="xs")
        seq_len = arr.shape[0]
        if seq_len == 0:
            return np.empty((0, self.cfg.dim), dtype=np.float32)
        csize = 64 if chunk_size is None else _require_int(chunk_size, "chunk_size", min_value=1)
        if "att" in weights and "ffn" in weights:
            out = rwkv7_time_mix_sequence(arr, idx, self.cfg, weights["att"], self.state, chunk_size=csize)
            out = rwkv7_channel_mix_sequence(out, idx, weights["ffn"], self.state, chunk_size=csize)
        else:
            out = rwkv7_time_mix_sequence(arr, idx, self.cfg, weights, self.state, chunk_size=csize)
        if idx == self.n_layers - 1:
            self.pos += seq_len
            self.state.pos = self.pos
        return np.asarray(out, dtype=np.float32)

    def state_bytes(self) -> int:
        return int(self.state.state_bytes())

    def state_arrays(self) -> dict[str, Float32Array]:
        return {
            "rwkv7_att_x_prev": self.state.att_x_prev,
            "rwkv7_wkv_state": self.state.wkv_state,
            "rwkv7_ffn_x_prev": self.state.ffn_x_prev,
        }


class Lfm3ShortConvStatefulLayer(StatefulLayerBase):
    """Unified runtime adapter for LFM2 / LFM3 gated short-convolution layers."""

    kind: str = STATEFUL_KIND_LFM3_SHORT_CONV

    def __init__(
        self,
        config: Mapping[str, Any],
        n_layers: int | None = None,
        dim: int | None = None,
    ) -> None:
        if not isinstance(cast(object, config), Mapping):
            raise TypeError(f"LFM3 short-conv config must be Mapping, got {type(config).__name__}")
        layers = _require_int(
            n_layers if n_layers is not None else config.get("n_layers", 1),
            "n_layers",
            min_value=1,
        )
        super().__init__(layers)
        self.taps = _require_int(config.get("taps", config.get("conv_L_cache", 3)), "taps", min_value=1)
        resolved_dim = dim if dim is not None else config.get("dim")
        self.dim = _require_int(resolved_dim, "dim", min_value=1)
        self.conv_state: Float32Array = np.zeros(
            (self.n_layers, max(0, self.taps - 1), self.dim), dtype=np.float32
        )

    @property
    def family_kind(self) -> RecurrentFamilyKind:
        return "lfm3"

    def state_spec(self) -> RecurrentStateSpec:
        total = self.state_bytes()
        return RecurrentStateSpec(
            family_kind="lfm3",
            n_layers=self.n_layers,
            state_bytes_per_layer=total // self.n_layers,
            total_state_bytes=total,
            kv_cache_bytes=0,
            shader_key="SHORT_CONV",
            state_shader_key="CONV_STATE",
            workgroup_size=64,
            binding_count=6,
            state_binding=2,
            params_u32_len=4,
            state_layout=("conv_state",),
            params_u32=(self.dim, self.taps, 0, 0),
        )

    def reset(self) -> None:
        self.conv_state.fill(0.0)
        self.pos = 0

    def step(
        self,
        layer_idx: int,
        x: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        pos: int | None = None,
    ) -> Float32Array:
        idx = self._check_layer_idx(layer_idx)
        if idx == 0:
            self.validate_pos(pos)
        xb = _as_f32_1d(x, "x")
        if xb.shape[0] != self.dim:
            raise ValueError(f"Expected x of length {self.dim}, got {xb.shape[0]}")
        mixed = np.asarray(weights["win"], dtype=np.float32) @ xb
        if mixed.shape[0] != 3 * self.dim:
            raise ValueError(f"win @ x must have length {3 * self.dim}, got {mixed.shape[0]}")
        b_gate = mixed[: self.dim]
        c_gate = mixed[self.dim : 2 * self.dim]
        u_val = mixed[2 * self.dim :]
        conv_taps = np.asarray(weights["conv"], dtype=np.float32)
        conv_out = _depthwise_conv1d_step(self.conv_state[idx], conv_taps, np.asarray(b_gate * u_val, dtype=np.float32))
        out = np.asarray(weights["wout"], dtype=np.float32) @ (c_gate * conv_out)
        if idx == self.n_layers - 1:
            self.pos += 1
        return out.astype(np.float32, copy=False)

    def step_sequence(
        self,
        layer_idx: int,
        xs: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        start_pos: int | None = None,
        chunk_size: int | None = None,
    ) -> Float32Array:
        idx = self._check_layer_idx(layer_idx)
        if idx == 0:
            self.validate_pos(start_pos)
        arr = _as_f32_2d(xs, expected_dim=self.dim, name="xs")
        seq_len = arr.shape[0]
        if seq_len == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        csize = 64 if chunk_size is None else _require_int(chunk_size, "chunk_size", min_value=1)
        win_t = np.asarray(weights["win"], dtype=np.float32).T
        if win_t.shape != (self.dim, 3 * self.dim):
            raise ValueError(f"win must have shape ({3 * self.dim}, {self.dim}), got {win_t.T.shape}")
        conv_taps = np.asarray(weights["conv"], dtype=np.float32)
        if conv_taps.ndim != 2 or conv_taps.shape[1] != self.dim:
            raise ValueError(f"conv taps must be 2D (taps, {self.dim}), got {conv_taps.shape}")
        wout_t = np.asarray(weights["wout"], dtype=np.float32).T
        k_minus_1 = self.conv_state.shape[1]
        kernel = conv_taps.shape[0]
        out = np.empty((seq_len, self.dim), dtype=np.float32)

        for start in range(0, seq_len, csize):
            end = min(start + csize, seq_len)
            clen = end - start
            mixed = arr[start:end] @ win_t
            b_gate = mixed[:, : self.dim]
            c_gate = mixed[:, self.dim : 2 * self.dim]
            u_val = mixed[:, 2 * self.dim :]
            bu = np.asarray(b_gate * u_val, dtype=np.float32)
            padded = np.concatenate([self.conv_state[idx], bu], axis=0) if k_minus_1 > 0 else bu
            conv_out = np.zeros((clen, self.dim), dtype=np.float32)
            for k in range(kernel):
                conv_out += padded[k : k + clen] * conv_taps[k][None, :]
            if k_minus_1 > 0:
                self.conv_state[idx][...] = padded[-k_minus_1:]
            out[start:end] = ((c_gate * conv_out) @ wout_t).astype(np.float32)

        if idx == self.n_layers - 1:
            self.pos += seq_len
        return out

    def state_bytes(self) -> int:
        return int(self.conv_state.nbytes)

    def state_arrays(self) -> dict[str, Float32Array]:
        return {"conv_state": self.conv_state}


class StatefulLayerRegistry:
    """Registry mapping stateful layer kinds (and aliases) to ``StatefulLayerBase`` classes."""

    def __init__(self) -> None:
        self._classes: dict[str, type[StatefulLayerBase]] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        kind: str,
        cls: type[StatefulLayerBase],
        *,
        aliases: Iterable[str] = (),
    ) -> None:
        raw_kind: object = cast(object, kind)
        if not isinstance(raw_kind, str) or not kind.strip():
            raise ValueError("kind must be a non-empty string")
        raw_cls: object = cast(object, cls)
        if not isinstance(raw_cls, type) or not issubclass(raw_cls, StatefulLayerBase):
            raise TypeError(f"cls must be a subclass of StatefulLayerBase, got {cls!r}")
        canonical = kind.strip().lower()
        self._classes[canonical] = cls
        for alias in aliases:
            a = str(alias).strip().lower()
            if a:
                self._aliases[a] = canonical

    def canonical_kind(self, kind: str) -> str:
        key = str(kind).strip().lower()
        key = self._aliases.get(key, key)
        if key not in self._classes:
            known = ", ".join(sorted(self._classes))
            raise KeyError(f"Unknown stateful layer kind {kind!r} (registered: {known})")
        return key

    def resolve(self, kind: str) -> type[StatefulLayerBase]:
        return self._classes[self.canonical_kind(kind)]

    def create(
        self,
        kind: str,
        config: Any,
        *,
        n_layers: int | None = None,
        dim: int | None = None,
    ) -> StatefulLayerBase:
        cls: Any = self.resolve(kind)
        return cls(config, n_layers=n_layers, dim=dim)

    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._classes))


def _build_default_registry() -> StatefulLayerRegistry:
    reg = StatefulLayerRegistry()
    reg.register(STATEFUL_KIND_MAMBA2, Mamba2StatefulLayer, aliases=("mamba-2", "ssd"))
    reg.register(
        STATEFUL_KIND_GATED_DELTANET,
        GatedDeltaNetStatefulLayer,
        aliases=("linear", "deltanet", "gated-deltanet", "qwen35_linear"),
    )
    reg.register(STATEFUL_KIND_RWKV7, Rwkv7StatefulLayer, aliases=("rwkv-7", "goose"))
    reg.register(
        STATEFUL_KIND_LFM3_SHORT_CONV,
        Lfm3ShortConvStatefulLayer,
        aliases=("convolution", "short_conv", "lfm2_short_conv", "lfm3"),
    )
    return reg


DEFAULT_STATEFUL_REGISTRY: Final[StatefulLayerRegistry] = _build_default_registry()


def create_stateful_layer(
    kind: str,
    config: Any,
    *,
    n_layers: int | None = None,
    dim: int | None = None,
    registry: StatefulLayerRegistry = DEFAULT_STATEFUL_REGISTRY,
) -> StatefulLayerBase:
    """Create a ``StatefulLayerBase`` instance via ``registry`` (default: ``DEFAULT_STATEFUL_REGISTRY``)."""
    return registry.create(kind, config, n_layers=n_layers, dim=dim)


class HybridStatefulRuntime:
    """Coordinates one or more stateful layer runtimes for hybrid SSM/linear-attention models."""

    def __init__(self, layers: Mapping[str, StatefulLayerBase] | None = None) -> None:
        self._layers: dict[str, StatefulLayerBase] = {}
        if layers is not None:
            for name, layer in layers.items():
                self.add(name, layer)

    def add(self, name: str, layer: StatefulLayerBase) -> None:
        raw_name: object = cast(object, name)
        if not isinstance(raw_name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        raw_layer: object = cast(object, layer)
        if not isinstance(raw_layer, StatefulLayerBase):
            raise TypeError(f"layer must be StatefulLayerBase, got {type(layer).__name__}")
        self._layers[name] = layer

    def get(self, name: str) -> StatefulLayerBase:
        if name not in self._layers:
            raise KeyError(f"No stateful layer registered under {name!r}")
        return self._layers[name]

    def __contains__(self, name: object) -> bool:
        return name in self._layers

    def __len__(self) -> int:
        return len(self._layers)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._layers)

    def reset(self) -> None:
        """Reset all managed stateful layers to zero state and pos=0."""
        for layer in self._layers.values():
            layer.reset()

    def step(
        self,
        name: str,
        layer_idx: int,
        x: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        pos: int | None = None,
    ) -> Float32Array:
        return self.get(name).step(layer_idx, x, weights, pos=pos)

    def step_sequence(
        self,
        name: str,
        layer_idx: int,
        xs: NDArray[Any],
        weights: Mapping[str, Any],
        *,
        start_pos: int | None = None,
        chunk_size: int | None = None,
    ) -> Float32Array:
        return self.get(name).step_sequence(layer_idx, xs, weights, start_pos=start_pos, chunk_size=chunk_size)

    def state_bytes(self) -> int:
        return sum(layer.state_bytes() for layer in self._layers.values())

    def is_zeroed(self) -> bool:
        return all(layer.is_zeroed() for layer in self._layers.values())

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {name: layer.snapshot() for name, layer in self._layers.items()}

    def restore(self, snap: Mapping[str, Mapping[str, Any]]) -> None:
        for name, layer in self._layers.items():
            if name not in snap:
                raise KeyError(f"Snapshot missing stateful layer {name!r}")
            layer.restore(snap[name])

    def summary(self) -> dict[str, Any]:
        return {
            "total_state_bytes": self.state_bytes(),
            "layers": {name: layer.summary() for name, layer in self._layers.items()},
        }
