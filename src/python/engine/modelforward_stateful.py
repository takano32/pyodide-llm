"""Stateful/recurrent layer forward helpers split from engine.modelforward."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.kv_cache import Pos0InvariantReport, check_pos0_invariants, reset_pos0_state
from engine.layers import (
    delta_rule,
    head_layernorm,
    head_norm,
    l2_heads,
    rmsnorm,
    silu,
    softplus,
)
from engine.layout import linear_widths
from engine.lightning_attn import (
    LightningAttnState,
    compute_lightning_decay_slopes,
    lightning_attn_prefill,
    lightning_attn_step,
)
from engine.llama4 import (
    Llama4Config,
    Llama4KvCache,
    llama4_layer_forward_step,
)
from engine.mamba2 import (
    Mamba2Config,
    Mamba2State,
    mamba2_prefill,
    mamba2_step,
)
from engine.mla import (
    MlaCompressedKvCache,
    MlaConfig,
    mla_forward_step,
)
from engine.modelsetup import (
    lightning_attn_states,
    llama4_caches,
    mamba2_states,
    mla_caches,
    rwkv7_states,
)
from engine.rwkv7 import (
    Rwkv7Config,
    Rwkv7State,
    rwkv7_channel_mix_step,
    rwkv7_time_mix_step,
)


class StatefulForwardMixin:
    """Linear attention, Lightning, Mamba2, MLA, Llama4, and RWKV-7 forward helpers."""

    def linear_attention(self: Any, a: int, xb: NDArray[Any]) -> NDArray[Any]:
        """One token through the a-th Gated DeltaNet layer (the comment on Qwen3.5 in engine/layers.py has the rule): what the
        layer adds to x, with the layer's state moved on by this token."""
        linear, eps = self.linear, np.float32(self.rms_norm_eps)
        key_heads, value_heads, key_dim = linear["key_heads"], linear["value_heads"], linear["key_dim"]
        _, keys, _ = linear_widths(linear)
        xr = self.turned(xb)  # T237: what the two large matrices read (the gates' small ones read xb itself)
        convolved = silu(self.convolved(a, self.wqkv[a] @ xr))
        # every value head reads the key head it belongs to
        q = np.repeat(l2_heads(convolved[:keys], key_heads) * np.float32(1.0 / math.sqrt(key_dim)), value_heads // key_heads, axis=0)
        k = np.repeat(l2_heads(convolved[keys:2 * keys], key_heads), value_heads // key_heads, axis=0)
        v = convolved[2 * keys:].reshape(value_heads, -1)
        beta = 1.0 / (1.0 + np.exp(-(self.wb[a] @ xb)))
        decay = np.exp(self.decay[a] * softplus(self.wa[a] @ xb + self.dt_bias[a]))
        read = delta_rule(self.delta_state[a], q, k, v, beta.astype(np.float32), decay.astype(np.float32))
        read = self.delta_norm[a] * read / np.sqrt((read * read).mean(axis=1, keepdims=True) + eps)
        z = (self.wz[a] @ xr).reshape(value_heads, -1)
        if linear.get("norm_gate") == "sigmoid":
            z_gate = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-z, np.float32(-80.0), np.float32(80.0))))
            read = read * z_gate
        else:
            read = read * silu(z)
        if self.tiled:  # T363: the matrix's columns are every key head's first value head, then every second, ...
            read = read.reshape(key_heads, value_heads // key_heads, -1).swapaxes(0, 1)
        return self.wout[a] @ self.turned(read.reshape(-1))

    def convolved(self: Any, a: int, values: NDArray[Any]) -> NDArray[Any]:
        """The causal convolution of the a-th layer that has one (a linear-attention layer's, an LFM2's convolution
        layer's): each channel of values with its own taps over this token and the taps - 1 before it, the oldest tap
        first, and the layer's state moved on by this token."""
        taps, before = self.conv[a], self.conv_state[a]
        out = (taps[:-1] * before).sum(axis=0) + taps[-1] * values
        before[:-1] = before[1:]
        before[-1] = values
        return out

    def short_convolution(self: Any, a: int, xb: NDArray[Any]) -> NDArray[Any]:
        """One token through the a-th convolution layer of an LFM2 (the comment on LFM2 in engine/layers.py has the rule):
        what the layer adds to x, with the layer's state moved on by this token."""
        dim = self.dim
        mixed = self.win[a] @ xb  # B, C and what B multiplies, dim values each
        return self.wout[a] @ (mixed[dim:2 * dim] * self.convolved(a, mixed[:dim] * mixed[2 * dim:]))

    def _lightning_slopes(self: Any, a: int, n_heads: int, *, layer_idx: int | None = None) -> NDArray[Any]:
        """T3083: resolve per-head decay slopes for Lightning Attention layer slot `a`."""
        slopes = getattr(self, "lightning_slopes", None)
        if slopes is not None:
            arr = np.asarray(slopes, dtype=np.float32)
            return arr[a] if arr.ndim == 2 else arr
        idx = a if layer_idx is None else int(layer_idx)
        num_layers = max(int(getattr(self, "n_layers", idx + 1)), idx + 1)
        return compute_lightning_decay_slopes(n_heads, layer_idx=idx, num_layers=num_layers)

    def _ensure_lightning_state(self: Any, a: int, n_heads: int, d_k: int, d_v: int) -> NDArray[Any]:
        """T3083: allocate `self.lightning_state` lazily when a model configures Lightning Attention."""
        state_buf = getattr(self, "lightning_state", None)
        if state_buf is None:
            cfg = getattr(self, "lightning_attn", None)
            layers_cfg = cast(dict[str, Any], cfg).get("layers") if isinstance(cfg, dict) else None
            n_slots = max(len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", a + 1)), a + 1)
            alloc_cfg = {"n_heads": int(n_heads), "d_k": int(d_k), "d_v": int(d_v)}
            state_buf = lightning_attn_states(alloc_cfg, n_slots, int(getattr(self, "dim", d_k)))["lightning_state"]
            self.lightning_state = state_buf
        return state_buf

    def lightning_attention(self: Any, a: int, xb: NDArray[Any], *, layer_idx: int | None = None, facts: dict[str, Any] | None = None) -> NDArray[Any]:
        """T3083: one token through Lightning Attention layer slot `a`, updating `self.lightning_state[a]`."""
        eps = self.rms_norm_eps
        layer_norm = self.layer_norm
        xr = self.turned(xb)
        use_facts = facts if facts is not None else (self.layers[layer_idx] if layer_idx is not None else self.layers[a])
        named = "_wide" if use_facts["wide"] else ""
        at, size, kept = use_facts["stack"], use_facts["head"], use_facts["kept"]
        wq, wo = getattr(self, "wq" + named), getattr(self, "wo" + named)
        qv = wq[at] @ xr
        wk = getattr(self, "wk" + named)
        wv = getattr(self, "wv" + named)
        kv = wk[kept] @ xr if kept >= 0 else wk[a] @ xr
        vv = wv[kept] @ xr if kept >= 0 else wv[a] @ xr
        if self.bq is not None:
            qv = qv + self.bq[a]
        if self.bk is not None:
            kv = kv + self.bk[a]
        if self.bv is not None:
            vv = vv + self.bv[a]
        if self.clip_qkv > 0.0:
            clip_lim = np.float32(self.clip_qkv)
            qv = np.clip(qv, -clip_lim, clip_lim)
            kv = np.clip(kv, -clip_lim, clip_lim)
            vv = np.clip(vv, -clip_lim, clip_lim)
        q_norm = getattr(self, "q_norm" + named)
        if q_norm is not None:
            qn_fn = head_layernorm if layer_norm else head_norm
            qv = qn_fn(qv, q_norm[at], eps)
            if kept >= 0:
                kv = qn_fn(kv, getattr(self, "k_norm" + named)[kept], eps)
        if self.value_norm and kept >= 0:
            vv = head_norm(vv, np.ones(size, dtype=np.float32), eps)

        n_heads = int(self.n_heads)
        l_kv_heads = int(use_facts["kv_heads"])
        d_k = size
        d_v = size
        q = qv.reshape(n_heads, d_k)
        k = kv.reshape(l_kv_heads, d_k)
        v = vv.reshape(l_kv_heads, d_v)
        if l_kv_heads != n_heads:
            kv_mul = n_heads // l_kv_heads
            k = np.repeat(k, kv_mul, axis=0)
            v = np.repeat(v, kv_mul, axis=0)

        cfg = getattr(self, "lightning_attn", None)
        scale = cast(dict[str, Any], cfg).get("scale") if isinstance(cfg, dict) else None
        slopes = self._lightning_slopes(a, n_heads, layer_idx=layer_idx)
        state_buf = self._ensure_lightning_state(a, n_heads, d_k, d_v)
        prev_state = LightningAttnState(kv=state_buf[a])
        out, next_state = lightning_attn_step(q, k, v, prev_state, slopes, scale=scale)
        state_buf[a] = next_state.kv

        attended = out.reshape(-1)
        if self.wg is not None:
            attended = attended / (1.0 + np.exp(-(self.wg[a] @ xr)))
        if self.head_gate is not None:
            attended = (attended.reshape(-1, size) / (1.0 + np.exp(-(self.head_gate[a] @ xr)))[:, None]).reshape(-1)
        if self.rms_att_sub_weight is not None:
            attended = rmsnorm(attended, self.rms_att_sub_weight[a], eps)
        attended = wo[at] @ self.turned(attended)
        if self.bo is not None:
            attended = attended + self.bo[a]
        return attended

    def lightning_attention_prefill(
        self: Any,
        a: int,
        q: NDArray[Any],
        k: NDArray[Any],
        v: NDArray[Any],
        *,
        layer_idx: int | None = None,
        chunk_size: int = 32,
        scale: float | None = None,
    ) -> tuple[NDArray[Any], LightningAttnState]:
        """T3083: chunked causal prefill for Lightning Attention layer slot `a`, updating `self.lightning_state[a]`."""
        q_arr = np.asarray(q, dtype=np.float32)
        n_heads, d_k = int(q_arr.shape[1]), int(q_arr.shape[2])
        d_v = int(np.asarray(v).shape[2])
        slopes = self._lightning_slopes(a, n_heads, layer_idx=layer_idx)
        state_buf = self._ensure_lightning_state(a, n_heads, d_k, d_v)
        init_state = LightningAttnState(kv=state_buf[a])
        out, final_state = lightning_attn_prefill(
            q_arr,
            k,
            v,
            slopes,
            initial_state=init_state,
            chunk_size=chunk_size,
            scale=scale,
        )
        state_buf[a] = final_state.kv
        return out, final_state

    def _mamba2_slot(self: Any, a: int, layer_idx: int | None = None) -> int:
        """T3084: resolve dense Mamba2 state slot index for hybrid mixed-layer stacks."""
        raw_cfg = getattr(self, "mamba2", None)
        if isinstance(raw_cfg, Mapping) and layer_idx is not None:
            layers_cfg = cast(Mapping[str, Any], raw_cfg).get("layers")
            if layers_cfg is not None:
                layers_list = list(layers_cfg)
                if layer_idx in layers_list:
                    return layers_list.index(layer_idx)
        return int(a)

    def _mamba2_config(self: Any, *, n_slots: int | None = None) -> Mamba2Config:
        """T3084: build a `Mamba2Config` from `self.mamba2` (dict or `Mamba2Config`)."""
        raw_cfg = getattr(self, "mamba2", None)
        if isinstance(raw_cfg, Mamba2Config):
            if n_slots is None or raw_cfg.n_layers == n_slots:
                return raw_cfg
            return Mamba2Config(
                d_model=raw_cfg.d_model,
                n_heads=raw_cfg.n_heads,
                head_dim=raw_cfg.head_dim,
                state_size=raw_cfg.state_size,
                n_groups=raw_cfg.n_groups,
                conv_kernel=raw_cfg.conv_kernel,
                n_layers=int(n_slots),
                rms_norm_eps=raw_cfg.rms_norm_eps,
                norm_before_gate=raw_cfg.norm_before_gate,
                chunk_size=raw_cfg.chunk_size,
                dt_limit=raw_cfg.dt_limit,
            )
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("mamba2 layer requires `self.mamba2` config (dict or Mamba2Config)")
        merged: dict[str, Any] = dict(cast(Mapping[str, Any], raw_cfg))
        if "d_model" not in merged and "hidden_size" not in merged:
            merged["d_model"] = int(getattr(self, "dim", 0))
        if "rms_norm_eps" not in merged:
            merged["rms_norm_eps"] = float(getattr(self, "rms_norm_eps", 1e-5))
        if n_slots is not None:
            merged["n_layers"] = int(n_slots)
        elif "n_layers" not in merged and "num_hidden_layers" not in merged:
            layers_cfg = merged.get("layers")
            merged["n_layers"] = len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", 1))
        return Mamba2Config.from_dict(merged)

    def _ensure_mamba2_state(
        self: Any,
        slot: int,
        cfg: Mamba2Config,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """T3084: allocate `mamba2_conv_state` and `mamba2_ssm_state` lazily when not pre-allocated."""
        conv_buf = getattr(self, "mamba2_conv_state", None)
        ssm_buf = getattr(self, "mamba2_ssm_state", None)
        if conv_buf is None or ssm_buf is None:
            raw_cfg = getattr(self, "mamba2", None)
            layers_cfg = cast(Mapping[str, Any], raw_cfg).get("layers") if isinstance(raw_cfg, Mapping) else None
            n_slots = max(
                len(layers_cfg) if layers_cfg is not None else int(cfg.n_layers),
                slot + 1,
            )
            alloc_cfg = {
                "n_heads": int(cfg.n_heads),
                "head_dim": int(cfg.head_dim),
                "state_size": int(cfg.state_size),
                "n_groups": int(cfg.n_groups),
                "conv_kernel": int(cfg.conv_kernel),
            }
            allocated = mamba2_states(alloc_cfg, n_slots, int(getattr(self, "dim", cfg.d_model)))
            conv_buf = allocated["mamba2_conv_state"]
            ssm_buf = allocated["mamba2_ssm_state"]
            self.mamba2_conv_state = conv_buf
            self.mamba2_ssm_state = ssm_buf
        return conv_buf, ssm_buf

    def _mamba2_layer_weights(
        self: Any,
        a: int,
        slot: int,
        *,
        layer_idx: int | None = None,
    ) -> Mapping[str, Any]:
        """T3084: resolve per-layer Mamba2 weight dictionary from `self.mamba2_weights`."""
        all_weights = getattr(self, "mamba2_weights", None)
        if all_weights is None:
            raise ValueError("mamba2 layer requires `self.mamba2_weights`")
        if isinstance(all_weights, Mapping):
            w_map = cast(Mapping[Any, Any], all_weights)
            if layer_idx is not None and layer_idx in w_map:
                return cast(Mapping[str, Any], w_map[layer_idx])
            if slot in w_map:
                return cast(Mapping[str, Any], w_map[slot])
            if a in w_map:
                return cast(Mapping[str, Any], w_map[a])
            return {
                str(k): (None if v is None else v[slot])
                for k, v in w_map.items()
            }
        return all_weights[slot]

    @staticmethod
    def _mamba2_state_view(
        cfg: Mamba2Config,
        conv_buf: NDArray[Any],
        ssm_buf: NDArray[Any],
    ) -> Mamba2State:
        """T3084: wrap persistent state buffers in a `Mamba2State` view without copying."""
        view = Mamba2State.__new__(Mamba2State)
        view.cfg = cfg
        view.pos = 0
        view.conv_state = conv_buf
        view.ssm_state = ssm_buf
        return view

    def mamba2_layer(
        self: Any,
        a: int,
        xb: NDArray[Any],
        *,
        layer_idx: int | None = None,
        facts: dict[str, Any] | None = None,
    ) -> NDArray[Any]:
        """T3084: run one token through Mamba2 SSM layer slot `a`, updating persistent states in place."""
        del facts
        slot = self._mamba2_slot(a, layer_idx=layer_idx)
        cfg = self._mamba2_config()
        conv_buf, ssm_buf = self._ensure_mamba2_state(slot, cfg)
        weights = self._mamba2_layer_weights(a, slot, layer_idx=layer_idx)
        state_view = self._mamba2_state_view(cfg, conv_buf, ssm_buf)
        return mamba2_step(self.turned(xb), weights, cfg, state_view, layer_idx=slot)

    def mamba2_layer_prefill(
        self: Any,
        a: int,
        x_seq: NDArray[Any],
        *,
        layer_idx: int | None = None,
    ) -> tuple[NDArray[Any], Mamba2State]:
        """T3084: chunked SSD prefill for Mamba2 SSM layer slot `a`, updating persistent states in place."""
        slot = self._mamba2_slot(a, layer_idx=layer_idx)
        cfg = self._mamba2_config()
        conv_buf, ssm_buf = self._ensure_mamba2_state(slot, cfg)
        weights = self._mamba2_layer_weights(a, slot, layer_idx=layer_idx)
        state_view = self._mamba2_state_view(cfg, conv_buf, ssm_buf)
        out = mamba2_prefill(x_seq, weights, cfg, state_view, layer_idx=slot)
        return out, state_view

    def _mla_slot(self: Any, a: int, layer_idx: int | None = None) -> int:
        """T3138.1.1: resolve dense MLA cache slot index for full or hybrid MLA stacks."""
        raw_cfg = getattr(self, "mla", None)
        if isinstance(raw_cfg, Mapping) and layer_idx is not None:
            layers_cfg = cast(Mapping[str, Any], raw_cfg).get("layers")
            if layers_cfg is not None:
                layers_list = list(layers_cfg)
                if layer_idx in layers_list:
                    return layers_list.index(layer_idx)
        return int(a)

    def _mla_config(self: Any) -> MlaConfig:
        """T3138.1.1: build a `MlaConfig` from `self.mla` (dict or `MlaConfig`)."""
        raw_cfg = getattr(self, "mla", None)
        if isinstance(raw_cfg, MlaConfig):
            return raw_cfg
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("mla layer requires `self.mla` config (dict or MlaConfig)")
        cfg_map = cast(Mapping[str, Any], raw_cfg)
        return MlaConfig(
            dim=int(cfg_map.get("dim", getattr(self, "dim", 0))),
            n_heads=int(cfg_map.get("n_heads", getattr(self, "n_heads", 0))),
            kv_lora_rank=int(cfg_map["kv_lora_rank"]),
            qk_nope_head_dim=int(cfg_map["qk_nope_head_dim"]),
            qk_rope_head_dim=int(cfg_map["qk_rope_head_dim"]),
            v_head_dim=int(cfg_map["v_head_dim"]),
            q_lora_rank=None if cfg_map.get("q_lora_rank") is None else int(cfg_map["q_lora_rank"]),
            rope_theta=float(cfg_map.get("rope_theta", getattr(self, "rope_theta", 10000.0))),
            rms_norm_eps=float(cfg_map.get("rms_norm_eps", getattr(self, "rms_norm_eps", 1e-6))),
            max_seq_len=int(cfg_map.get("max_seq_len", getattr(self, "seq_len", 4096))),
        )

    def _ensure_mla_cache(self: Any, slot: int, cfg: MlaConfig) -> MlaCompressedKvCache:
        """T3138.1.1: allocate `self.mla_cache` lazily when not pre-allocated."""
        cache = getattr(self, "mla_cache", None)
        if cache is None:
            raw_cfg = getattr(self, "mla", None)
            cfg_map = cast(Mapping[str, Any], raw_cfg) if isinstance(raw_cfg, Mapping) else None
            layers_cfg = cfg_map.get("layers") if cfg_map is not None else None
            n_slots = max(
                len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", slot + 1)),
                slot + 1,
            )
            cache_dtype = cfg_map.get("cache_dtype", cfg_map.get("dtype", "float32")) if cfg_map is not None else "float32"
            cache = mla_caches(cfg, n_slots, max_seq_len=cfg.max_seq_len, dtype=cache_dtype)["mla_cache"]
            self.mla_cache = cache
        return cache

    def _mla_layer_weights(
        self: Any,
        a: int,
        slot: int,
        *,
        layer_idx: int | None = None,
    ) -> Mapping[str, Any]:
        """T3138.1.1: resolve per-layer MLA weight dictionary from `self.mla_weights`."""
        all_weights = getattr(self, "mla_weights", None)
        if all_weights is None:
            raise ValueError("mla layer requires `self.mla_weights`")
        if isinstance(all_weights, Mapping):
            w_map = cast(Mapping[Any, Any], all_weights)
            if layer_idx is not None and layer_idx in w_map:
                return cast(Mapping[str, Any], w_map[layer_idx])
            if slot in w_map:
                return cast(Mapping[str, Any], w_map[slot])
            if a in w_map:
                return cast(Mapping[str, Any], w_map[a])
            return {
                str(k): (None if v is None else v[slot])
                for k, v in w_map.items()
            }
        return all_weights[slot]

    def mla_attention(
        self: Any,
        a: int,
        xb: NDArray[Any],
        pos: int,
        *,
        layer_idx: int | None = None,
        facts: dict[str, Any] | None = None,
    ) -> NDArray[Any]:
        """T3138.1.1: run one token through DeepSeek MLA layer slot `a`, updating `self.mla_cache`."""
        del facts
        slot = self._mla_slot(a, layer_idx=layer_idx)
        cfg = self._mla_config()
        cache = self._ensure_mla_cache(slot, cfg)
        weights = self._mla_layer_weights(a, slot, layer_idx=layer_idx)
        raw_cfg = getattr(self, "mla", None)
        absorbed = bool(
            cast(Mapping[str, Any], raw_cfg).get("absorbed", False)
            if isinstance(raw_cfg, Mapping)
            else getattr(self, "mla_absorbed", False)
        )
        attended = mla_forward_step(self.turned(xb), pos, slot, cfg, weights, cache, absorbed=absorbed)
        if getattr(self, "bo", None) is not None:
            attended = attended + self.bo[a]
        return attended

    def _llama4_config(self: Any) -> Llama4Config:
        """T3138.1.2: build a `Llama4Config` from `self.llama4` (dict or `Llama4Config`)."""
        raw_cfg = getattr(self, "llama4", None)
        if isinstance(raw_cfg, Llama4Config):
            return raw_cfg
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("llama4 layer requires `self.llama4` config (dict or Llama4Config)")
        merged: dict[str, Any] = dict(cast(Mapping[str, Any], raw_cfg))
        n_layers = int(merged.get("n_layers", getattr(self, "n_layers", 1)))
        merged.setdefault("dim", int(getattr(self, "dim", 0)))
        merged.setdefault("n_layers", n_layers)
        merged.setdefault("n_heads", int(getattr(self, "n_heads", 0)))
        merged.setdefault("n_kv_heads", int(getattr(self, "n_kv_heads", 0)))
        merged.setdefault("head_dim", int(getattr(self, "head_size", 0)))
        merged.setdefault("max_seq_len", int(getattr(self, "seq_len", 8192)))
        merged.setdefault("rms_norm_eps", float(getattr(self, "rms_norm_eps", 1e-5)))
        merged.setdefault("nope_layers", (False,) * n_layers)
        merged.setdefault("moe_layers", (False,) * n_layers)
        return Llama4Config.from_dict(merged)

    def _llama4_layer_params(
        self: Any,
        layer_idx: int,
        facts: Mapping[str, Any],
    ) -> tuple[bool, int, bool, float, float, bool]:
        """T3138.1.2: resolve (is_nope, chunk_size, use_temp, floor_scale, attn_scale, use_qk_norm) for attention."""
        raw_cfg = getattr(self, "llama4", None)
        if isinstance(raw_cfg, Llama4Config):
            is_nope = bool(raw_cfg.nope_layers[layer_idx]) if layer_idx < len(raw_cfg.nope_layers) else not bool(facts.get("rope", True))
            return (
                is_nope,
                int(raw_cfg.attention_chunk_size),
                bool(raw_cfg.use_temperature_tuning),
                float(raw_cfg.floor_scale),
                float(raw_cfg.attn_scale),
                bool(raw_cfg.use_qk_norm),
            )
        if not isinstance(raw_cfg, Mapping):
            return (not bool(facts.get("rope", True)), 8192, True, 8192.0, 0.1, False)
        cfg_map = cast(Mapping[str, Any], raw_cfg)
        nope_layers = cfg_map.get("nope_layers", ())
        is_nope = bool(nope_layers[layer_idx]) if layer_idx < len(nope_layers) else not bool(facts.get("rope", True))
        return (
            is_nope,
            int(cfg_map.get("attention_chunk_size", 8192)),
            bool(cfg_map.get("use_temperature_tuning", True)),
            float(cfg_map.get("floor_scale", 8192.0)),
            float(cfg_map.get("attn_scale", 0.1)),
            bool(cfg_map.get("use_qk_norm", False)),
        )

    def _ensure_llama4_cache(self: Any, cfg: Llama4Config) -> Llama4KvCache:
        """T3138.1.2: allocate `self.llama4_cache` lazily when not pre-allocated."""
        cache = getattr(self, "llama4_cache", None)
        if cache is None:
            cache = llama4_caches(cfg)["llama4_cache"]
            self.llama4_cache = cache
        return cache

    def _llama4_layer_weights(self: Any, layer_idx: int) -> Mapping[str, Any]:
        """T3138.1.2: resolve per-layer Llama 4 weight mapping from `self.llama4_weights`."""
        all_weights = getattr(self, "llama4_weights", None)
        if all_weights is None:
            raise ValueError("llama4 layer requires `self.llama4_weights`")
        if isinstance(all_weights, Mapping):
            w_map = cast(Mapping[Any, Any], all_weights)
            if layer_idx in w_map:
                return cast(Mapping[str, Any], w_map[layer_idx])
            if "layers" in w_map:
                return cast(Mapping[str, Any], w_map["layers"][layer_idx])
        return cast(Mapping[str, Any], all_weights[layer_idx])

    def llama4_layer(
        self: Any,
        layer_idx: int,
        x: NDArray[Any],
        pos: int,
        *,
        facts: dict[str, Any] | None = None,
    ) -> NDArray[Any]:
        """T3138.1.2: run one full Llama 4 decoder layer (iRoPE, chunked local attn, temp scaling, MoE/FFN)."""
        del facts
        cfg = self._llama4_config()
        cache = self._ensure_llama4_cache(cfg)
        weights = self._llama4_layer_weights(layer_idx)
        return llama4_layer_forward_step(x, pos, layer_idx, cfg, weights, cache)

    def _rwkv7_slot(self: Any, a: int, layer_idx: int | None = None) -> int:
        """T3138.1.3: resolve dense RWKV-7 state slot index for full or hybrid RWKV-7 stacks."""
        raw_cfg = getattr(self, "rwkv7", None)
        if isinstance(raw_cfg, Mapping) and layer_idx is not None:
            layers_cfg = cast(Mapping[str, Any], raw_cfg).get("layers")
            if layers_cfg is not None:
                layers_list = list(layers_cfg)
                if layer_idx in layers_list:
                    return layers_list.index(layer_idx)
        return int(a)

    def _rwkv7_config(self: Any, *, n_slots: int | None = None) -> Rwkv7Config:
        """T3138.1.3: build a `Rwkv7Config` from `self.rwkv7` (dict or `Rwkv7Config`)."""
        raw_cfg = getattr(self, "rwkv7", None)
        if isinstance(raw_cfg, Rwkv7Config):
            if n_slots is None or raw_cfg.n_layers == n_slots:
                return raw_cfg
            return Rwkv7Config(
                dim=raw_cfg.dim,
                n_layers=int(n_slots),
                n_heads=raw_cfg.n_heads,
                head_dim=raw_cfg.head_dim,
                vocab_size=raw_cfg.vocab_size,
                ffn_dim=raw_cfg.ffn_dim,
                decay_lora=raw_cfg.decay_lora,
                a_lora=raw_cfg.a_lora,
                g_lora=raw_cfg.g_lora,
                layer_norm_eps=raw_cfg.layer_norm_eps,
                group_norm_eps=raw_cfg.group_norm_eps,
            )
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("rwkv7 layer requires `self.rwkv7` config (dict or Rwkv7Config)")
        merged: dict[str, Any] = dict(cast(Mapping[str, Any], raw_cfg))
        merged.setdefault("dim", int(getattr(self, "dim", 0)))
        if n_slots is not None:
            merged["n_layers"] = int(n_slots)
        elif "n_layers" not in merged:
            layers_cfg = merged.get("layers")
            merged["n_layers"] = len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", 1))
        merged.setdefault("n_heads", int(getattr(self, "n_heads", 0)))
        merged.setdefault("head_dim", int(getattr(self, "head_size", 0)))
        merged.setdefault("ffn_dim", int(merged["dim"]) * 4)
        merged.setdefault("decay_lora", 1)
        merged.setdefault("a_lora", 1)
        merged.setdefault("g_lora", 1)
        merged.setdefault("layer_norm_eps", float(getattr(self, "rms_norm_eps", 1e-5)))
        return Rwkv7Config.from_dict(merged)

    def _ensure_rwkv7_state(self: Any, slot: int, cfg: Rwkv7Config) -> Rwkv7State:
        """T3138.1.3: allocate `self.rwkv7_state` lazily when not pre-allocated."""
        state = getattr(self, "rwkv7_state", None)
        if state is None:
            raw_cfg = getattr(self, "rwkv7", None)
            layers_cfg = cast(Mapping[str, Any], raw_cfg).get("layers") if isinstance(raw_cfg, Mapping) else None
            n_slots = max(
                len(layers_cfg) if layers_cfg is not None else int(cfg.n_layers),
                slot + 1,
            )
            allocated = rwkv7_states(cfg, n_slots, int(getattr(self, "dim", cfg.dim)))
            state = allocated["rwkv7_state"]
            self.rwkv7_state = state
            self.rwkv7_att_x_prev = allocated["rwkv7_att_x_prev"]
            self.rwkv7_wkv_state = allocated["rwkv7_wkv_state"]
            self.rwkv7_ffn_x_prev = allocated["rwkv7_ffn_x_prev"]
        return state

    def _rwkv7_layer_weights(
        self: Any,
        a: int,
        slot: int,
        *,
        layer_idx: int | None = None,
    ) -> Mapping[str, Any]:
        """T3138.1.3: resolve per-layer RWKV-7 weight dictionary from `self.rwkv7_weights`."""
        all_weights = getattr(self, "rwkv7_weights", None)
        if all_weights is None:
            raise ValueError("rwkv7 layer requires `self.rwkv7_weights`")
        if isinstance(all_weights, Mapping):
            w_map = cast(Mapping[Any, Any], all_weights)
            if layer_idx is not None and layer_idx in w_map:
                return cast(Mapping[str, Any], w_map[layer_idx])
            if slot in w_map:
                return cast(Mapping[str, Any], w_map[slot])
            if a in w_map:
                return cast(Mapping[str, Any], w_map[a])
            if "layers" in w_map:
                return cast(Mapping[str, Any], w_map["layers"][slot])
            return {
                str(k): (None if v is None else v[slot])
                for k, v in w_map.items()
            }
        return all_weights[slot]

    def _rwkv7_has_channel_mix(self: Any, a: int, *, layer_idx: int | None = None) -> bool:
        """T3138.1.3: return True when RWKV-7 layer weights include Channel-Mixing FFN tensors."""
        slot = self._rwkv7_slot(a, layer_idx=layer_idx)
        weights = self._rwkv7_layer_weights(a, slot, layer_idx=layer_idx)
        return "ffn_key" in weights and "ffn_value" in weights

    def rwkv7_layer(
        self: Any,
        a: int,
        x: NDArray[Any],
        *,
        layer_idx: int | None = None,
        facts: dict[str, Any] | None = None,
    ) -> NDArray[Any]:
        """T3138.1.3: run one token through RWKV-7 Goose layer slot `a`, updating O(1) `self.rwkv7_state`."""
        del facts
        slot = self._rwkv7_slot(a, layer_idx=layer_idx)
        cfg = self._rwkv7_config()
        state = self._ensure_rwkv7_state(slot, cfg)
        weights = self._rwkv7_layer_weights(a, slot, layer_idx=layer_idx)
        out = rwkv7_time_mix_step(x, slot, cfg, weights, state)
        if "ffn_key" in weights and "ffn_value" in weights:
            out = rwkv7_channel_mix_step(out, slot, weights, state)
        return out

    def reset_stateful_runtime(self: Any) -> None:
        """T3138.3.1 / T314: Reset unified stateful runtime and pos-0 caches/states."""
        reset_pos0_state(self)

    def stateful_runtime_bytes(self: Any) -> int:
        """T3138.3.1: Total recurrent/conv state bytes managed by ``self.stateful_runtime``."""
        rt = getattr(self, "stateful_runtime", None)
        if rt is not None and callable(getattr(rt, "state_bytes", None)):
            return int(rt.state_bytes())
        total = 0
        for attr in ("conv_state", "delta_state", "mamba2_conv_state", "mamba2_ssm_state", "lightning_state"):
            arr = getattr(self, attr, None)
            if isinstance(arr, np.ndarray):
                total += int(arr.nbytes)
        rwkv_state = getattr(self, "rwkv7_state", None)
        if rwkv_state is not None:
            total += int(getattr(rwkv_state, "memory_bytes", 0))
        return total

    def check_pos0_invariants(self: Any, *, expect_post_pos0: bool = False) -> Pos0InvariantReport:
        """T314: Check pos-0 KV and conv/recurrent cache invariants on this model."""
        return check_pos0_invariants(self, expect_post_pos0=expect_post_pos0)

    def hidden_states(self: Any, tokens: Sequence[int], pos: int = 0) -> NDArray[Any]:
        """T318: final-normed hidden states for every token in tokens at pos, pos + 1, ... as (len(tokens), dim) float32,
        skipping the classifier matmul."""
        if not tokens:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.forward(int(token), pos + i, need_logits=False, return_hidden=True)
                         for i, token in enumerate(tokens)])

    def forward_embeddings(self: Any, embeddings: ArrayLike, pos: int = 0, need_logits: bool = False) -> Any:
        """T284: feed precomputed (N, dim) embeddings (e.g. from engine/mmproj.py) at positions pos .. pos + N - 1."""
        rows = np.asarray(embeddings, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings of shape (N, {self.dim}), got {rows.shape}")
        logits = None
        last = len(rows) - 1
        for i, row in enumerate(rows):
            logits = self.forward(0, pos + i, need_logits=need_logits and i == last, embedding=row)
        return logits

    def follow(self: Any, pos: int) -> None:
        """T229: the linear-attention layers' state is what the tokens before this position left, so position 0 clears
        it and every other position has to be the one after the last. Keys and values could be written again at any
        position; a state cannot, and a token out of turn would compute on the wrong one without a word. T260: an
        LFM2's convolution layers' state the same."""
        if pos == 0:
            for name in self.states:
                getattr(self, name).fill(0.0)
        elif pos != self.state_at:
            raise ValueError(f"This model keeps a state from token to token: position {self.state_at} comes next "
                             f"(or 0, to begin again), not {pos}.")
        self.state_at = pos + 1
