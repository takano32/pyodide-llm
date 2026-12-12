// Lightweight smoke checks for modern quantization & model formats (T1409):
// Q4_K, ternary (PTQ1_0 / PQ2_0), binary (Q1_0), and a 1-layer synthetic RWKV-7 dummy.
export const FORMATS_SMOKE_PY = `
# T1409: lightweight Q4_K, ternary (PTQ1_0 / PQ2_0), binary (Q1_0), and RWKV-7 dummy smoke checks
import numpy as _np
import llama2_convert as _lc
from convert.families.rwkv7 import convert_rwkv7_checkpoint as _convert_rwkv7
from engine.rwkv7 import Rwkv7Config as _Rwkv7Config, Rwkv7State as _Rwkv7State, rwkv7_forward_step as _rwkv7_step

def _smoke_quant_format(name: str, blocks: int = 2) -> None:
    src = _lc.SOURCES[name]
    rng = _np.random.default_rng(1409 + src.size)
    raw = rng.integers(0, 256, size=(blocks, src.size), dtype=_np.uint8)
    # Zero out f16 scale/min exponent sign-bit anomalies by clamping first 4 bytes to safe small f16 (0x3c00 = 1.0)
    if src.size >= 4:
        raw[:, 0] = 0x00
        raw[:, 1] = 0x3C
    if name == "Q4_K":
        raw[:, 2] = 0x00
        raw[:, 3] = 0x38
    if name == "Q1_0" and src.size >= 2:
        raw[:, -2] = 0x00
        raw[:, -1] = 0x3C
    out = src.read(raw.tobytes())
    assert out.dtype == _np.float32 and out.shape == (blocks * src.values,), f"{name}: bad shape {out.shape}"
    assert _np.all(_np.isfinite(out)), f"{name}: non-finite values in smoke dequant"

for _fmt in ("Q4_K", "PTQ1_0", "PQ2_0", "Q1_0"):
    _smoke_quant_format(_fmt, blocks=2)

# Lightweight 1-layer RWKV-7 dummy conversion + 2-token forward smoke
_rng = _np.random.default_rng(1409)
_dim, _hd, _vocab, _ffn, _lora = 8, 4, 16, 16, 4
_nh = _dim // _hd
_rwkv_cfg = {
    "model_type": "rwkv7",
    "hidden_size": _dim,
    "num_hidden_layers": 1,
    "num_attention_heads": _nh,
    "head_dim": _hd,
    "vocab_size": _vocab,
    "intermediate_size": _ffn,
    "decay_low_rank_dim": _lora,
    "a_low_rank_dim": _lora,
    "gate_low_rank_dim": _lora,
}
def _r(*shape, scale=0.1):
    return (_rng.standard_normal(shape) * scale).astype(_np.float32)

_rwkv_tensors = {
    "emb.weight": _r(_vocab, _dim, scale=0.2),
    "ln_out.weight": (1.0 + _r(_dim, scale=0.05)).astype(_np.float32),
    "ln_out.bias": _r(_dim, scale=0.02),
    "head.weight": _r(_vocab, _dim, scale=0.2),
    "blocks.0.ln1.weight": (1.0 + _r(_dim, scale=0.05)).astype(_np.float32),
    "blocks.0.ln1.bias": _r(_dim, scale=0.02),
    "blocks.0.ln2.weight": (1.0 + _r(_dim, scale=0.05)).astype(_np.float32),
    "blocks.0.ln2.bias": _r(_dim, scale=0.02),
    "blocks.0.att.receptance.weight": _r(_dim, _dim),
    "blocks.0.att.key.weight": _r(_dim, _dim),
    "blocks.0.att.value.weight": _r(_dim, _dim),
    "blocks.0.att.output.weight": _r(_dim, _dim),
    "blocks.0.att.w0": _r(_dim),
    "blocks.0.att.w1": _r(_lora, _dim),
    "blocks.0.att.w2": _r(_dim, _lora),
    "blocks.0.att.a0": _r(_dim),
    "blocks.0.att.a1": _r(_lora, _dim),
    "blocks.0.att.a2": _r(_dim, _lora),
    "blocks.0.att.g1": _r(_lora, _dim),
    "blocks.0.att.g2": _r(_dim, _lora),
    "blocks.0.att.k_k": (1.0 + _r(_dim, scale=0.05)).astype(_np.float32),
    "blocks.0.att.k_a": (1.0 + _r(_dim, scale=0.05)).astype(_np.float32),
    "blocks.0.att.r_k": _r(_nh, _hd),
    "blocks.0.att.ln_x.weight": (1.0 + _r(_dim, scale=0.05)).astype(_np.float32),
    "blocks.0.att.ln_x.bias": _r(_dim, scale=0.02),
    "blocks.0.ffn.x_k": _np.clip(0.5 + _r(_dim, scale=0.1), 0.0, 1.0).astype(_np.float32),
    "blocks.0.ffn.key.weight": _r(_ffn, _dim),
    "blocks.0.ffn.value.weight": _r(_dim, _ffn),
}
for _nm in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
    _rwkv_tensors[f"blocks.0.att.{_nm}"] = _np.clip(0.5 + _r(_dim, scale=0.1), 0.0, 1.0).astype(_np.float32)

_cfg_d, _weights = _convert_rwkv7(_rwkv_cfg, _rwkv_tensors)
_cfg_obj = _Rwkv7Config.from_dict(_cfg_d)
_state = _Rwkv7State(_cfg_obj.n_layers, _cfg_obj.dim, _cfg_obj.n_heads, _cfg_obj.head_dim)
for _tok in (1, 3):
    _logits = _rwkv7_step(_tok, _cfg_obj, _weights, _state)
    assert _logits.shape == (_vocab,) and _np.all(_np.isfinite(_logits)), "RWKV-7 dummy smoke logits invalid"
"formats(Q4_K,ternary,binary,rwkv7):ok"
`;
