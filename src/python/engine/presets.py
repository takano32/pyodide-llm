"""Preset serialization, validation, and URL query codec (T932.2.1)."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

PRESET_SCHEMA_VERSION = 1
MAX_NAME_LENGTH = 120
MAX_MODEL_LENGTH = 200
MAX_SYSTEM_PROMPT_LENGTH = 8192
MAX_ENCODED_QUERY_LENGTH = 16384

ALLOWED_KEYS = frozenset(
    {
        "schema_version",
        "name",
        "model",
        "system_prompt",
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "repeat_penalty",
        "seed",
    }
)


class PresetError(ValueError):
    """Raised when a preset payload is malformed or out of valid bounds."""


@dataclass(frozen=True)
class PresetConfig:
    name: str
    model: str
    system_prompt: str = ""
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 512
    repeat_penalty: float = 1.1
    seed: int | None = None
    schema_version: int = PRESET_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "schema_version": self.schema_version,
            "name": self.name,
            "model": self.model,
            "system_prompt": self.system_prompt,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": self.max_tokens,
            "repeat_penalty": self.repeat_penalty,
        }
        if self.seed is not None:
            data["seed"] = self.seed
        return data


def _require_str(raw: Mapping[str, object], key: str, *, max_len: int, allow_empty: bool = False) -> str:
    val = raw.get(key)
    if not isinstance(val, str):
        raise PresetError(f"{key} must be a string")
    cleaned = val.strip() if not allow_empty else val
    if not allow_empty and not cleaned:
        raise PresetError(f"{key} must not be empty")
    if len(cleaned) > max_len:
        raise PresetError(f"{key} exceeds max length {max_len}")
    return cleaned


def _require_float(
    raw: Mapping[str, object],
    key: str,
    *,
    default: float,
    lo: float,
    hi: float,
    lo_inclusive: bool = True,
) -> float:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PresetError(f"{key} must be a finite number")
    num = float(val)
    if not math.isfinite(num):
        raise PresetError(f"{key} must be finite")
    if (num < lo if lo_inclusive else num <= lo) or num > hi:
        raise PresetError(f"{key} out of range ({lo}..{hi})")
    return num


def _require_int(
    raw: Mapping[str, object],
    key: str,
    *,
    default: int,
    lo: int,
    hi: int,
) -> int:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int):
        raise PresetError(f"{key} must be an integer")
    if val < lo or val > hi:
        raise PresetError(f"{key} out of range ({lo}..{hi})")
    return val


def validate_preset(raw: object) -> PresetConfig:
    """Validate an untrusted dict and return a normalized PresetConfig."""
    if not isinstance(raw, Mapping):
        raise PresetError("preset must be a JSON object")
    raw_map = cast(Mapping[str, object], raw)

    unknown = set(raw_map.keys()) - ALLOWED_KEYS
    if unknown:
        raise PresetError(f"unknown preset keys: {', '.join(sorted(str(k) for k in unknown))}")

    schema_version = _require_int(
        raw_map, "schema_version", default=PRESET_SCHEMA_VERSION, lo=1, hi=PRESET_SCHEMA_VERSION
    )
    name = _require_str(raw_map, "name", max_len=MAX_NAME_LENGTH, allow_empty=False)
    model = _require_str(raw_map, "model", max_len=MAX_MODEL_LENGTH, allow_empty=False)
    system_prompt = (
        _require_str(raw_map, "system_prompt", max_len=MAX_SYSTEM_PROMPT_LENGTH, allow_empty=True)
        if "system_prompt" in raw_map
        else ""
    )
    temperature = _require_float(raw_map, "temperature", default=0.7, lo=0.0, hi=5.0)
    top_p = _require_float(raw_map, "top_p", default=0.9, lo=0.0, hi=1.0, lo_inclusive=False)
    top_k = _require_int(raw_map, "top_k", default=40, lo=0, hi=10000)
    max_tokens = _require_int(raw_map, "max_tokens", default=512, lo=1, hi=65536)
    repeat_penalty = _require_float(raw_map, "repeat_penalty", default=1.1, lo=0.5, hi=3.0)

    seed_raw = raw_map.get("seed")
    seed: int | None
    if seed_raw is None:
        seed = None
    elif isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
        raise PresetError("seed must be an integer or null")
    elif seed_raw < 0 or seed_raw > 2**31 - 1:
        raise PresetError("seed out of range (0..2147483647)")
    else:
        seed = seed_raw

    return PresetConfig(
        name=name,
        model=model,
        system_prompt=system_prompt,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        repeat_penalty=repeat_penalty,
        seed=seed,
        schema_version=schema_version,
    )


def serialize_preset_json(preset: PresetConfig) -> str:
    """Serialize a validated PresetConfig to deterministic compact JSON."""
    validated = validate_preset(preset.to_dict())
    return json.dumps(validated.to_dict(), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def deserialize_preset_json(text: str) -> PresetConfig:
    """Parse and validate a JSON string into a PresetConfig."""
    if not isinstance(cast(object, text), str) or not text.strip():
        raise PresetError("preset JSON must be a non-empty string")
    if len(text) > MAX_ENCODED_QUERY_LENGTH:
        raise PresetError("preset JSON exceeds maximum allowed size")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PresetError(f"invalid preset JSON: {exc.msg}") from exc
    return validate_preset(parsed)


def encode_preset_query(preset: PresetConfig) -> str:
    """Encode a PresetConfig as URL-safe Base64 (without trailing '=' padding)."""
    payload = serialize_preset_json(preset).encode("utf-8")
    token = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    if len(token) > MAX_ENCODED_QUERY_LENGTH:
        raise PresetError("encoded preset exceeds maximum URL query length")
    return token


def decode_preset_query(token: str) -> PresetConfig:
    """Decode and validate a URL-safe Base64 preset query token."""
    if not isinstance(cast(object, token), str) or not token.strip():
        raise PresetError("preset query token must not be empty")
    cleaned = token.strip()
    if len(cleaned) > MAX_ENCODED_QUERY_LENGTH:
        raise PresetError("preset query token exceeds maximum length")
    pad = "=" * ((4 - len(cleaned) % 4) % 4)
    try:
        raw_bytes = base64.urlsafe_b64decode(cleaned + pad)
        text = raw_bytes.decode("utf-8")
    except Exception as exc:
        raise PresetError(f"invalid base64 preset token: {exc}") from exc
    return deserialize_preset_json(text)


QuantizationTier = Literal["1bit", "1.58bit", "2bit", "standard"]

# T1192: Recommended sampling defaults for ultra-low-bit (1-bit / 1.58-bit / 2-bit) models
# to suppress degenerate repetition loops while preserving coherent generation.
ULTRA_LOW_BIT_SAMPLING: Mapping[QuantizationTier, Mapping[str, float | int]] = {
    "1bit": {"temperature": 0.45, "top_p": 0.85, "top_k": 24, "repeat_penalty": 1.22},
    "1.58bit": {"temperature": 0.55, "top_p": 0.88, "top_k": 32, "repeat_penalty": 1.18},
    "2bit": {"temperature": 0.60, "top_p": 0.90, "top_k": 36, "repeat_penalty": 1.15},
    "standard": {"temperature": 0.70, "top_p": 0.90, "top_k": 40, "repeat_penalty": 1.10},
}

_TIER_1BIT_TOKENS = ("1bit", "1-bit", "1_bit", "iq1_s", "iq1_m", "iq1", "binary")
_TIER_158BIT_TOKENS = ("1.58bit", "1.58-bit", "1.58_bit", "1.58", "i2_s", "ternary", "tq1_0", "tq2_0", "bitnet")
_TIER_2BIT_TOKENS = ("2bit", "2-bit", "2_bit", "q2_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m", "iq2")


def classify_quantization_tier(quant: str | None) -> QuantizationTier:
    """Classify a quantization label or model identifier into an ultra-low-bit tier."""
    if not isinstance(cast(object, quant), str) or not quant:
        return "standard"
    norm = quant.strip().lower()
    if not norm:
        return "standard"
    if any(tok in norm for tok in _TIER_158BIT_TOKENS):
        return "1.58bit"
    if any(tok in norm for tok in _TIER_1BIT_TOKENS):
        return "1bit"
    if any(tok in norm for tok in _TIER_2BIT_TOKENS):
        return "2bit"
    return "standard"


def recommended_preset_for_quantization(
    quant: str | None,
    *,
    model: str = "default",
    name: str | None = None,
    system_prompt: str = "",
    max_tokens: int = 512,
    seed: int | None = None,
) -> PresetConfig:
    """Return a validated PresetConfig tuned for the detected quantization bit-width tier (T1192)."""
    tier = classify_quantization_tier(quant)
    params = ULTRA_LOW_BIT_SAMPLING[tier]
    preset_name = name if name is not None else f"Recommended ({tier})"
    return validate_preset(
        {
            "name": preset_name,
            "model": model,
            "system_prompt": system_prompt,
            "temperature": float(params["temperature"]),
            "top_p": float(params["top_p"]),
            "top_k": int(params["top_k"]),
            "max_tokens": max_tokens,
            "repeat_penalty": float(params["repeat_penalty"]),
            "seed": seed,
        }
    )
