"""T965.1: Privacy-preserving 1-click diagnostic report schema, anonymization filter,
and bounded FIFO ring buffer for device / WebGPU / OPFS / error telemetry."""

from __future__ import annotations

import json
import math
import re
from collections import deque
from datetime import UTC, datetime
from typing import Any, cast

__all__ = [
    "DiagnosticRingBuffer",
    "FAMILY_CATEGORIES",
    "FORBIDDEN_CONTENT_KEYS",
    "MAX_DICT_KEYS",
    "MAX_EVENT_MESSAGE_CHARS",
    "MAX_RING_BYTES",
    "MAX_RING_EVENTS",
    "MAX_SANITIZE_DEPTH",
    "RECENT_TIMELINE_LIMIT",
    "SCHEMA_VERSION",
    "build_support_report",
    "classify_model_family",
    "describe_model_family",
    "family_capability_badges",
    "format_support_report_markdown",
    "parse_browser_ua",
    "recent_events_timeline",
    "redact_sensitive_text",
    "sanitize_value",
    "summarize_gpu_adapter",
]

SCHEMA_VERSION: int = 1
MAX_RING_EVENTS: int = 50
RECENT_TIMELINE_LIMIT: int = 10
MAX_EVENT_MESSAGE_CHARS: int = 512
MAX_RING_BYTES: int = 64 * 1024
MAX_SANITIZE_DEPTH: int = 8
MAX_DICT_KEYS: int = 128

_VALID_LEVELS: frozenset[str] = frozenset({"info", "warn", "error", "fatal"})

FAMILY_CATEGORIES: tuple[str, ...] = (
    "generative",
    "encoder",
    "seq2seq",
    "vlm",
    "audio",
    "tts",
    "hybrid_ssm",
)

_FAMILY_CATEGORY_MAP: dict[str, str] = {
    # Generative decoder-only text LLMs
    "llama": "generative",
    "mistral": "generative",
    "granite": "generative",
    "smollm3": "generative",
    "qwen": "generative",
    "qwen2": "generative",
    "qwen3": "generative",
    "qwen3_moe": "generative",
    "ergo": "generative",
    "mixtral": "generative",
    "qwen3_5_text": "generative",
    "qwen3_5_moe_text": "generative",
    "qwen4exp_text": "generative",
    "qwen4_moe_text": "generative",
    "gemma2": "generative",
    "gemma3_text": "generative",
    "gemma4_text": "generative",
    "gemma4_unified_text": "generative",
    "spark2_5": "generative",
    "plamo3": "generative",
    "bitnet": "generative",
    "phi3": "generative",
    "stablelm": "generative",
    "gpt2": "generative",
    "gpt_neox": "generative",
    "deepseek_v2": "generative",
    "deepseek_v3": "generative",
    "llama4_text": "generative",
    "gpt_oss": "generative",
    "cohere": "generative",
    "cohere2": "generative",
    "glm4": "generative",
    "chatglm": "generative",
    "glm4_moe": "generative",
    "exaone": "generative",
    "exaone4": "generative",
    "olmo": "generative",
    "olmo2": "generative",
    "olmoe": "generative",
    "moonlight": "generative",
    "ernie4_5": "generative",
    "ernie4_5_moe": "generative",
    "seed_oss": "generative",
    "hunyuan": "generative",
    "minimax": "generative",
    "internlm2": "generative",
    "internlm3": "generative",
    "gemma": "generative",
    "falcon": "generative",
    "starcoder2": "generative",
    "baichuan": "generative",
    "mpt": "generative",
    "bloom": "generative",
    "opt": "generative",
    "arcee": "generative",
    "apertus": "generative",
    "dbrx": "generative",
    "arctic": "generative",
    "qwen3_next": "generative",
    "kimi_k2": "generative",
    "glm4_5": "generative",
    "bailing_moe": "generative",
    "step3": "generative",
    "dots1": "generative",
    "grok": "generative",
    "cohere3": "generative",
    "muse_glimmer_text": "generative",
    # Bidirectional encoders
    "bert": "encoder",
    "nomic_bert": "encoder",
    "modernbert": "encoder",
    "roberta": "encoder",
    "xlm_roberta": "encoder",
    "deberta_v2": "encoder",
    "bge_m3": "encoder",
    "mpnet": "encoder",
    "distilbert": "encoder",
    "albert": "encoder",
    "electra": "encoder",
    # Encoder-decoder (Seq2Seq)
    "t5": "seq2seq",
    "mt5": "seq2seq",
    "umt5": "seq2seq",
    "byt5": "seq2seq",
    "t5gemma": "seq2seq",
    "bart": "seq2seq",
    "mbart": "seq2seq",
    "nllb": "seq2seq",
    "m2m_100": "seq2seq",
    "marian": "seq2seq",
    # Vision-Language / multimodal wrappers
    "qwen2_vl": "vlm",
    "qwen2_5_vl": "vlm",
    "qwen3_vl": "vlm",
    "muse_glimmer": "vlm",
    "qwen3_vl_moe": "vlm",
    "mllama": "vlm",
    "pixtral": "vlm",
    "mistral3": "vlm",
    "kimi_vl": "vlm",
    "gemma3": "vlm",
    "gemma4": "vlm",
    "gemma4_unified": "vlm",
    "qwen3_5": "vlm",
    "qwen3_5_moe": "vlm",
    "qwen4exp": "vlm",
    "qwen4_moe": "vlm",
    "lfm2_vl": "vlm",
    "lfm3_vl": "vlm",
    "lfm2_omni": "vlm",
    "lfm3_omni": "vlm",
    "granite_vision": "vlm",
    "phi4_multimodal": "vlm",
    "phi4mm": "vlm",
    "llama4": "vlm",
    # Audio / ASR
    "whisper": "audio",
    "moonshine": "audio",
    "lfm2_audio": "audio",
    "lfm3_audio": "audio",
    # TTS / codec language models
    "outetts": "tts",
    "kokoro": "tts",
    "bark": "tts",
    "parler_tts": "tts",
    "csm": "tts",
    "sesame_csm": "tts",
    "orpheus": "tts",
    "cosyvoice": "tts",
    "xtts": "tts",
    "chattts": "tts",
    "fish_speech": "tts",
    "f5_tts": "tts",
    "snac": "tts",
    "wavtokenizer": "tts",
    "vocos": "tts",
    # Hybrid SSM / standalone SSM / recurrent linear-attention
    "falcon_h1": "hybrid_ssm",
    "nemotron_h": "hybrid_ssm",
    "jamba": "hybrid_ssm",
    "bamba": "hybrid_ssm",
    "granite_moe_hybrid": "hybrid_ssm",
    "mamba": "hybrid_ssm",
    "mamba2": "hybrid_ssm",
    "falcon_mamba": "hybrid_ssm",
    "zamba": "hybrid_ssm",
    "zamba2": "hybrid_ssm",
    "recurrent_gemma": "hybrid_ssm",
    "rwkv6": "hybrid_ssm",
    "rwkv7": "hybrid_ssm",
    "lfm2": "hybrid_ssm",
    "lfm3": "hybrid_ssm",
    # T3135-T3145 expanded model families
    "siglip": "encoder",
    "siglip2": "encoder",
    "dinov2": "encoder",
    "chatterbox": "tts",
    "phi": "generative",
    "phi2": "generative",
    "plamo2": "generative",
    "xverse": "generative",
    "persimmon": "generative",
    "codegen": "generative",
    "yuan2": "generative",
    "telechat": "generative",
    "map_neo": "generative",
    "granite_hybrid": "hybrid_ssm",
    "llava": "vlm",
    "llava_next": "vlm",
    "internvl": "vlm",
    "smolvlm": "vlm",
    "idefics3": "vlm",
    "paligemma": "vlm",
    "gemma3n": "vlm",
    "aya_vision": "vlm",
    "molmo": "vlm",
    "florence2": "vlm",
    "janus": "vlm",
    "chameleon": "vlm",
    "emu3": "vlm",
    "qwen2_5_omni": "vlm",
    "qwen3_omni": "vlm",
    "wav2vec2": "audio",
    "hubert": "audio",
    "parakeet": "audio",
    "voxtral": "audio",
    "moshi": "audio",
}

_CATEGORY_DEFAULT_BADGES: dict[str, tuple[str, ...]] = {
    "generative": ("text-generation",),
    "encoder": ("embeddings", "bidirectional"),
    "seq2seq": ("encoder-decoder", "translation"),
    "vlm": ("vision", "multimodal", "text-generation"),
    "audio": ("audio", "asr"),
    "tts": ("audio", "tts"),
    "hybrid_ssm": ("hybrid-ssm", "text-generation"),
}

_MOE_FAMILIES: frozenset[str] = frozenset(
    {
        "qwen3_moe",
        "mixtral",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4exp",
        "qwen4exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen3_vl_moe",
        "deepseek_v2",
        "deepseek_v3",
        "glm4_moe",
        "glm4_5",
        "olmoe",
        "ernie4_5_moe",
        "granite_moe_hybrid",
        "dbrx",
        "arctic",
        "bailing_moe",
        "kimi_k2",
        "jamba",
        "nemotron_h",
        "llama4_text",
        "llama4",
        "hunyuan",
        "minimax",
        "grok",
        "gpt_oss",
    }
)

_MLA_FAMILIES: frozenset[str] = frozenset(
    {
        "deepseek_v2",
        "deepseek_v3",
        "moonlight",
        "kimi_vl",
        "kimi_k2",
    }
)

_RECURRENT_FAMILIES: frozenset[str] = frozenset(
    {
        "mamba",
        "mamba2",
        "falcon_mamba",
        "zamba",
        "zamba2",
        "recurrent_gemma",
        "rwkv6",
        "rwkv7",
    }
)

_OMNI_AUDIO_FAMILIES: frozenset[str] = frozenset({"lfm2_omni", "lfm3_omni"})

FORBIDDEN_CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "prompts",
        "message",
        "messages",
        "conversation",
        "history",
        "user_input",
        "assistant_reply",
        "system_prompt",
        "hf_token",
        "hftoken",
        "api_key",
        "apikey",
        "openai_api_key",
        "mcp_token",
        "mcp_secret",
        "access_token",
        "refresh_token",
        "auth_token",
        "token",
        "credential",
        "credentials",
        "authorization",
        "cookie",
        "password",
        "secret",
    }
)

_HF_TOKEN_RE: re.Pattern[str] = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_API_TOKEN_RE: re.Pattern[str] = re.compile(
    r"\b(?:Bearer\s+[A-Za-z0-9._\-]{8,}|sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,})\b"
)
_EMAIL_RE: re.Pattern[str] = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_UNIX_PATH_RE: re.Pattern[str] = re.compile(
    r"(?:file://)?/(?:Users|home|var/folders|tmp|mnt|private)/[^\s\"'`,;)]+"
)
_WIN_PATH_RE: re.Pattern[str] = re.compile(
    r"\b[A-Za-z]:\\(?:Users|Documents|Desktop|Downloads)\\[^\s\"'`,;)]+"
)
_SENSITIVE_QUERY_RE: re.Pattern[str] = re.compile(
    r"([?&#](?:token|key|secret|prompt|auth|hf_token|hftoken|api_key|apikey|access_token|mcp_token|password)=)[^&#\s]+",
    re.IGNORECASE,
)
_URL_BASIC_AUTH_RE: re.Pattern[str] = re.compile(r"(https?://)([^/@\s:]+:[^/@\s]+)@", re.IGNORECASE)


def _normalize_family_key(model_type: str | None) -> str:
    if not isinstance(model_type, str):
        return ""
    cleaned = model_type.strip().lower()
    if not cleaned:
        return ""
    return cleaned.replace("-", "_")


def classify_model_family(model_type: str | None) -> str:
    """T3112: Classify a model family key into one of `FAMILY_CATEGORIES` or `'unknown'`."""
    key = _normalize_family_key(model_type)
    if not key:
        return "unknown"
    return _FAMILY_CATEGORY_MAP.get(key, "unknown")


def family_capability_badges(model_type: str | None, *, category: str | None = None) -> list[str]:
    """T3112: Return deduplicated capability badges for a model family."""
    key = _normalize_family_key(model_type)
    resolved_cat = category if category in FAMILY_CATEGORIES else classify_model_family(key)
    badges: list[str] = list(_CATEGORY_DEFAULT_BADGES.get(resolved_cat, ()))
    if key in _MOE_FAMILIES and "moe" not in badges:
        badges.append("moe")
    if key in _MLA_FAMILIES and "mla" not in badges:
        badges.append("mla")
    if key in _RECURRENT_FAMILIES and "recurrent" not in badges:
        badges.append("recurrent")
    if key == "bitnet" and "quantized-native" not in badges:
        badges.append("quantized-native")
    if key in _OMNI_AUDIO_FAMILIES and "audio" not in badges:
        badges.append("audio")
    return badges


def describe_model_family(model_type: str | None) -> dict[str, Any]:
    """T3112: Return a compact classification and capability-badge record for a model family."""
    key = _normalize_family_key(model_type)
    category = classify_model_family(key)
    badges = family_capability_badges(key, category=category)
    return {
        "model_type": key,
        "category": category,
        "capability_badges": badges,
    }


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a non-negative integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _validate_optional_dict(value: object, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict or None, got {type(value).__name__}")
    return cast(dict[str, Any], value)


def _validate_optional_sequence(value: object, name: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list, tuple, or None, got {type(value).__name__}")
    return list(cast(list[Any] | tuple[Any, ...], value))


def _non_negative_number_or_none(value: object) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return value if math.isfinite(value) and value >= 0.0 else None
    return None


def _non_negative_int_or_none(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    return None


def redact_sensitive_text(text: str, *, max_chars: int = MAX_EVENT_MESSAGE_CHARS) -> str:
    """T965.1.2: Strip HF tokens, API keys, emails, local paths, and sensitive query params."""
    limit = _validate_positive_int(max_chars, "max_chars")
    out = str(text or "").replace("\x00", "")
    pre_cap = max(limit * 16, 65536)
    if len(out) > pre_cap:
        out = out[:pre_cap]
    out = _URL_BASIC_AUTH_RE.sub(r"\1[REDACTED_AUTH]@", out)
    out = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", out)
    out = _API_TOKEN_RE.sub("[REDACTED_TOKEN]", out)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _UNIX_PATH_RE.sub("[REDACTED_PATH]", out)
    out = _WIN_PATH_RE.sub("[REDACTED_PATH]", out)
    out = _SENSITIVE_QUERY_RE.sub(r"\1[REDACTED]", out)
    if len(out) > limit:
        out = out[:limit] if limit <= 3 else out[: limit - 3] + "..."
    return out


def sanitize_value(value: Any, *, depth: int = 0) -> Any:
    """Recursively strip forbidden conversation/secret keys and redact strings."""
    cur_depth = _validate_non_negative_int(depth, "depth")
    if cur_depth > MAX_SANITIZE_DEPTH:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in cast(dict[Any, Any], value).items():
            if len(cleaned) >= MAX_DICT_KEYS:
                break
            key = str(k).replace("\x00", "")
            if key.lower() in FORBIDDEN_CONTENT_KEYS:
                continue
            cleaned[key] = sanitize_value(v, depth=cur_depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [
            sanitize_value(item, depth=cur_depth + 1)
            for item in cast(list[Any] | tuple[Any, ...], value)[:MAX_RING_EVENTS]
        ]
    return redact_sensitive_text(str(value))


class DiagnosticRingBuffer:
    """T965.1.3: Bounded FIFO ring buffer enforcing both max event count (50) and byte budget (64 KiB)."""

    def __init__(self, *, max_events: int = MAX_RING_EVENTS, max_bytes: int = MAX_RING_BYTES) -> None:
        self.max_events: int = _validate_positive_int(max_events, "max_events")
        self.max_bytes: int = _validate_positive_int(max_bytes, "max_bytes")
        self._items: deque[tuple[dict[str, Any], int]] = deque()
        self._total_bytes: int = 0

    def push(
        self,
        source: str,
        detail: str,
        *,
        level: str = "error",
        code: str | None = None,
        ts: str | None = None,
    ) -> dict[str, Any]:
        ts_clean = (
            redact_sensitive_text(str(ts), max_chars=64)
            if ts
            else datetime.now(UTC).isoformat(timespec="milliseconds")
        )
        normalized_level = level.lower() if isinstance(cast(object, level), str) else "error"
        entry: dict[str, Any] = {
            "ts": ts_clean,
            "source": redact_sensitive_text(source, max_chars=64),
            "level": normalized_level if normalized_level in _VALID_LEVELS else "error",
            "detail": redact_sensitive_text(detail),
        }
        if code:
            entry["code"] = redact_sensitive_text(str(code), max_chars=64)

        size = len(json.dumps(entry, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        if size > self.max_bytes and entry["detail"]:
            overflow = size - self.max_bytes
            budget = max(0, len(entry["detail"]) - overflow - 3)
            entry["detail"] = redact_sensitive_text(entry["detail"], max_chars=budget) if budget > 0 else ""
            size = len(json.dumps(entry, ensure_ascii=False, allow_nan=False).encode("utf-8"))

        while self._items and (len(self._items) >= self.max_events or self._total_bytes + size > self.max_bytes):
            _, old_size = self._items.popleft()
            self._total_bytes -= old_size

        if size <= self.max_bytes:
            self._items.append((entry, size))
            self._total_bytes += size
        return dict(entry)

    def entries(self) -> list[dict[str, Any]]:
        return [dict(item) for item, _ in self._items]

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._items)


def parse_browser_ua(user_agent: str) -> dict[str, str]:
    """T1453: Extract normalized browser name/version and OS family from a sanitized UA string."""
    ua = redact_sensitive_text(str(user_agent or "").strip(), max_chars=256)
    browser = "unknown"
    for name, pattern in (
        ("Edge", r"Edg(?:A|iOS)?/([0-9.]+)"),
        ("Chrome", r"(?:Chrome|CriOS)/([0-9.]+)"),
        ("Firefox", r"(?:Firefox|FxiOS)/([0-9.]+)"),
        ("Safari", r"Version/([0-9.]+).*Safari/"),
    ):
        m = re.search(pattern, ua)
        if m:
            browser = f"{name} {m.group(1)}"
            break

    os_name = "unknown"
    if re.search(r"iPhone|iPad|iPod", ua, re.IGNORECASE):
        os_name = "iOS"
    elif re.search(r"Android", ua, re.IGNORECASE):
        os_name = "Android"
    elif re.search(r"CrOS", ua):
        os_name = "ChromeOS"
    elif re.search(r"Mac OS X|Macintosh", ua, re.IGNORECASE):
        os_name = "macOS"
    elif re.search(r"Windows", ua, re.IGNORECASE):
        os_name = "Windows"
    elif re.search(r"Linux", ua, re.IGNORECASE):
        os_name = "Linux"

    return {"browser": browser, "os": os_name, "raw": ua}


def summarize_gpu_adapter(webgpu: dict[str, Any] | None) -> dict[str, Any]:
    """T1453: Normalize WebGPU adapter metadata into a compact, bug-report-ready summary."""
    gpu: dict[str, Any] = cast(dict[str, Any], sanitize_value(webgpu or {})) if isinstance(webgpu, dict) else {}
    available = bool(gpu.get("available", False))
    info = gpu.get("adapter_info")
    info_dict: dict[str, Any] = cast(dict[str, Any], info) if isinstance(info, dict) else {}
    vendor = str(info_dict.get("vendor") or "").strip()
    architecture = str(info_dict.get("architecture") or "").strip()
    device = str(info_dict.get("device") or "").strip()
    description = str(info_dict.get("description") or gpu.get("adapter") or "").strip()
    is_fallback = bool(info_dict.get("isFallbackAdapter") or gpu.get("fallback") or False)

    parts = [p for p in (vendor, architecture, device or description) if p]
    if not parts and description:
        parts = [description]
    label = " / ".join(dict.fromkeys(parts)) if parts else ("unavailable" if not available else "unknown")
    if is_fallback and label != "unavailable":
        label = f"{label} (fallback)"

    return {
        "available": available,
        "vendor": vendor,
        "architecture": architecture,
        "device": device,
        "description": description,
        "is_fallback": is_fallback,
        "label": label,
    }


def recent_events_timeline(
    timeline: list[dict[str, Any]] | None,
    *,
    limit: int = RECENT_TIMELINE_LIMIT,
) -> list[dict[str, Any]]:
    """T1453: Return the most recent N (default 10) sanitized internal events in chronological order."""
    if isinstance(limit, bool) or not isinstance(cast(object, limit), int):
        raise TypeError(f"limit must be an integer, got {type(limit).__name__}")
    items = _validate_optional_sequence(timeline, "timeline")
    if limit <= 0 or not items:
        return []
    raw_slice = items[-limit:]
    out: list[dict[str, Any]] = []
    for item in raw_slice:
        clean = sanitize_value(item)
        if not isinstance(clean, dict):
            out.append({"ts": "", "source": "internal", "level": "info", "detail": redact_sensitive_text(str(clean))})
            continue
        clean_dict = cast(dict[str, Any], clean)
        level = str(clean_dict.get("level") or "info").lower()
        if level not in _VALID_LEVELS:
            level = "info"
        entry: dict[str, Any] = {
            "ts": redact_sensitive_text(str(clean_dict.get("ts") or ""), max_chars=64),
            "source": redact_sensitive_text(str(clean_dict.get("source") or "internal"), max_chars=64),
            "level": level,
            "detail": redact_sensitive_text(str(clean_dict.get("detail") or clean_dict.get("event") or "")),
        }
        if clean_dict.get("code"):
            entry["code"] = redact_sensitive_text(str(clean_dict["code"]), max_chars=64)
        out.append(entry)
    return out


def format_support_report_markdown(report: dict[str, Any]) -> str:
    """T1453: Render a concise Markdown bug-report block with browser UA, GPU adapter, and last 10 events."""
    if not isinstance(cast(object, report), dict):
        raise TypeError(f"report must be a dict, got {type(report).__name__}")
    raw_env = report.get("environment")
    env: dict[str, Any] = cast(dict[str, Any], raw_env) if isinstance(raw_env, dict) else {}
    raw_gpu = report.get("webgpu")
    gpu: dict[str, Any] = cast(dict[str, Any], raw_gpu) if isinstance(raw_gpu, dict) else {}
    raw_model = report.get("model")
    model: dict[str, Any] = cast(dict[str, Any], raw_model) if isinstance(raw_model, dict) else {}
    raw_adapter = gpu.get("adapter_summary")
    adapter_summary: dict[str, Any] = (
        cast(dict[str, Any], raw_adapter) if isinstance(raw_adapter, dict) else summarize_gpu_adapter(gpu)
    )
    parsed_ua = parse_browser_ua(str(env.get("user_agent") or ""))
    browser = redact_sensitive_text(str(env.get("browser") or parsed_ua.get("browser", "unknown")), max_chars=128)
    os_name = redact_sensitive_text(str(env.get("os") or parsed_ua.get("os", "unknown")), max_chars=64)
    raw_ua = redact_sensitive_text(str(env.get("user_agent") or "unknown"), max_chars=256)
    gpu_label = redact_sensitive_text(str(adapter_summary.get("label") or "unknown"), max_chars=128)

    raw_events = report.get("recent_timeline")
    if not isinstance(raw_events, list):
        raw_events = recent_events_timeline(
            report.get("timeline") if isinstance(report.get("timeline"), list) else []
        )
    events: list[Any] = cast(list[Any], raw_events)[:RECENT_TIMELINE_LIMIT]

    lines = [
        "### Diagnostic Summary",
        f"- **Browser / OS**: {browser} ({os_name})",
        f"- **User-Agent**: `{raw_ua}`",
        f"- **GPU Adapter**: {gpu_label}",
    ]
    model_family = redact_sensitive_text(str(model.get("family") or ""), max_chars=64)
    if model_family:
        category = str(model.get("category") or classify_model_family(model_family))
        raw_badges = model.get("capability_badges")
        badges = (
            [redact_sensitive_text(str(b), max_chars=32) for b in cast(list[Any], raw_badges) if b]
            if isinstance(raw_badges, list)
            else family_capability_badges(model_family, category=category)
        )
        badge_suffix = f" [{', '.join(badges)}]" if badges else ""
        lines.append(f"- **Model Family**: `{model_family}` ({category}){badge_suffix}")
    lines.append(f"- **Recent Internal Events ({len(events)} / max {RECENT_TIMELINE_LIMIT})**:")
    if not events:
        lines.append("  - (none)")
    else:
        for ev in events:
            if not isinstance(ev, dict):
                detail_str = redact_sensitive_text(str(ev))
                lines.append(f"  - `-` [INFO] `internal`: {detail_str}")
                continue
            ev_dict = cast(dict[str, Any], ev)
            ts = redact_sensitive_text(str(ev_dict.get("ts") or "-"), max_chars=64)
            lvl = str(ev_dict.get("level") or "info").upper()
            if lvl.lower() not in _VALID_LEVELS:
                lvl = "INFO"
            src = redact_sensitive_text(str(ev_dict.get("source") or "internal"), max_chars=64)
            code = f" [{redact_sensitive_text(str(ev_dict['code']), max_chars=64)}]" if ev_dict.get("code") else ""
            detail = redact_sensitive_text(str(ev_dict.get("detail") or ""))
            lines.append(f"  - `{ts}` [{lvl}] `{src}`{code}: {detail}")
    return "\n".join(lines)


def build_support_report(
    *,
    environment: dict[str, Any] | None = None,
    wasm: dict[str, Any] | None = None,
    webgpu: dict[str, Any] | None = None,
    opfs: dict[str, Any] | None = None,
    model: dict[str, Any] | None = None,
    timeline: list[dict[str, Any]] | None = None,
    recent_errors: list[dict[str, Any]] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """T965.1.1: Build a schema-valid, fully anonymized support diagnostic report."""
    env_in = _validate_optional_dict(environment, "environment")
    wasm_in = _validate_optional_dict(wasm, "wasm")
    gpu_in = _validate_optional_dict(webgpu, "webgpu")
    opfs_in = _validate_optional_dict(opfs, "opfs")
    model_in = _validate_optional_dict(model, "model")
    timeline_in = _validate_optional_sequence(timeline, "timeline")
    errors_in = _validate_optional_sequence(recent_errors, "recent_errors")
    if generated_at is not None and not isinstance(cast(object, generated_at), str):
        raise TypeError(f"generated_at must be a string or None, got {type(generated_at).__name__}")

    env = sanitize_value(env_in)
    wasm_clean = sanitize_value(wasm_in)
    gpu_clean = sanitize_value(gpu_in)
    opfs_clean = sanitize_value(opfs_in)
    model_clean = sanitize_value(model_in)
    timeline_clean = sanitize_value(timeline_in[-MAX_RING_EVENTS:])
    recent_timeline = recent_events_timeline(timeline_clean, limit=RECENT_TIMELINE_LIMIT)
    errors_clean = sanitize_value(errors_in[-MAX_RING_EVENTS:])
    ua_info = parse_browser_ua(str(env.get("user_agent", "")))
    adapter_summary = summarize_gpu_adapter(gpu_clean)

    raw_family = model_clean.get("family") or model_clean.get("model_type") or ""
    family_info = describe_model_family(str(raw_family))

    adapter_info = gpu_clean.get("adapter_info")
    gpu_limits = gpu_clean.get("limits")
    gen_ts = (
        redact_sensitive_text(generated_at, max_chars=64)
        if generated_at
        else datetime.now(UTC).isoformat(timespec="seconds")
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": gen_ts,
        "privacy": {
            "conversation_excluded": True,
            "tokens_redacted": True,
            "paths_redacted": True,
        },
        "environment": {
            "user_agent": ua_info["raw"],
            "browser": ua_info["browser"],
            "os": ua_info["os"],
            "platform": str(env.get("platform") or ""),
            "cross_origin_isolated": bool(env.get("cross_origin_isolated", False)),
            "hardware_concurrency": _non_negative_int_or_none(env.get("hardware_concurrency")),
            "device_memory_gb": _non_negative_number_or_none(env.get("device_memory_gb")),
        },
        "wasm": {
            "simd": bool(wasm_clean.get("simd", False)),
            "threads": bool(wasm_clean.get("threads", False)),
            "memory64": bool(wasm_clean.get("memory64", False)),
        },
        "webgpu": {
            "available": bool(gpu_clean.get("available", False)),
            "adapter_info": adapter_info if isinstance(adapter_info, dict) else {},
            "adapter_summary": adapter_summary,
            "limits": gpu_limits if isinstance(gpu_limits, dict) else {},
        },
        "opfs": {
            "supported": bool(opfs_clean.get("supported", False)),
            "usage_bytes": _non_negative_int_or_none(opfs_clean.get("usage_bytes")),
            "quota_bytes": _non_negative_int_or_none(opfs_clean.get("quota_bytes")),
            "kept_model_count": _non_negative_int_or_none(opfs_clean.get("kept_model_count")),
        },
        "model": {
            "active_model_id": str(model_clean.get("active_model_id") or ""),
            "backend": str(model_clean.get("backend") or ""),
            "family": family_info["model_type"],
            "category": family_info["category"],
            "capability_badges": family_info["capability_badges"],
        },
        "timeline": timeline_clean,
        "recent_timeline": recent_timeline,
        "recent_errors": errors_clean,
    }
