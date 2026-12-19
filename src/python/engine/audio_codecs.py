"""T3119: Pure-NumPy discrete audio codec registry and RVQ codebook expansion
helpers for ``mimi``, ``snac``, ``encodec``, and ``dac``."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AudioCodecSpec:
    """Specification describing a discrete neural audio codec and its RVQ layout."""

    name: str
    sample_rate: int
    frame_rate: float
    num_codebooks: int
    codebook_size: int
    codebook_dim: int
    scale_ratios: tuple[int, ...] = ()
    hierarchical: bool = False
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}.")
        if self.frame_rate <= 0.0:
            raise ValueError(f"frame_rate must be positive, got {self.frame_rate}.")
        if self.num_codebooks <= 0:
            raise ValueError(f"num_codebooks must be positive, got {self.num_codebooks}.")
        if self.codebook_size <= 0:
            raise ValueError(f"codebook_size must be positive, got {self.codebook_size}.")
        if self.codebook_dim <= 0:
            raise ValueError(f"codebook_dim must be positive, got {self.codebook_dim}.")
        if self.scale_ratios:
            if len(self.scale_ratios) != self.num_codebooks:
                raise ValueError(
                    f"scale_ratios length ({len(self.scale_ratios)}) must match "
                    f"num_codebooks ({self.num_codebooks})."
                )
            if any(r <= 0 for r in self.scale_ratios):
                raise ValueError(f"All scale_ratios must be positive, got {self.scale_ratios}.")
        else:
            object.__setattr__(self, "scale_ratios", (1,) * self.num_codebooks)

    @property
    def max_scale_ratio(self) -> int:
        """Return the highest temporal resolution multiplier across levels."""
        return max(self.scale_ratios)

    @property
    def hop_length(self) -> float:
        """Return nominal samples per base codec frame."""
        return float(self.sample_rate) / float(self.frame_rate)


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


AUDIO_CODECS: dict[str, AudioCodecSpec] = {
    "mimi": AudioCodecSpec(
        name="mimi",
        sample_rate=24_000,
        frame_rate=12.5,
        num_codebooks=8,
        codebook_size=2048,
        codebook_dim=256,
        scale_ratios=(1,) * 8,
        hierarchical=False,
        aliases=("kyutai-mimi", "moshi-mimi"),
    ),
    "snac": AudioCodecSpec(
        name="snac",
        sample_rate=24_000,
        frame_rate=12.0,
        num_codebooks=3,
        codebook_size=4096,
        codebook_dim=64,
        scale_ratios=(1, 2, 4),
        hierarchical=True,
        aliases=("snac-24khz", "orpheus-snac"),
    ),
    "encodec": AudioCodecSpec(
        name="encodec",
        sample_rate=24_000,
        frame_rate=75.0,
        num_codebooks=8,
        codebook_size=1024,
        codebook_dim=128,
        scale_ratios=(1,) * 8,
        hierarchical=False,
        aliases=("meta-encodec", "encodec-24khz"),
    ),
    "dac": AudioCodecSpec(
        name="dac",
        sample_rate=44_100,
        frame_rate=44_100 / 512.0,
        num_codebooks=9,
        codebook_size=1024,
        codebook_dim=8,
        scale_ratios=(1,) * 9,
        hierarchical=False,
        aliases=("descript-audio-codec", "dac-44khz"),
    ),
}

_CODEC_ALIASES: dict[str, str] = {}
for _canonical, _spec in AUDIO_CODECS.items():
    _CODEC_ALIASES[_normalize_name(_canonical)] = _canonical
    for _alias in _spec.aliases:
        _CODEC_ALIASES[_normalize_name(_alias)] = _canonical


def list_audio_codecs() -> tuple[str, ...]:
    """Return sorted canonical names of all registered discrete audio codecs."""
    return tuple(sorted(AUDIO_CODECS.keys()))


def resolve_audio_codec_spec(name: str | AudioCodecSpec) -> AudioCodecSpec:
    """Resolve a codec name, alias, or ``AudioCodecSpec`` instance."""
    if isinstance(name, AudioCodecSpec):
        return name
    key = _normalize_name(name)
    canonical = _CODEC_ALIASES.get(key)
    if canonical is None or canonical not in AUDIO_CODECS:
        supported = ", ".join(list_audio_codecs())
        raise KeyError(f"Unknown audio codec {name!r}. Supported: {supported}.")
    return AUDIO_CODECS[canonical]


def validate_token_ids(
    tokens: NDArray[Any] | Sequence[Any],
    *,
    codebook_size: int | None = None,
    expected_ndim: int | None = None,
    name: str = "tokens",
) -> NDArray[Any]:
    """Validate discrete token IDs as a non-empty integer array with optional bounds checks."""
    arr = np.asarray(tokens)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must contain integer token IDs, got dtype {arr.dtype}.")
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}D, got shape {arr.shape}.")
    ids = np.ascontiguousarray(arr, dtype=np.int64)
    min_id = int(ids.min())
    if min_id < 0:
        raise ValueError(f"{name} contains negative token ID {min_id}.")
    if codebook_size is not None:
        if codebook_size <= 0:
            raise ValueError(f"codebook_size must be positive, got {codebook_size}.")
        max_id = int(ids.max())
        if max_id >= codebook_size:
            raise ValueError(
                f"{name} contains out-of-bounds token ID {max_id} for codebook_size={codebook_size}."
            )
    return ids


def validate_codebook(
    codebook: NDArray[Any] | Sequence[Sequence[float]],
    *,
    expected_size: int | None = None,
    expected_dim: int | None = None,
    name: str = "codebook",
) -> NDArray[Any]:
    """Validate a single 2D codebook table ``(codebook_size, dim)`` as finite float32."""
    raw = np.asarray(codebook)
    if raw.ndim != 2 or raw.shape[0] <= 0 or raw.shape[1] <= 0:
        raise ValueError(f"{name} must be a non-empty 2D array (vocab, dim), got shape {raw.shape}.")
    if np.issubdtype(raw.dtype, np.bool_) or not (
        np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be numeric, got dtype {raw.dtype}.")
    cb = np.ascontiguousarray(raw, dtype=np.float32)
    if not np.all(np.isfinite(cb)):
        raise ValueError(f"{name} contains non-finite values.")
    if expected_size is not None and cb.shape[0] != expected_size:
        raise ValueError(
            f"{name} codebook_size mismatch: expected {expected_size}, got {cb.shape[0]}."
        )
    if expected_dim is not None and cb.shape[1] != expected_dim:
        raise ValueError(
            f"{name} embedding dim mismatch: expected {expected_dim}, got {cb.shape[1]}."
        )
    return cb


def _normalize_codebooks(
    codebooks: NDArray[Any] | Sequence[NDArray[Any]],
    *,
    spec: AudioCodecSpec | None = None,
) -> list[NDArray[Any]]:
    """Validate and normalize codebooks into a list of 2D float32 arrays."""
    if isinstance(codebooks, np.ndarray) and codebooks.ndim == 3:
        raw_list: list[NDArray[Any]] = [codebooks[i] for i in range(codebooks.shape[0])]
    elif isinstance(codebooks, Sequence) and not isinstance(codebooks, (str, bytes)):
        raw_list = [np.asarray(cb) for cb in codebooks]
    else:
        raise ValueError(
            "codebooks must be a 3D array (n_codebooks, vocab, dim) or a sequence of 2D arrays."
        )

    if not raw_list:
        raise ValueError("codebooks must not be empty.")

    expected_size = spec.codebook_size if spec is not None else None
    expected_dim = spec.codebook_dim if spec is not None else None
    validated: list[NDArray[Any]] = []
    for idx, raw_cb in enumerate(raw_list):
        cb = validate_codebook(
            raw_cb,
            expected_size=expected_size,
            expected_dim=expected_dim,
            name=f"codebooks[{idx}]",
        )
        if expected_dim is None:
            expected_dim = cb.shape[1]
        validated.append(cb)
    return validated


def lookup_codebook(
    tokens: NDArray[Any] | Sequence[Any],
    codebook: NDArray[Any] | Sequence[Sequence[float]],
    *,
    name: str = "tokens",
) -> NDArray[Any]:
    """Lookup embeddings from a single 2D codebook with strict bounds validation."""
    cb = validate_codebook(codebook, name="codebook")
    ids = validate_token_ids(tokens, codebook_size=cb.shape[0], name=name)
    return np.ascontiguousarray(cb[ids], dtype=np.float32)


def align_multiscale_tokens(
    level_tokens: Sequence[NDArray[Any] | Sequence[int]],
    *,
    scale_ratios: Sequence[int],
    codebook_size: int | None = None,
) -> NDArray[Any]:
    """Upsample and align hierarchical multi-scale token levels onto the finest frame grid.

    Each level ``k`` with ratio ``r_k`` must have length ``base_frames * r_k`` where
    ``base_frames >= 1`` is identical across all levels. Every ratio must evenly divide
    ``max(scale_ratios)``.
    """
    if not level_tokens:
        raise ValueError("level_tokens must not be empty.")
    ratios = tuple(int(r) for r in scale_ratios)
    if len(ratios) != len(level_tokens):
        raise ValueError(
            f"scale_ratios length ({len(ratios)}) must match number of token levels ({len(level_tokens)})."
        )
    if any(r <= 0 for r in ratios):
        raise ValueError(f"All scale_ratios must be positive integers, got {ratios}.")

    max_ratio = max(ratios)
    for idx, r in enumerate(ratios):
        if max_ratio % r != 0:
            raise ValueError(
                f"scale_ratios[{idx}]={r} must evenly divide max_ratio={max_ratio}."
            )

    validated_levels: list[NDArray[Any]] = []
    base_frames: int | None = None
    for idx, (toks, r) in enumerate(zip(level_tokens, ratios, strict=True)):
        ids = validate_token_ids(
            toks,
            codebook_size=codebook_size,
            expected_ndim=1,
            name=f"level_tokens[{idx}]",
        )
        n_frames = int(ids.shape[0])
        if n_frames % r != 0:
            raise ValueError(
                f"level_tokens[{idx}] length {n_frames} is not divisible by scale ratio {r}."
            )
        level_base = n_frames // r
        if base_frames is None:
            base_frames = level_base
        elif level_base != base_frames:
            raise ValueError(
                f"Multi-scale frame mismatch at level {idx}: expected {base_frames * r} "
                f"tokens (base_frames={base_frames}, ratio={r}), got {n_frames}."
            )
        validated_levels.append(ids)

    if base_frames is None:
        raise RuntimeError("No audio codec levels were validated")
    target_len = base_frames * max_ratio
    aligned = np.empty((len(validated_levels), target_len), dtype=np.int64)
    for idx, (ids, r) in enumerate(zip(validated_levels, ratios, strict=True)):
        repeat_factor = max_ratio // r
        aligned[idx] = np.repeat(ids, repeat_factor) if repeat_factor > 1 else ids
    return np.ascontiguousarray(aligned, dtype=np.int64)


def upsample_snac_tokens(
    level_tokens: Sequence[NDArray[Any] | Sequence[int]],
    *,
    scale_ratios: Sequence[int] | None = None,
    codebook_size: int | None = None,
) -> NDArray[Any]:
    """Upsample SNAC hierarchical tokens (default 1:2:4 ratios) onto the finest grid."""
    snac_spec = AUDIO_CODECS["snac"]
    ratios = snac_spec.scale_ratios if scale_ratios is None else tuple(scale_ratios)
    eff_cb_size = snac_spec.codebook_size if codebook_size is None else codebook_size
    return align_multiscale_tokens(
        level_tokens,
        scale_ratios=ratios,
        codebook_size=eff_cb_size,
    )


def decode_rvq_tokens(
    tokens: NDArray[Any] | Sequence[NDArray[Any] | Sequence[int]],
    codebooks: NDArray[Any] | Sequence[NDArray[Any]],
    *,
    spec: AudioCodecSpec | str | None = None,
    weights: Sequence[float] | NDArray[Any] | None = None,
    scale_ratios: Sequence[int] | None = None,
    output_proj: NDArray[Any] | None = None,
    output_bias: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """Decode discrete RVQ token IDs by codebook lookup and residual summation.

    Supports both uniform-rate 2D token arrays ``(n_quantizers, n_frames)`` (e.g.
    ``mimi``, ``encodec``, ``dac``) and hierarchical multi-scale level sequences
    (e.g. ``snac`` with ``scale_ratios=(1, 2, 4)``).

    Returns a contiguous float32 array of shape ``(n_frames_aligned, dim)`` (or
    ``(n_frames_aligned, out_dim)`` when ``output_proj`` is provided).
    """
    codec_spec = resolve_audio_codec_spec(spec) if spec is not None else None
    cb_list = _normalize_codebooks(codebooks, spec=codec_spec)

    if codec_spec is not None and len(cb_list) > codec_spec.num_codebooks:
        raise ValueError(
            f"Too many codebooks for {codec_spec.name!r}: expected at most "
            f"{codec_spec.num_codebooks}, got {len(cb_list)}."
        )

    raw_tokens: object = cast(object, tokens)
    if (
        not isinstance(raw_tokens, np.ndarray)
        and isinstance(raw_tokens, Sequence)
        and not isinstance(raw_tokens, (str, bytes))
    ):
        token_seq = cast(Sequence[NDArray[Any] | Sequence[int]], tokens)
        n_q = len(token_seq)
        if n_q == 0:
            raise ValueError("tokens must not be empty.")
        if n_q > len(cb_list):
            raise ValueError(
                f"Token level count ({n_q}) exceeds available codebooks ({len(cb_list)})."
            )
        if scale_ratios is not None:
            eff_ratios = tuple(int(r) for r in scale_ratios)
        elif codec_spec is not None:
            eff_ratios = codec_spec.scale_ratios[:n_q]
        else:
            eff_ratios = (1,) * n_q
        aligned_ids = align_multiscale_tokens(
            token_seq,
            scale_ratios=eff_ratios,
            codebook_size=codec_spec.codebook_size if codec_spec is not None else None,
        )
    else:
        aligned_ids = validate_token_ids(
            tokens,
            codebook_size=codec_spec.codebook_size if codec_spec is not None else None,
            expected_ndim=2,
            name="tokens",
        )
        n_q = int(aligned_ids.shape[0])
        if n_q > len(cb_list):
            raise ValueError(
                f"Token quantizer count ({n_q}) exceeds available codebooks ({len(cb_list)})."
            )
        if scale_ratios is not None:
            eff_ratios = tuple(int(r) for r in scale_ratios)
            if len(eff_ratios) != n_q or any(r != eff_ratios[0] for r in eff_ratios):
                raise ValueError(
                    "Non-uniform scale_ratios require tokens as a sequence of per-level 1D arrays."
                )

    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape[0] != n_q:
            raise ValueError(f"weights must be 1D with length {n_q}, got shape {w_arr.shape}.")
        if not np.all(np.isfinite(w_arr)):
            raise ValueError("weights must contain only finite values.")
    else:
        w_arr = None

    n_frames = int(aligned_ids.shape[1])
    emb_dim = int(cb_list[0].shape[1])
    acc = np.zeros((n_frames, emb_dim), dtype=np.float64)

    for q in range(n_q):
        cb = cb_list[q]
        level_ids = validate_token_ids(
            aligned_ids[q],
            codebook_size=cb.shape[0],
            expected_ndim=1,
            name=f"tokens[{q}]",
        )
        contrib = cb[level_ids].astype(np.float64, copy=False)
        if w_arr is not None:
            contrib = contrib * w_arr[q]
        acc += contrib

    out = acc.astype(np.float32)

    if output_proj is not None:
        proj = np.asarray(output_proj, dtype=np.float32)
        if proj.ndim != 2 or proj.shape[1] != emb_dim:
            raise ValueError(
                f"output_proj must have shape (out_dim, {emb_dim}), got {proj.shape}."
            )
        if not np.all(np.isfinite(proj)):
            raise ValueError("output_proj contains non-finite values.")
        out = np.matmul(out, proj.T)
        if output_bias is not None:
            bias = np.asarray(output_bias, dtype=np.float32)
            if bias.ndim != 1 or bias.shape[0] != proj.shape[0]:
                raise ValueError(
                    f"output_bias must have shape ({proj.shape[0]},), got {bias.shape}."
                )
            if not np.all(np.isfinite(bias)):
                raise ValueError("output_bias contains non-finite values.")
            out = out + bias
    elif output_bias is not None:
        bias = np.asarray(output_bias, dtype=np.float32)
        if bias.ndim != 1 or bias.shape[0] != emb_dim:
            raise ValueError(f"output_bias must have shape ({emb_dim},), got {bias.shape}.")
        if not np.all(np.isfinite(bias)):
            raise ValueError("output_bias contains non-finite values.")
        out = out + bias

    return np.ascontiguousarray(out, dtype=np.float32)


def init_synthetic_codebooks(
    codec_or_spec: AudioCodecSpec | str,
    *,
    num_codebooks: int | None = None,
    codebook_size: int | None = None,
    codebook_dim: int | None = None,
    seed: int = 0,
    scale: float = 0.05,
) -> list[NDArray[Any]]:
    """Generate deterministic float32 synthetic codebooks matching a codec specification."""
    spec = resolve_audio_codec_spec(codec_or_spec)
    n_cb = spec.num_codebooks if num_codebooks is None else int(num_codebooks)
    cb_size = spec.codebook_size if codebook_size is None else int(codebook_size)
    cb_dim = spec.codebook_dim if codebook_dim is None else int(codebook_dim)
    if n_cb <= 0 or cb_size <= 0 or cb_dim <= 0:
        raise ValueError("Codebook dimensions must be positive integers.")
    rng = np.random.default_rng(seed)
    s = np.float32(scale)
    return [(rng.standard_normal((cb_size, cb_dim)).astype(np.float32)) * s for _ in range(n_cb)]


__all__ = (
    "AUDIO_CODECS",
    "AudioCodecSpec",
    "align_multiscale_tokens",
    "decode_rvq_tokens",
    "init_synthetic_codebooks",
    "list_audio_codecs",
    "lookup_codebook",
    "resolve_audio_codec_spec",
    "upsample_snac_tokens",
    "validate_codebook",
    "validate_token_ids",
)
