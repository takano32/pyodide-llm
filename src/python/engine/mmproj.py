"""T284: Vision encoder (mmproj GGUF) for multimodal models such as Ternary Bonsai 2 27B (qwen3vl_merger).

Reads a standalone mmproj GGUF file (F32, F16, BF16, Q8_0) produced for Qwen3-VL / Qwen3.8 vision towers,
preprocesses an RGB image, runs the 2D-RoPE ViT + 2x2 spatial merger MLP in NumPy, and returns float32 image
embeddings ready to feed into Llama.forward_embeddings().
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from convert.gguf import gguf_read

# GGUF tensor type IDs used in mmproj files
GGUF_F32 = 0
GGUF_F16 = 1
GGUF_Q8_0 = 8
GGUF_BF16 = 30


def _dequantize_q8_0(raw: memoryview, n_elements: int) -> np.ndarray:
    if n_elements % 32 != 0:
        raise ValueError(f"Q8_0 element count must be a multiple of 32, got {n_elements}")
    n_blocks = n_elements // 32
    blocks = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    scales = blocks[:, :2].view(np.float16).astype(np.float32)  # (n_blocks, 1)
    quants = blocks[:, 2:].view(np.int8).astype(np.float32)     # (n_blocks, 32)
    return (scales * quants).reshape(n_elements)


def _read_tensor(buf: memoryview, data_offset: int, info: dict) -> np.ndarray:
    ttype = int(info["type"])
    shape = tuple(int(d) for d in info["shape"])
    n_elements = int(math.prod(shape))
    start = data_offset + int(info["offset"])
    if ttype == GGUF_F32:
        arr = np.frombuffer(buf[start:start + n_elements * 4], dtype=np.float32).copy()
    elif ttype == GGUF_F16:
        arr = np.frombuffer(buf[start:start + n_elements * 2], dtype=np.float16).astype(np.float32)
    elif ttype == GGUF_BF16:
        u16 = np.frombuffer(buf[start:start + n_elements * 2], dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif ttype == GGUF_Q8_0:
        arr = _dequantize_q8_0(buf[start:start + (n_elements // 32) * 34], n_elements)
    else:
        raise ValueError(f"Unsupported mmproj GGUF tensor type {ttype}")
    return arr.reshape(shape)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    c = np.float32(math.sqrt(2.0 / math.pi))
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * (x * x * x))))


def _bilinear_resize(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Bilinear resize for (H, W, C) float32 image in pure NumPy."""
    h, w, c = img.shape
    if h == new_h and w == new_w:
        return img.astype(np.float32, copy=False)
    y = np.linspace(0.0, h - 1.0, new_h, dtype=np.float32) if new_h > 1 else np.zeros(1, dtype=np.float32)
    x = np.linspace(0.0, w - 1.0, new_w, dtype=np.float32) if new_w > 1 else np.zeros(1, dtype=np.float32)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    dy = (y - y0)[:, None, None]
    dx = (x - x0)[None, :, None]
    top = img[y0][:, x0] * (1.0 - dx) + img[y0][:, x1] * dx
    bot = img[y1][:, x0] * (1.0 - dx) + img[y1][:, x1] * dx
    return (top * (1.0 - dy) + bot * dy).astype(np.float32)


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


SUPPORTED_PROJECTORS = frozenset({"qwen3vl_merger", "qwen35vl_merger", "qwen4vl_merger", "qwen4exp_merger"})


class Qwen3VLVision:
    """NumPy implementation of the Qwen3-VL / Qwen3.5-VL / Qwen4-VL vision tower (mmproj GGUF)."""

    def __init__(self, meta: dict, tensors: dict[str, np.ndarray]):
        self.meta = meta
        self.tensors = tensors
        self.projector_type = str(meta.get("clip.projector_type", "qwen3vl_merger"))
        if self.projector_type not in SUPPORTED_PROJECTORS:
            raise ValueError(f"Unsupported clip.projector_type: {self.projector_type}")
        self.n_layers = int(meta["clip.vision.block_count"])
        self.embed_dim = int(meta["clip.vision.embedding_length"])
        self.n_heads = int(meta["clip.vision.attention.head_count"])
        self.head_dim = self.embed_dim // self.n_heads
        self.eps = float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        self.patch_size = int(meta.get("clip.vision.patch_size", 16))
        self.merge_size = int(meta.get("clip.vision.spatial_merge_size", 2))
        self.projection_dim = int(meta["clip.vision.projection_dim"])
        self.image_size = int(meta.get("clip.vision.image_size", 768))
        self.image_mean = np.asarray(meta.get("clip.vision.image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.image_std = np.asarray(meta.get("clip.vision.image_std", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.last_profile: dict[str, float] = {}
        self._wt_cache: dict[str, np.ndarray] = {}

    def _wt(self, name: str) -> np.ndarray:
        """Return cached C-contiguous transposed 2D weight matrix to avoid per-call transpose copies."""
        cached = self._wt_cache.get(name)
        if cached is None:
            cached = np.ascontiguousarray(self.tensors[name].T)
            self._wt_cache[name] = cached
        return cached

    def preprocess(self, rgb: np.ndarray, max_size: int | None = None) -> tuple[np.ndarray, int, int]:
        """Resize RGB (H, W, 3) to multiples of patch_size * merge_size, normalize, and extract merged-order patches.

        Returns (patches[N, 3 * patch_size * patch_size], grid_h, grid_w).
        """
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}")
        if arr.max() > 1.0:
            arr = arr / np.float32(255.0)
        factor = self.patch_size * self.merge_size
        limit = self.image_size if max_size is None else int(max_size)
        h, w = arr.shape[:2]
        if max(h, w) > limit:
            scale = limit / float(max(h, w))
            h, w = max(factor, int(round(h * scale))), max(factor, int(round(w * scale)))
        new_h = max(factor, int(round(h / factor)) * factor)
        new_w = max(factor, int(round(w / factor)) * factor)
        resized = _bilinear_resize(arr, new_h, new_w)
        normed = (resized - self.image_mean) / self.image_std
        chw = normed.transpose(2, 0, 1)  # (3, H, W)
        p, m = self.patch_size, self.merge_size
        gh, gw = new_h // p, new_w // p
        # Spatial 2x2 merged ordering: (gh//m, gw//m, m, m, 3, p, p) -> (gh*gw, 3*p*p)
        patches = (
            chw.reshape(3, gh // m, m, p, gw // m, m, p)
            .transpose(1, 4, 2, 5, 0, 3, 6)
            .reshape(gh * gw, 3 * p * p)
        )
        return patches.astype(np.float32, copy=False), gh, gw

    def _interpolate_pos_embed(self, gh: int, gw: int) -> np.ndarray:
        pos_w = self.tensors["v.position_embd.weight"]  # (base*base, embed_dim)
        base = int(round(math.sqrt(pos_w.shape[0])))
        grid = pos_w.reshape(base, base, self.embed_dim)
        interp = _bilinear_resize(grid, gh, gw)  # (gh, gw, embed_dim)
        m = self.merge_size
        return (
            interp.reshape(gh // m, m, gw // m, m, self.embed_dim)
            .transpose(0, 2, 1, 3, 4)
            .reshape(gh * gw, self.embed_dim)
        )

    def _rope_2d(self, gh: int, gw: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
        m = self.merge_size
        rows = np.arange(gh, dtype=np.float32)[:, None]
        cols = np.arange(gw, dtype=np.float32)[None, :]
        row_grid = np.broadcast_to(rows, (gh, gw))
        col_grid = np.broadcast_to(cols, (gh, gw))
        row_ids = row_grid.reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1)
        col_ids = col_grid.reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1)
        rot_dim = self.head_dim // 2
        inv_freq = np.float32(1.0) / (np.float32(theta) ** (np.arange(0, rot_dim, 2, dtype=np.float32) / np.float32(rot_dim)))
        freqs = np.concatenate([np.outer(row_ids, inv_freq), np.outer(col_ids, inv_freq)], axis=-1)
        emb = np.concatenate([freqs, freqs], axis=-1).astype(np.float32)
        return np.cos(emb), np.sin(emb)

    def encode(
        self,
        rgb: np.ndarray,
        max_size: int | None = None,
        *,
        on_progress=None,
        should_cancel=None,
    ) -> np.ndarray:
        """Encode an RGB image (H, W, 3) into projected vision embeddings of shape (num_tokens, projection_dim)."""
        import time

        t_start = time.perf_counter()
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Vision encoding cancelled.")
        patches, gh, gw = self.preprocess(rgb, max_size=max_size)
        t_pre = time.perf_counter()

        t = self.tensors
        pw_t = self._wt_cache.get("__patch_embd__")
        if pw_t is None:
            pw = t["v.patch_embd.weight"]
            if "v.patch_embd.weight.1" in t:
                pw = pw + t["v.patch_embd.weight.1"]
            pw_t = np.ascontiguousarray(pw.reshape(self.embed_dim, -1).T)
            self._wt_cache["__patch_embd__"] = pw_t
        x = patches @ pw_t + t["v.patch_embd.bias"]
        x = x + self._interpolate_pos_embed(gh, gw)
        t_patch = time.perf_counter()

        cos, sin = self._rope_2d(gh, gw)
        cos = cos[None, :, :]  # (1, N, head_dim)
        sin = sin[None, :, :]
        t_rope = time.perf_counter()

        n = x.shape[0]
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        attn_sec = 0.0
        ffn_sec = 0.0

        for i in range(self.n_layers):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("Vision encoding cancelled.")
            p = f"v.blk.{i}"
            ta0 = time.perf_counter()
            h = _layer_norm(x, t[f"{p}.ln1.weight"], t[f"{p}.ln1.bias"], self.eps)
            qkv = h @ self._wt(f"{p}.attn_qkv.weight") + t[f"{p}.attn_qkv.bias"]
            qkv = qkv.reshape(n, 3, self.n_heads, self.head_dim).transpose(1, 2, 0, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]  # (heads, N, head_dim)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            att = (q @ k.transpose(0, 2, 1)) * scale
            att = np.exp(att - att.max(axis=-1, keepdims=True))
            att = att / att.sum(axis=-1, keepdims=True)
            out = (att @ v).transpose(1, 0, 2).reshape(n, self.embed_dim)
            x = x + (out @ self._wt(f"{p}.attn_out.weight") + t[f"{p}.attn_out.bias"])
            ta1 = time.perf_counter()
            attn_sec += ta1 - ta0

            h2 = _layer_norm(x, t[f"{p}.ln2.weight"], t[f"{p}.ln2.bias"], self.eps)
            ffn = _gelu(h2 @ self._wt(f"{p}.ffn_up.weight") + t[f"{p}.ffn_up.bias"])
            x = x + (ffn @ self._wt(f"{p}.ffn_down.weight") + t[f"{p}.ffn_down.bias"])
            ffn_sec += time.perf_counter() - ta1
            if on_progress is not None:
                on_progress(i + 1, self.n_layers)

        tm0 = time.perf_counter()
        x = _layer_norm(x, t["v.post_ln.weight"], t["v.post_ln.bias"], self.eps)
        merged = x.reshape(n // (self.merge_size * self.merge_size), -1)
        hidden = _gelu(merged @ self._wt("mm.0.weight") + t["mm.0.bias"])
        result = (hidden @ self._wt("mm.2.weight") + t["mm.2.bias"]).astype(np.float32, copy=False)
        t_end = time.perf_counter()
        self.last_profile = {
            "preprocess_ms": (t_pre - t_start) * 1000.0,
            "patch_embed_ms": (t_patch - t_pre) * 1000.0,
            "rope_ms": (t_rope - t_patch) * 1000.0,
            "attention_ms": attn_sec * 1000.0,
            "ffn_ms": ffn_sec * 1000.0,
            "merger_ms": (t_end - tm0) * 1000.0,
            "total_ms": (t_end - t_start) * 1000.0,
        }
        return result


def load_mmproj(source: str | Path | bytes | bytearray | memoryview) -> Qwen3VLVision:
    """Load a Qwen3-VL / Bonsai 2 27B mmproj GGUF file from a path or raw bytes."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    view = memoryview(raw)
    meta, tensor_infos, data_offset = gguf_read(raw)
    tensors = {name: _read_tensor(view, data_offset, info) for name, info in tensor_infos.items()}
    return Qwen3VLVision(meta, tensors)


_VISION_CACHE: tuple[tuple[int, bytes, bytes], Qwen3VLVision] | None = None


def clear_vision_cache() -> None:
    """Drop the cached Qwen3-VL vision encoder so its weights can be reclaimed."""
    global _VISION_CACHE
    _VISION_CACHE = None


def _cached_mmproj(mmproj_bytes: bytes | bytearray | memoryview) -> Qwen3VLVision:
    global _VISION_CACHE
    view = memoryview(mmproj_bytes)
    key = (len(view), bytes(view[:64]), bytes(view[-64:]))
    if _VISION_CACHE is not None and _VISION_CACHE[0] == key:
        return _VISION_CACHE[1]
    vision = load_mmproj(view)
    _VISION_CACHE = (key, vision)
    return vision


def _generate_with_vision_embeddings(
    model,
    prompt: str,
    vis_embs: np.ndarray,
    t0: float,
    steps: int = 0,
    echo: bool = False,
    seed=None,
    thinking: int = 0,
    **sampling_kwargs,
):
    import codecs
    import time

    from engine.sampler import Sampling

    marker = "<|im_start|>user\n"
    if marker in prompt:
        idx = prompt.index(marker) + len(marker)
        prefix_text, suffix_text = prompt[:idx], prompt[idx:]
    else:
        prefix_text, suffix_text = "", prompt

    specials = tuple(getattr(model, "specials", ()) or ())
    extra_specials = tuple(dict.fromkeys((*specials, "<|vision_start|>", "<|vision_end|>")))

    def _enc(text: str) -> list[int]:
        if not text:
            return []
        try:
            return list(model.tokenizer.encode(text, extra_specials))
        except TypeError:
            return list(model.tokenizer.encode(text))

    prefix_ids = _enc(prefix_text)
    suffix_ids = _enc(suffix_text)
    if getattr(model, "bos", None) is not None and (not prefix_ids or prefix_ids[0] != model.bos):
        prefix_ids = [model.bos, *prefix_ids]
    try:
        vs = model.tokenizer.encode("<|vision_start|>", ("<|vision_start|>",))
        ve = model.tokenizer.encode("<|vision_end|>", ("<|vision_end|>",))
        if len(vs) == 1 and len(ve) == 1:
            prefix_ids = [*prefix_ids, int(vs[0])]
            suffix_ids = [int(ve[0]), *suffix_ids]
    except Exception:
        pass  # optional vision boundary tokens absent in this tokenizer

    prompt_len = len(prefix_ids) + len(vis_embs) + len(suffix_ids)
    if prompt_len < 1 or prompt_len > model.seq_len:
        raise ValueError(f"Vision prompt length {prompt_len} outside [1, {model.seq_len}]")
    pos = 0
    for tok in prefix_ids:
        model.forward(int(tok), pos, need_logits=False)
        pos += 1
    logits = model.forward_embeddings(vis_embs, pos=pos, need_logits=(len(suffix_ids) == 0))
    pos += len(vis_embs)
    for i, tok in enumerate(suffix_ids):
        logits = model.forward(int(tok), pos, need_logits=(i == len(suffix_ids) - 1))
        pos += 1

    t_prompt = time.perf_counter()
    prompt_tokens = pos
    prompt_seconds = max(t_prompt - t0, 1e-9)

    valid_fields = set(Sampling.__dataclass_fields__)
    sampling = Sampling(**{k: v for k, v in sampling_kwargs.items() if k in valid_fields and v is not None})
    rng = np.random.default_rng(seed)
    breakers = (
        model.tokenizer.containing(sampling.dry_sequence_breakers)
        if sampling.dry > 0 and hasattr(model.tokenizer, "containing")
        else ()
    )
    draw = model.sampler.drawing(sampling, rng, breakers) if breakers else model.sampler.drawing(sampling, rng)
    stops = set(getattr(model, "stop_tokens", ()) or ())
    if getattr(model, "eos", None) is not None:
        stops.add(model.eos)
    limit = model.seq_len - pos if not steps else min(int(steps), model.seq_len - pos)
    history = list(prefix_ids) + list(suffix_ids)
    written: list[int] = []
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    first_token_seconds = prompt_seconds
    prev_tok = history[-1] if history else getattr(model, "bos", 1)

    try:
        for step_idx in range(max(0, limit)):
            tok = int(draw(logits, history, written))
            if step_idx == 0:
                first_token_seconds = max(time.perf_counter() - t0, 1e-9)
            if tok in stops:
                break
            written.append(tok)
            history.append(tok)
            piece = decoder.decode(model.tokenizer.decode(prev_tok, tok, getattr(model, "bos", 1)), final=False)
            prev_tok = tok
            if piece:
                yield piece
            if step_idx + 1 >= limit or pos >= model.seq_len:
                break
            logits = model.forward(tok, pos, need_logits=True)
            pos += 1
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail
    finally:
        total_seconds = max(time.perf_counter() - t0, 1e-9)
        gen_seconds = max(total_seconds - prompt_seconds, 1e-9)
        sampled_count = len(written)
        model.stats = {
            "tokens": prompt_tokens + sampled_count,
            "seconds": total_seconds,
            "tokens_per_second": sampled_count / gen_seconds if sampled_count else 0.0,
            "sampled": sampled_count,
            "prompt_tokens": prompt_tokens,
            "prompt_seconds": prompt_seconds,
            "prompt_tokens_per_second": prompt_tokens / prompt_seconds,
            "first_token_seconds": first_token_seconds,
            "thought": None,
            "thought_cut": False,
        }


def _f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


def prepare_vision_inputs(
    rgba_bytes,
    width: int,
    height: int,
    mmproj_bytes,
    max_size: int | None = None,
) -> dict:
    """T887.2: preprocess RGBA image and pack mmproj ViT float32 weights for WebGpuVisionRunner."""
    vision = _cached_mmproj(mmproj_bytes)
    rgba = np.frombuffer(rgba_bytes, dtype=np.uint8, count=int(width) * int(height) * 4).reshape(
        int(height), int(width), 4
    )
    patches, gh, gw = vision.preprocess(rgba[:, :, :3], max_size=max_size)
    pos_embed = vision._interpolate_pos_embed(gh, gw)
    t = vision.tensors
    pw = t["v.patch_embd.weight"]
    if "v.patch_embd.weight.1" in t:
        pw = pw + t["v.patch_embd.weight.1"]
    pw = pw.reshape(vision.embed_dim, -1)
    ffn_dim = int(t["v.blk.0.ffn_up.weight"].shape[0])
    merger_hidden_dim = int(t["mm.0.weight"].shape[0])
    layers = []
    for i in range(vision.n_layers):
        p = f"v.blk.{i}"
        layers.append(
            {
                "ln1W": _f32_bytes(t[f"{p}.ln1.weight"]),
                "ln1B": _f32_bytes(t[f"{p}.ln1.bias"]),
                "qkvW": _f32_bytes(t[f"{p}.attn_qkv.weight"]),
                "qkvB": _f32_bytes(t[f"{p}.attn_qkv.bias"]),
                "outW": _f32_bytes(t[f"{p}.attn_out.weight"]),
                "outB": _f32_bytes(t[f"{p}.attn_out.bias"]),
                "ln2W": _f32_bytes(t[f"{p}.ln2.weight"]),
                "ln2B": _f32_bytes(t[f"{p}.ln2.bias"]),
                "ffnUpW": _f32_bytes(t[f"{p}.ffn_up.weight"]),
                "ffnUpB": _f32_bytes(t[f"{p}.ffn_up.bias"]),
                "ffnDownW": _f32_bytes(t[f"{p}.ffn_down.weight"]),
                "ffnDownB": _f32_bytes(t[f"{p}.ffn_down.bias"]),
            }
        )
    return {
        "config": {
            "nLayers": vision.n_layers,
            "embedDim": vision.embed_dim,
            "nHeads": vision.n_heads,
            "headDim": vision.head_dim,
            "ffnDim": ffn_dim,
            "eps": vision.eps,
            "mergeSize": vision.merge_size,
            "projectionDim": vision.projection_dim,
            "patchDim": int(patches.shape[1]),
            "mergerHiddenDim": merger_hidden_dim,
        },
        "gh": int(gh),
        "gw": int(gw),
        "patches": _f32_bytes(patches),
        "posEmbed": _f32_bytes(pos_embed),
        "patchW": _f32_bytes(pw),
        "patchB": _f32_bytes(t["v.patch_embd.bias"]),
        "layers": layers,
        "postLnW": _f32_bytes(t["v.post_ln.weight"]),
        "postLnB": _f32_bytes(t["v.post_ln.bias"]),
        "mm0W": _f32_bytes(t["mm.0.weight"]),
        "mm0B": _f32_bytes(t["mm.0.bias"]),
        "mm2W": _f32_bytes(t["mm.2.weight"]),
        "mm2B": _f32_bytes(t["mm.2.bias"]),
    }


def generate_with_embeddings(
    model,
    prompt: str,
    emb_bytes,
    num_tokens: int,
    projection_dim: int,
    steps: int = 0,
    echo: bool = False,
    seed=None,
    thinking: int = 0,
    **sampling_kwargs,
):
    """T887.2: inject precomputed float32 vision embeddings (e.g. from WebGpuVisionRunner) and yield text."""
    import time

    t0 = time.perf_counter()
    n_tok = int(num_tokens)
    p_dim = int(projection_dim)
    vis_embs = (
        np.frombuffer(emb_bytes, dtype=np.float32, count=n_tok * p_dim)
        .reshape(n_tok, p_dim)
        .copy()
    )
    yield from _generate_with_vision_embeddings(
        model, prompt, vis_embs, t0, steps=steps, echo=echo, seed=seed, thinking=thinking, **sampling_kwargs
    )


def generate_with_image(
    model,
    prompt: str,
    rgba_bytes,
    width: int,
    height: int,
    mmproj_bytes,
    steps: int = 0,
    echo: bool = False,
    seed=None,
    thinking: int = 0,
    on_progress=None,
    should_cancel=None,
    **sampling_kwargs,
):
    """T284/T879: encode an RGBA image with mmproj, inject vision embeddings into the prompt, and yield generated text."""
    import time

    t0 = time.perf_counter()
    vision = _cached_mmproj(mmproj_bytes)
    rgba = np.frombuffer(rgba_bytes, dtype=np.uint8, count=int(width) * int(height) * 4).reshape(int(height), int(width), 4)
    vis_embs = vision.encode(rgba[:, :, :3], on_progress=on_progress, should_cancel=should_cancel)
    yield from _generate_with_vision_embeddings(
        model, prompt, vis_embs, t0, steps=steps, echo=echo, seed=seed, thinking=thinking, **sampling_kwargs
    )


def generate_with_video(
    model,
    prompt: str,
    frames_rgba: list,
    width: int,
    height: int,
    mmproj_bytes,
    *,
    max_frames: int = 8,
    max_size: int | None = None,
    steps: int = 0,
    echo: bool = False,
    seed=None,
    thinking: int = 0,
    on_progress=None,
    should_cancel=None,
    **sampling_kwargs,
):
    """T698/T324/T887.3: sample & encode RGBA video frames via engine.video.encode_video and yield generated text."""
    import time

    from engine.video import encode_video

    t0 = time.perf_counter()
    vision = _cached_mmproj(mmproj_bytes)
    rgb_frames = [
        np.frombuffer(raw, dtype=np.uint8, count=int(width) * int(height) * 4).reshape(int(height), int(width), 4)[:, :, :3]
        for raw in frames_rgba
    ]
    vis_embs, _pos_ids = encode_video(
        vision,
        rgb_frames,
        max_frames=max_frames,
        max_size=max_size,
        on_progress=on_progress,
        should_cancel=should_cancel,
    )
    yield from _generate_with_vision_embeddings(
        model, prompt, vis_embs, t0, steps=steps, echo=echo, seed=seed, thinking=thinking, **sampling_kwargs
    )


def estimate_patch_budget(
    width: int,
    height: int,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    max_size: int = 768,
    hidden_dim: int = 1024,
) -> dict[str, int | float]:
    """Estimate vision patch grid, merged token count, and activation memory (MB) (T922.2.1)."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive integers")
    if patch_size <= 0 or merge_size <= 0 or max_size <= 0:
        raise ValueError("patch_size, merge_size, and max_size must be positive")
    factor = patch_size * merge_size
    h, w = int(height), int(width)
    if max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        h = max(factor, int(round(h * scale)))
        w = max(factor, int(round(w * scale)))
    new_h = max(factor, int(round(h / factor)) * factor)
    new_w = max(factor, int(round(w / factor)) * factor)
    grid_h = new_h // patch_size
    grid_w = new_w // patch_size
    num_patches = grid_h * grid_w
    tokens = (grid_h // merge_size) * (grid_w // merge_size)
    # Approximate FP32 patch + attention workspace footprint in MB
    patch_bytes = num_patches * 3 * patch_size * patch_size * 4
    embed_bytes = num_patches * hidden_dim * 4 * 4
    est_mb = round((patch_bytes + embed_bytes) / (1024 * 1024), 2)
    return {
        "resized_width": new_w,
        "resized_height": new_h,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "patches": num_patches,
        "tokens": tokens,
        "estimated_memory_mb": est_mb,
    }


def parse_jpeg_exif_orientation(data: bytes | bytearray | memoryview) -> int:
    """Read EXIF Orientation tag (1..8) from JPEG APP1 header; return 1 if absent (T922.2.2)."""
    buf = memoryview(data)
    if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return 1
    pos = 2
    while pos + 4 <= len(buf):
        if buf[pos] != 0xFF:
            break
        marker = buf[pos + 1]
        pos += 2
        if marker in (0xD9, 0xDA):  # EOI or SOS
            break
        if marker == 0x01 or (0xD0 <= marker <= 0xD7):
            continue
        seg_len = int.from_bytes(buf[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > len(buf):
            break
        if marker == 0xE1 and seg_len >= 16 and bytes(buf[pos + 2 : pos + 8]) == b"Exif\x00\x00":
            tiff = buf[pos + 8 : pos + seg_len]
            if len(tiff) < 8:
                return 1
            endian = bytes(tiff[0:2])
            if endian == b"II":
                bo = "little"
            elif endian == b"MM":
                bo = "big"
            else:
                return 1
            if int.from_bytes(tiff[2:4], bo) != 42:
                return 1
            ifd_off = int.from_bytes(tiff[4:8], bo)
            if ifd_off + 2 > len(tiff):
                return 1
            count = int.from_bytes(tiff[ifd_off : ifd_off + 2], bo)
            entry_pos = ifd_off + 2
            for _ in range(count):
                if entry_pos + 12 > len(tiff):
                    break
                tag = int.from_bytes(tiff[entry_pos : entry_pos + 2], bo)
                if tag == 0x0112:
                    val = int.from_bytes(tiff[entry_pos + 8 : entry_pos + 10], bo)
                    return val if 1 <= val <= 8 else 1
                entry_pos += 12
            return 1
        pos += seg_len
    return 1


def apply_exif_orientation(rgb: np.ndarray, orientation: int) -> np.ndarray:
    """Apply EXIF Orientation (1..8) to an (H, W, C) image array (T922.2.2)."""
    if orientation == 2:
        return np.ascontiguousarray(rgb[:, ::-1])
    if orientation == 3:
        return np.ascontiguousarray(rgb[::-1, ::-1])
    if orientation == 4:
        return np.ascontiguousarray(rgb[::-1, :])
    if orientation == 5:
        return np.ascontiguousarray(np.rot90(rgb, k=1)[:, ::-1])
    if orientation == 6:
        return np.ascontiguousarray(np.rot90(rgb, k=3))
    if orientation == 7:
        return np.ascontiguousarray(np.rot90(rgb, k=3)[:, ::-1])
    if orientation == 8:
        return np.ascontiguousarray(np.rot90(rgb, k=1))
    return rgb


def resize_with_exif(
    rgb: np.ndarray,
    *,
    orientation: int = 1,
    max_side: int = 768,
) -> np.ndarray:
    """Apply EXIF rotation and downscale high-resolution images so max(H, W) <= max_side (T922.2.2)."""
    oriented = apply_exif_orientation(np.asarray(rgb, dtype=np.float32), orientation)
    h, w = oriented.shape[:2]
    if max(h, w) <= max_side:
        return oriented
    scale = max_side / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    return _bilinear_resize(oriented, new_h, new_w)
