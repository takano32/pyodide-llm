# gpu_answers.py (T465.1)
# What the engine's shaders compute, in NumPy, for the stand-in WebGPU device of the checks that run the model's GPU
# worker without a GPU (tests/fakes/webgpu.ts's answer; tests/fakes/gpu-answers.ts hands each dispatch's buffers
# here, in Pyodide, and writes back what these return). The owner's (2026-10-31): Python where it can be, JavaScript the
# bridge alone. Each is the arithmetic its shader means, on the engine's own Python where there is one (engine.packing:
# the int8 quantization quantize_x reproduces, the ternary codes), in float64 sums stored as float32.
#
# The same as the shaders: what each writes, from the bindings as they lay out. Simpler: the whole output whatever the
# workgroups dispatched, and none of a form's tiles, f16 or subgroups.
import math

import numpy as np
from convert.grids import codebooks as grids
from convert.superblocks import SUPERBLOCKS
from engine.packing import quantize as quantized
from engine.packing import unpack_ternary

GROUP = 32


def bytes(raw, _bytes=bytes):
    """a buffer's bytes as JavaScript hands them (a Uint8Array: its to_py() is a memoryview), or bytes"""
    return raw.to_py().tobytes() if hasattr(raw, "to_py") else _bytes(raw)


def halves(raw):
    """float16 bits (bytes) -> float64 values"""
    return np.frombuffer(bytes(raw), dtype=np.float16).astype(np.float64)


def flash_tile(q, keys, values, heads, kv_heads, scale, window, tokens, pos, size):
    """The prompt's attention (shaders/attention.ts's flashTile): q float32 [tokens][heads][size], the keys and values
    float16 [positions][kv heads][size]; token t at pos + t attends the positions up to its own (the last window of them
    where window is not 0). -> the output, float32 [tokens][heads][size], as bytes"""
    q = np.frombuffer(bytes(q), dtype=np.float32).astype(np.float64)
    k, v = halves(keys), halves(values)
    kv_dim, q_dim = kv_heads * size, heads * size
    k, v = k[: len(k) // kv_dim * kv_dim].reshape(-1, kv_dim), v[: len(v) // kv_dim * kv_dim].reshape(-1, kv_dim)
    out = np.zeros(tokens * q_dim)
    for t in range(tokens):
        seen = pos + t + 1
        first = max(0, seen - window) if window else 0
        for h in range(heads):
            kv = h // (heads // kv_heads) * size
            row = q[t * q_dim + h * size: t * q_dim + (h + 1) * size]
            scores = np.full(seen, -np.inf)
            scores[first:] = k[first:seen, kv: kv + size] @ (row * scale)
            weights = np.exp(scores - scores.max())
            out[t * q_dim + h * size: t * q_dim + (h + 1) * size] = weights @ v[:seen, kv: kv + size] / weights.sum()
    return out.astype(np.float32).tobytes()


def quantize(x, n, stride, tokens):
    """QUANTIZE: x float32 [tokens][stride], the first n of each token -> (codes int8 [tokens][stride], scales float32
    [tokens][stride / 32]) as bytes, as quantize_x writes them (engine.packing's quantize, which the kernel reproduces)"""
    x = np.frombuffer(bytes(x), dtype=np.float32)
    codes, scales = np.zeros(tokens * stride, dtype=np.int8), np.zeros(tokens * stride // GROUP, dtype=np.float32)
    for t in range(tokens):
        row = np.nan_to_num(x[t * stride: t * stride + n], nan=0.0, posinf=0.0, neginf=0.0)
        c, s = quantized(row.reshape(1, n))
        codes[t * stride: t * stride + n] = c.reshape(-1)
        scales[t * stride // GROUP: t * stride // GROUP + n // GROUP] = s
    return codes.tobytes(), scales.tobytes()


def codebooks():
    """(T465.2) the codebooks of llama.cpp's IQ types as a checkpoint carries them (convert/grids.py's), as bytes"""
    return grids()[0]


def tiled(packing, stored, scales, x, xs, y, rows, n, x_stride, y_stride, add, tokens):
    """A tiled form of a prompt's matrices (shaders/prompt.ts's promptForms): rows of n weights (int8 with a float32 scale
    a group of 32 of a row; ternary codes with one a group of 128; T465.2: blocks of a type of llama.cpp's, read by the
    converter's own readers, convert/superblocks.py's, whose scales are in the blocks and whose codebooks are the ones
    codebooks() gives: the check's are the plan's, which a check writes from there), x float32 [tokens][x_stride] (xs None) or its int8
    codes with their scales (packed: xs a float32 a group of 32), y float32 [tokens][y_stride]. -> y = W x, or y + W x
    where add, as bytes"""
    if packing == "int8":
        w = np.frombuffer(bytes(stored), dtype=np.int8)[: rows * n].astype(np.float64).reshape(rows, n)
        per = GROUP
    elif packing == "ternary":
        w = unpack_ternary(np.frombuffer(bytes(stored), dtype=np.uint8)[: rows * n // 4]).astype(np.float64).reshape(rows, n)
        per = 4 * GROUP
    elif packing in SUPERBLOCKS:
        _, size, read = SUPERBLOCKS[packing]
        w = read(bytes(stored)[: rows * n // 256 * size]).astype(np.float64).reshape(rows, n)
        per = None
    else:
        raise ValueError(f"gpu_answers: no answer for {packing}")
    if per:
        s = np.frombuffer(bytes(scales), dtype=np.float32)[: rows * n // per].astype(np.float64).reshape(rows, n // per)
        w = w * np.repeat(s, per, axis=1)
    y = np.frombuffer(bytes(y), dtype=np.float32).astype(np.float64).copy()
    if xs is None:
        values = np.frombuffer(bytes(x), dtype=np.float32).astype(np.float64)
        inputs = [values[t * x_stride: t * x_stride + n] for t in range(tokens)]
    else:
        codes, groups = np.frombuffer(bytes(x), dtype=np.int8).astype(np.float64), np.frombuffer(bytes(xs), dtype=np.float32).astype(np.float64)
        inputs = [codes[t * x_stride: t * x_stride + n] * np.repeat(groups[t * x_stride // GROUP: t * x_stride // GROUP + n // GROUP], GROUP) for t in range(tokens)]
    for t, values in enumerate(inputs):
        product = w @ values
        y[t * y_stride: t * y_stride + rows] = (y[t * y_stride: t * y_stride + rows] if add else 0) + product
    return y.astype(np.float32).tobytes()


# ---- T465.4: a generated token's step (gpu/tokens.ts's passes): its row of the embedding, the fused matrices of its
# layer, and the sampler. Each takes the bytes of its bindings and returns the bytes of what it writes.

def embed(table, scales, state, n, first, rows):
    """EMBED: the state's token's row of an int8 table (groups of 32 with a float32 scale each), a piece of rows from
    first (rows 0: the whole table) -> the row, float32, as bytes; None where the token is not in the piece"""
    token = int(np.frombuffer(bytes(state), dtype=np.uint32)[4])
    row = token - first
    # (a token before the piece: u32's row wraps past rows, and nothing is written; T465.4's review)
    if rows and not 0 <= row < rows:
        return None
    values = np.frombuffer(bytes(table), dtype=np.int8)[row * n: (row + 1) * n].astype(np.float32)
    d = np.frombuffer(bytes(scales), dtype=np.float32)[row * n // GROUP: (row + 1) * n // GROUP]
    return (values * np.repeat(d, GROUP)).astype(np.float32).tobytes()


def embed_ternary(table, scales, state, n, first, rows):
    """(T465.6.3) EMBED_TERNARY: the state's token's row of a ternary table (16 codes a word, a float32 scale a group of
    128: the GPU's, widened), a piece of rows from first -> the row, float32, as bytes; None where the token is not in it"""
    token = int(np.frombuffer(bytes(state), dtype=np.uint32)[4])
    row = token - first
    if rows and not 0 <= row < rows:
        return None
    values = unpack_ternary(np.frombuffer(bytes(table), dtype=np.uint8)[row * n // 4: (row + 1) * n // 4]).astype(np.float32)
    d = np.frombuffer(bytes(scales), dtype=np.float32)[row * n // (4 * GROUP): (row + 1) * n // (4 * GROUP)]
    return (values * np.repeat(d, 4 * GROUP)).astype(np.float32).tobytes()


def gelu_erf(v):
    """(T344) the exact GELU, erf by Abramowitz and Stegun's 7.1.26, as the shaders' (llama.cpp's glu.wgsl) is written,
    of float64s"""
    z = np.abs(v) * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z))
    return 0.5 * v * (1.0 + np.sign(v) * y)


# the activations of a gated FFN's output (a fused matrix's of gate and up), by the output's name
GLUS = {"swiglu": lambda v: v / (1.0 + np.exp(-v)),
        "geglu": lambda v: 0.5 * v * (1.0 + np.tanh(np.clip(0.7978845608028654 * (v + 0.044715 * v ** 3), -9.010913, 9.010913))),
        "geglu_erf": gelu_erf}


def fused(norm, output, weights, scales, x, params, norm_weight, dst):
    """fusedMatVec (shaders/fused.ts): the rows of an int8 matrix (float32 scales a group of 32 of a row) times x, x
    through the norm first where norm (its weight at params' normAt, the scale of x's mean square and eps), into dst:
    "write" (as they are), "add" (to what is there), "swiglu", "geglu" and (T344) "geglu_erf" (the rows params' second
    after them are up's).
    -> dst, as bytes. (The "rope" write is fused_rope's.)"""
    rows, words, per_row, second, eps, norm_at = row_params(params)
    n = per_row * GROUP
    return product(norm, output, weights, scales, np.frombuffer(bytes(x), dtype=np.float32)[:n].astype(np.float64), params, norm_weight, dst)


def product(norm, output, weights, scales, v, params, norm_weight, dst, packing="int8"):
    """fused()'s, of the vector v (float64) as it is read (T465.6.3: of a matrix of a packing: matrix()'s)"""
    rows, words, per_row, second, eps, norm_at = row_params(params)
    n = per_row * GROUP
    scale = 1.0
    if norm:
        scale = 1.0 / math.sqrt(float(np.mean(v * v)) + eps)
        v = v * np.frombuffer(bytes(norm_weight), dtype=np.float32)[norm_at: norm_at + n]
    sums = matrix(weights, scales, per_row, rows + (second if output in GLUS else 0), packing) @ v * scale
    out = np.frombuffer(bytes(dst), dtype=np.float32).astype(np.float64).copy()
    value = sums[:rows]
    if output == "write":
        out[:rows] = value
    elif output == "add":
        out[:rows] += value
    elif output in GLUS:
        out[:rows] = GLUS[output](value) * sums[second: second + rows]
    else:
        raise ValueError(f"gpu_answers: no answer for the fused output {output}")
    return out.astype(np.float32).tobytes()


def fused_rope(norm, weights, scales, x, params, norm_weight, keys, values, angles, step):
    """fusedMatVec's "rope" write: its rows (q's, then k's, then v's) as fused() makes them, q's and k's turned by RoPE
    at the step's position (the first `turned` values of a head, in pairs), q into q, the keys and values into the cache
    at the position as float16 pairs -> (q, the keys, the values), as bytes"""
    words = np.frombuffer(bytes(params), dtype=np.uint32)
    q_rows, kv_rows, size, turned = (int(w) for w in words[6:10])
    rows = int(words[0])
    made = np.frombuffer(fused(norm, "write", weights, scales, x, params, norm_weight, np.zeros(rows, dtype=np.float32).tobytes()), dtype=np.float32).astype(np.float64)
    return rope_into(made, q_rows, kv_rows, size, turned, keys, values, angles, step)


def rope_into(made, q_rows, kv_rows, size, turned, keys, values, angles, step):
    """write_pair's (shaders/fused.ts), of rows q, k and v one after the other: -> (q, the keys, the values) as bytes"""
    pos = int(np.frombuffer(bytes(step), dtype=np.uint32)[1])
    table = np.frombuffer(bytes(angles), dtype=np.float32).astype(np.float64)
    half = size // 2
    cos, sin = table[pos * size: pos * size + half], table[pos * size + half: pos * size + size]

    def turn(rows):
        out = rows.copy()
        for at in range(0, len(rows), size):
            for i in range(0, min(turned, size), 2):
                c, s = cos[i // 2], sin[i // 2]
                v0, v1 = rows[at + i], rows[at + i + 1]
                out[at + i], out[at + i + 1] = v0 * c - v1 * s, v0 * s + v1 * c
        return out

    q = turn(made[:q_rows]).astype(np.float32)
    k = turn(made[q_rows: q_rows + kv_rows])
    v = made[q_rows + kv_rows: q_rows + 2 * kv_rows]
    cache_k = np.frombuffer(bytes(keys), dtype=np.float16).copy()
    cache_v = np.frombuffer(bytes(values), dtype=np.float16).copy()
    cache_k[pos * kv_rows: (pos + 1) * kv_rows] = k.astype(np.float16)
    cache_v[pos * kv_rows: (pos + 1) * kv_rows] = v.astype(np.float16)
    return q.tobytes(), cache_k.tobytes(), cache_v.tobytes()


def row_params(params):
    """the fused matrices' Params: rows, words of a row, groups of a row, up's rows after gate's, eps, the norm's start"""
    words = np.frombuffer(bytes(params), dtype=np.uint32)
    return int(words[0]), int(words[1]), int(words[2]), int(words[3]), float(np.frombuffer(bytes(params), dtype=np.float32)[4]), int(words[5])


def matrix(weights, scales, per_row, rows, packing="int8"):
    """rows of a matrix as float64 [rows][per_row * 32]: int8 with a float32 scale a group of 32; T465.6.3: ternary codes
    (16 a word) with a float32 scale a group of 128 (the GPU's, widened from the file's float16s); llama.cpp's blocks by
    the converter's readers, their scales inside (an IQ type's codebooks the converter's, which are the ones bound)"""
    n = per_row * GROUP
    if packing == "ternary":
        w = unpack_ternary(np.frombuffer(bytes(weights), dtype=np.uint8)[: rows * n // 4]).astype(np.float64).reshape(rows, n)
        s = np.frombuffer(bytes(scales), dtype=np.float32)[: rows * n // (4 * GROUP)].astype(np.float64).reshape(rows, n // (4 * GROUP))
        return w * np.repeat(s, 4 * GROUP, axis=1)
    if packing in SUPERBLOCKS:
        _, size, read = SUPERBLOCKS[packing]
        return read(bytes(weights)[: rows * n // 256 * size]).astype(np.float64).reshape(rows, n)
    w = np.frombuffer(bytes(weights), dtype=np.int8)[: rows * n].astype(np.float64).reshape(rows, n)
    s = np.frombuffer(bytes(scales), dtype=np.float32)[: rows * per_row].astype(np.float64).reshape(rows, per_row)
    return w * np.repeat(s, GROUP, axis=1)


WINDOW = 64  # the State's recent tokens (shaders/run.ts's REPETITION_WINDOW, the CPU's)


def sample(logits, state, chosen, randoms, settings):
    """SAMPLE (shaders/sample.ts): the repetition penalty on the distinct tokens of the state's window, the presence
    penalty on those of them sampled (both into the logits, in place), then the token: the largest logit at temperature
    0, else the CPU's draw (engine.sampler's NumpySampler, with the run's random number of this step); into chosen and
    the state, as finish() writes them (a stop token: stopped). A step whose logits hold a NaN or +inf, or none over
    -3.4e38: not_finite and stopped, nothing chosen. -> (the logits, the state, chosen), as bytes"""
    from engine.sampler import NumpySampler, Sampling
    words = np.frombuffer(bytes(state), dtype=np.uint32).copy()
    out = np.frombuffer(bytes(logits), dtype=np.float32).copy()
    picks = np.frombuffer(bytes(chosen), dtype=np.uint32).copy()
    unit = np.frombuffer(bytes(settings), dtype=np.uint32)
    reals = np.frombuffer(bytes(settings), dtype=np.float32)
    vocab, stops, top_k = int(unit[0]), int(unit[1]), int(unit[2])
    presence, temperature, topp, penalty, min_p = (float(reals[i]) for i in range(3, 8))
    stop = {int(t) for t in unit[8: 8 + stops]}
    if words[7]:
        return out.tobytes(), words.tobytes(), picks.tobytes()
    history, written = int(words[6]), int(words[2])
    recent = words[8: 8 + WINDOW]
    window, latest = min(history, WINDOW), min(written, WINDOW)
    for t in range(window):
        token = int(recent[t])
        if token in (int(r) for r in recent[:t]) or token >= vocab:
            continue
        value = out[token]
        if penalty != 1.0:
            value = value / np.float32(penalty) if value > 0 else value * np.float32(penalty)
        if any(int(recent[j]) == token and (history - 1 - j) % WINDOW < latest for j in range(window)):
            value = value - np.float32(presence)
        out[token] = value
    view = out[:vocab]
    if np.isnan(view).any() or np.isposinf(view).any() or not (view > -3.4e38).any():
        words[3], words[7] = 1, 1
        return out.tobytes(), words.tobytes(), picks.tobytes()
    if temperature == 0.0:
        token = int(np.argmax(view))
    else:
        r = float(np.frombuffer(bytes(randoms), dtype=np.float32)[int(words[5])])

        class Given:
            def random(self):
                return r
        draw = NumpySampler().drawing(Sampling(temperature=temperature, topp=topp, top_k=top_k, min_p=min_p), Given())
        token = draw(view.copy(), [], [])
    at = int(words[5])
    picks[at] = token
    words[5] = at + 1
    if token in stop:
        words[7] = 1
    else:
        words[4] = token
        words[1] += 1
        words[8 + history % WINDOW] = token
        words[6] = history + 1
        words[2] += 1
    return out.tobytes(), words.tobytes(), picks.tobytes()


# ---- T465.4: the DP4A forms of a token's layer: the norm with the quantizer (NORM_QUANTIZE), or apart (RMSNORM, then
# QUANTIZE), and the matrix by the quantized vector (fusedDp4aMatVec: no norm on its read, T150's writes)

def norm_params(norm):
    """Norm (device.ts's normShape): the size, the weight's start, eps"""
    words = np.frombuffer(bytes(norm), dtype=np.uint32)
    return int(words[0]), int(words[1]), float(np.frombuffer(bytes(norm), dtype=np.float32)[2])


def normed(x, weight, norm, tokens):
    """weight × (s × x) of each token's row, s the inverse root of its mean square and eps, in float32 as RMSNORM"""
    size, at, eps = norm_params(norm)
    rows = np.frombuffer(bytes(x), dtype=np.float32)[: tokens * size].reshape(tokens, size)
    w = np.frombuffer(bytes(weight), dtype=np.float32)[at: at + size]
    s = (1.0 / np.sqrt(np.mean(rows.astype(np.float64) ** 2, axis=1) + eps)).astype(np.float32)
    return (w * (s[:, None] * rows)).astype(np.float32)


def rmsnorm(x, weight, norm, step):
    """RMSNORM: x, the weight, the Norm, the step (tokens) -> dst, as bytes"""
    tokens = int(np.frombuffer(bytes(step), dtype=np.uint32)[0])
    return normed(x, weight, norm, tokens).tobytes()


def rms_rows(x, weight, norm, step, across, out, add):
    """(T465.6) shaders/steps.ts's rmsNorm, each row of the dispatch (across a token: its x, from the Norm's fourth word
    first rows on) normed: weight × (s × x), s the inverse root of the row's mean square and eps, into out (None: x
    in place, HEAD_NORM's), added to what is there where add (RMSNORM_ADD's) -> what it wrote, as bytes"""
    size, at, eps = norm_params(norm)
    first = int(np.frombuffer(bytes(norm), dtype=np.uint32)[3])
    tokens = int(np.frombuffer(bytes(step), dtype=np.uint32)[0])
    source = np.frombuffer(bytes(x), dtype=np.float32)
    target = (source if out is None else np.frombuffer(bytes(out), dtype=np.float32)).copy()
    w = np.frombuffer(bytes(weight), dtype=np.float32)[at: at + size]
    for token in range(tokens):
        for row in range(across):
            start = (token * across + row + first) * size
            values = source[start: start + size]
            s = np.float32(1.0 / math.sqrt(float(np.mean(values.astype(np.float64) ** 2)) + eps))
            written = (w * (s * values)).astype(np.float32)
            target[start: start + size] = target[start: start + size] + written if add else written
    return target.tobytes()


def layer_norm(x, weight, bias, norm, step, across, out):
    """(T465.6.2) LAYER_NORM: each row of the dispatch (across a token, its x) as the CPU's layernorm: weight × (s × (x
    - mean)) + bias, s the inverse root of the variance and eps, in float32 -> out, as bytes"""
    size, at, eps = norm_params(norm)
    tokens = int(np.frombuffer(bytes(step), dtype=np.uint32)[0])
    source = np.frombuffer(bytes(x), dtype=np.float32)
    target = np.frombuffer(bytes(out), dtype=np.float32).copy()
    w = np.frombuffer(bytes(weight), dtype=np.float32)[at: at + size]
    b = np.frombuffer(bytes(bias), dtype=np.float32)[at: at + size]
    for row in range(tokens * across):
        values = source[row * size: (row + 1) * size]
        mean = np.float32(np.mean(values.astype(np.float64)))
        s = np.float32(1.0 / math.sqrt(float(np.mean((values - mean).astype(np.float64) ** 2)) + eps))
        target[row * size: (row + 1) * size] = (w * (s * (values - mean)) + b).astype(np.float32)
    return target.tobytes()


def gelu(gate, size, step):
    """(T465.6.2) GELU: each token's n values of gate, the tanh approximation (its argument clamped) -> gate, as bytes"""
    n = int(np.frombuffer(bytes(size), dtype=np.uint32)[0])
    tokens = int(np.frombuffer(bytes(step), dtype=np.uint32)[0])
    out = np.frombuffer(bytes(gate), dtype=np.float32).copy()
    v = out[: tokens * n].astype(np.float64)
    out[: tokens * n] = 0.5 * v * (1.0 + np.tanh(np.clip(0.7978845608028654 * (v + 0.044715 * v ** 3), -9.010913, 9.010913)))
    return out.tobytes()


def add(y, bias, shape, step):
    """ADD: each token's row of y (n of the Bias, the dispatch's y a token) plus the bias at its start, or (byPos) the
    bias's row of the token's position -> y, as bytes"""
    n, at, by_pos = (int(w) for w in np.frombuffer(bytes(shape), dtype=np.uint32)[:3])
    tokens, pos = (int(w) for w in np.frombuffer(bytes(step), dtype=np.uint32)[:2])
    out = np.frombuffer(bytes(y), dtype=np.float32).copy()
    b = np.frombuffer(bytes(bias), dtype=np.float32)
    for token in range(tokens):
        start = at + (pos + token) * by_pos
        out[token * n: (token + 1) * n] += b[start: start + n]
    return out.tobytes()


def token_rope(rows, params, keys, values, angles, step):
    """TOKEN_ROPE: the rows q, k and v as a matrix wrote them (rows of its Params), each pair as fused_rope's write ->
    (q, the keys, the values), as bytes"""
    words = np.frombuffer(bytes(params), dtype=np.uint32)
    count, q_rows, kv_rows, size, turned = int(words[0]), *(int(w) for w in words[6:10])
    made = np.frombuffer(bytes(rows), dtype=np.float32)[:count].astype(np.float64)
    return rope_into(made, q_rows, kv_rows, size, turned, keys, values, angles, step)


def norm_quantize(x, weight, norm, step):
    """NORM_QUANTIZE: RMSNORM's values of each token quantized as QUANTIZE does -> (codes, scales), as bytes"""
    tokens = int(np.frombuffer(bytes(step), dtype=np.uint32)[0])
    values = normed(x, weight, norm, tokens)
    codes, scales = quantized(values.reshape(1, -1))
    return codes.tobytes(), scales.tobytes()


def dp4a(output, weights, scales, xq, xs, params, dst, packing="int8"):
    """fusedDp4aMatVec: a matrix's rows (int8; T465.6.3: ternary, llama.cpp's blocks: matrix()'s) by the quantized
    vector (codes times their group's scale), written as fused() writes -> dst, as bytes"""
    rows, words, per_row, second, eps, norm_at = row_params(params)
    n = per_row * GROUP
    v = np.frombuffer(bytes(xq), dtype=np.int8)[:n].astype(np.float64) * np.repeat(np.frombuffer(bytes(xs), dtype=np.float32)[:per_row].astype(np.float64), GROUP)
    return product(False, output, weights, scales, v, params, None, dst, packing)


def dp4a_rope(weights, scales, xq, xs, params, keys, values, angles, step, packing="int8"):
    """fusedDp4aMatVec's "rope" write -> (q, the keys, the values), as bytes"""
    words = np.frombuffer(bytes(params), dtype=np.uint32)
    rows, q_rows, kv_rows, size, turned = int(words[0]), *(int(w) for w in words[6:10])
    made = np.frombuffer(dp4a("write", weights, scales, xq, xs, params, np.zeros(rows, dtype=np.float32).tobytes(), packing), dtype=np.float32).astype(np.float64)
    return rope_into(made, q_rows, kv_rows, size, turned, keys, values, angles, step)


# ---- T465.6.4: the kinds of layers that keep a state: an LFM2's convolution layers (SHORT_CONV, CONV_STATE) and a
# Qwen3.5's linear-attention layers (DELTA_GATES, DELTA_CONV, DELTA_CONV_STATE, DELTA_NET), and the gate of SWIGLU,
# each as shaders/steps.ts has it (the sums in float64; np.exp: an infinity past float64's where WGSL's is too, not an
# OverflowError). tests/unit/test_gpu_answers.py holds what the checks do not reach

def u32s(raw):
    return np.frombuffer(bytes(raw), dtype=np.uint32)


def f32s(raw):
    return np.frombuffer(bytes(raw), dtype=np.float32)


def short_conv(mixed, taps, rows, out, conv, step):
    """SHORT_CONV: each token's channel c the sum over taps of the tap's weight times h = B × z of the token that many
    before it (the rows of the tokens before the block where it reaches before), times C -> out, as bytes"""
    dim, count, at = (int(w) for w in u32s(conv)[:3])
    tokens = int(u32s(step)[0])
    m, w, r, o = f32s(mixed).astype(np.float64), f32s(taps).astype(np.float64), f32s(rows).astype(np.float64), f32s(out).copy()

    def moved(t, c):
        if t < 0:
            return r[at + (count + t) * dim + c]
        return m[t * 3 * dim + c] * m[t * 3 * dim + 2 * dim + c]

    for token in range(tokens):
        first = token + 1 - count
        for c in range(dim):
            total = sum(w[at + j * dim + c] * moved(first + j, c) for j in range(count))
            o[token * dim + c] = m[token * 3 * dim + dim + c] * total
    return o.tobytes()


def conv_state(mixed, rows, conv, step):
    """CONV_STATE: the last taps of h = B × z (the block's tokens, then the rows before where the block is shorter) into
    the rows -> the rows, as bytes"""
    dim, count, at = (int(w) for w in u32s(conv)[:3])
    tokens = int(u32s(step)[0])
    m, r = f32s(mixed).astype(np.float64), f32s(rows).copy()
    before = r.copy()
    for j in range(count):
        t = tokens + j - count
        for c in range(dim):
            r[at + j * dim + c] = before[at + (j + tokens) * dim + c] if t < 0 else m[t * 3 * dim + c] * m[t * 3 * dim + 2 * dim + c]
    return r.tobytes()


def delta_gates(x, wb, wa, dt_bias, decay, work, gates, step):
    """DELTA_GATES: each value head's beta (sigmoid of wb · x) and decay (exp(decay × softplus(wa · x + dtBias))) of each
    token -> work, as bytes"""
    dim, heads, at = (int(w) for w in u32s(gates)[:3])
    tokens = int(u32s(step)[0])
    v, b, a = f32s(x).astype(np.float64), f32s(wb).astype(np.float64), f32s(wa).astype(np.float64)
    bias, dec, out = f32s(dt_bias).astype(np.float64), f32s(decay).astype(np.float64), f32s(work).copy()
    for token in range(tokens):
        row = v[token * dim: (token + 1) * dim]
        for h in range(heads):
            weights = slice((at + h) * dim, (at + h + 1) * dim)
            s = float(a[weights] @ row) + bias[at + h]
            softplus = s if s > 20.0 else math.log1p(math.exp(s))
            out[token * 2 * heads + h] = 1.0 / (1.0 + np.exp(-float(b[weights] @ row)))
            out[token * 2 * heads + heads + h] = np.exp(dec[at + h] * softplus)
    return out.tobytes()


def delta_conv(mixed, taps, rows, out, conv, step):
    """DELTA_CONV: each channel's causal convolution over the taps (the rows before the block where it reaches before),
    through SiLU, into q (the first keys), k (the next keys) and v (the rest), each block of its own -> out, as bytes"""
    n, count, at, keys, batch = (int(w) for w in u32s(conv)[:5])
    tokens = int(u32s(step)[0])
    m, w, r, o = f32s(mixed).astype(np.float64), f32s(taps).astype(np.float64), f32s(rows).astype(np.float64), f32s(out).copy()
    for token in range(tokens):
        first = token + 1 - count
        for c in range(n):
            total = sum(w[at + j * n + c] * (r[at + (count + first + j) * n + c] if first + j < 0 else m[(first + j) * n + c]) for j in range(count))
            value = total / (1.0 + np.exp(-total))
            if c < keys:
                o[token * keys + c] = value
            elif c < 2 * keys:
                o[(batch + token) * keys + c - keys] = value
            else:
                o[2 * batch * keys + token * (n - 2 * keys) + c - 2 * keys] = value
    return o.tobytes()


def delta_conv_state(mixed, rows, conv, step):
    """DELTA_CONV_STATE: the last taps of the convolution's input into the rows -> the rows, as bytes"""
    n, count, at = (int(w) for w in u32s(conv)[:3])
    tokens = int(u32s(step)[0])
    m, r = f32s(mixed).astype(np.float64), f32s(rows).copy()
    before = r.copy()
    for j in range(count):
        t = tokens + j - count
        r[at + j * n: at + (j + 1) * n] = before[at + (j + tokens) * n: at + (j + tokens + 1) * n] if t < 0 else m[t * n: (t + 1) * n]
    return r.tobytes()


def delta_net(conv, work, state, out, delta, step):
    """DELTA_NET: each value head's state (key_dim rows of value_dim, the CPU's, from at) through the block's tokens by the
    delta rule: delta = (v - Σ k[i] × (S[i] × decay)) × beta, S[i] = S[i] × decay + k[i] × delta, out = Σ q[i] × S[i]
    -> (the state, out), as bytes"""
    key_heads, value_heads, kd, vd, batch, at = (int(w) for w in u32s(delta)[:6])
    tokens = int(u32s(step)[0])
    c, g = f32s(conv).astype(np.float64), f32s(work).astype(np.float64)
    s, o = f32s(state).copy(), f32s(out).copy()
    keys, read = key_heads * kd, value_heads * vd
    for h in range(value_heads):
        key = h // (value_heads // key_heads)
        base = at + h * kd * vd
        S = s[base: base + kd * vd].astype(np.float64).reshape(kd, vd)
        for t in range(tokens):
            q = c[t * keys + key * kd: t * keys + (key + 1) * kd]
            k = c[(batch + t) * keys + key * kd: (batch + t) * keys + (key + 1) * kd]
            v = c[2 * batch * keys + t * read + h * vd: 2 * batch * keys + t * read + (h + 1) * vd]
            beta, decay = g[t * 2 * value_heads + h], g[t * 2 * value_heads + value_heads + h]
            d = (v - k @ (S * decay)) * beta
            S = S * decay + np.outer(k, d)
            o[t * read + h * vd: t * read + (h + 1) * vd] = q @ S
        s[base: base + kd * vd] = S.reshape(-1)
    return s.tobytes(), o.tobytes()


def swiglu(gate, up, size, step):
    """SWIGLU: each token's n values of gate, silu(gate) × up, in place -> gate, as bytes"""
    n, tokens = int(u32s(size)[0]), int(u32s(step)[0])
    g, u = f32s(gate).copy(), f32s(up).astype(np.float64)
    v = g[: tokens * n].astype(np.float64)
    g[: tokens * n] = v / (1.0 + np.exp(-v)) * u[: tokens * n]
    return g.tobytes()


def geglu(gate, up, size, step):
    """(T334.3) GEGLU: each token's n values of gate, gelu(gate) × up (the tanh approximation, its argument clamped, as
    gelu() has it), in place -> gate, as bytes"""
    n, tokens = int(u32s(size)[0]), int(u32s(step)[0])
    g, u = f32s(gate).copy(), f32s(up).astype(np.float64)
    v = g[: tokens * n].astype(np.float64)
    g[: tokens * n] = 0.5 * v * (1.0 + np.tanh(np.clip(0.7978845608028654 * (v + 0.044715 * v ** 3), -9.010913, 9.010913))) * u[: tokens * n]
    return g.tobytes()


def geglu_erf(gate, up, size, step):
    """(T344) GEGLU_ERF: each token's n values of gate, gelu_erf(gate) × up, in place -> gate, as bytes"""
    n, tokens = int(u32s(size)[0]), int(u32s(step)[0])
    g, u = f32s(gate).copy(), f32s(up).astype(np.float64)
    g[: tokens * n] = gelu_erf(g[: tokens * n].astype(np.float64)) * u[: tokens * n]
    return g.tobytes()


def head_gate(x, gate, size, step):
    """(T344) HEAD_GATE: each token's n values of x, a head of `head` values after another, times sigmoid of the head's
    value of the gate (n / head of them a token), in place -> x, as bytes"""
    n, head = (int(w) for w in u32s(size)[:2])
    tokens = int(u32s(step)[0])
    out, g = f32s(x).copy(), f32s(gate).astype(np.float64)
    heads = n // head
    widened = np.repeat(g[: tokens * heads], head)
    out[: tokens * n] = out[: tokens * n].astype(np.float64) / (1.0 + np.exp(-widened))
    return out.tobytes()


def output_gate(x, gate, size, step):
    """OUTPUT_GATE: each token's n values of x times sigmoid of the gate's, in place -> x, as bytes"""
    n, tokens = int(u32s(size)[0]), int(u32s(step)[0])
    out, g = f32s(x).copy(), f32s(gate).astype(np.float64)
    out[: tokens * n] = out[: tokens * n].astype(np.float64) / (1.0 + np.exp(-g[: tokens * n]))
    return out.tobytes()


# ---- T465.6.5: a ternary classifier's outlier channels (shaders/run.ts): taken out of the normed stream before it is
# quantized (TAKE_OUTLIERS), their columns of the table added to the logits after its matrix (TERNARY_COLUMNS)

def outliers_of(raw):
    """Outliers: the count, a piece's rows, the width, the channels"""
    words = u32s(raw)
    count = int(words[0])
    return count, int(words[1]), int(words[2]), [int(c) for c in words[4: 4 + count]]


def take_outliers(x, picked, outliers):
    """TAKE_OUTLIERS: each channel's value into picked, and 0 in its place -> (x, picked), as bytes"""
    count, _, _, channels = outliers_of(outliers)
    out, values = f32s(x).copy(), f32s(picked).copy()
    for k, channel in enumerate(channels):
        values[k] = out[channel]
        out[channel] = 0.0
    return out.tobytes(), values.tobytes()


def ternary_columns(table, scales, picked, dst, outliers):
    """TERNARY_COLUMNS: each row's logit plus the picked values times the row's ternary weights of the channels (code
    less one, times the row's scale of the channel's group of 128) -> dst, as bytes"""
    count, rows, n, channels = outliers_of(outliers)
    codes = np.frombuffer(bytes(table), dtype=np.uint8)
    s, values, out = f32s(scales).astype(np.float64), f32s(picked).astype(np.float64), f32s(dst).copy()
    for row in range(rows):
        total = 0.0
        for k, channel in enumerate(channels):
            code = (int(codes[row * n // 4 + channel // 4]) >> (2 * (channel % 4))) & 3
            total += values[k] * ((code - 1) * s[row * (n // 128) + channel // 128])
        out[row] += total
    return out.tobytes()


# ---- T465.6.5: a token's row of a table of llama.cpp's blocks (embedBlocks: the state's token's), by the converter's
# reader; and the rows of a prompt's int8 ids (EMBED_ROWS: a model on the GPU alone embeds its prompt's tokens itself;
# EMBED_ROWS_TERNARY and embedBlocks with rows are not answered: no ternary or blocks model on the GPU alone is run)

def block_row(table, row, n, packing):
    """a row of a table of blocks as float32: the converter's reader (convert/superblocks.py)"""
    _, size, read = SUPERBLOCKS[packing]
    per = n // 256 * size
    return read(bytes(table)[row * per: (row + 1) * per]).astype(np.float32)


def embed_blocks(table, state, n, first, rows, packing):
    """embedBlocks: the state's token's row of a table of blocks of a type -> the row, as bytes; None outside the piece"""
    row = int(u32s(state)[4]) - first
    if rows and not 0 <= row < rows:
        return None
    return block_row(table, row, n, packing).tobytes()


def embed_rows(table, scales, ids, n, first, rows, count):
    """EMBED_ROWS: each id's row of an int8 table into its row of x (a piece of rows from first; an id outside it writes
    nothing: its row of x stays) -> x's rows written, and which, as (bytes, a list of the tokens written)"""
    picks = u32s(ids)
    out, written = [], []
    for token in range(count):
        row = int(picks[token]) - first
        if rows and not 0 <= row < rows:
            continue
        values = np.frombuffer(bytes(table), dtype=np.int8)[row * n: (row + 1) * n].astype(np.float32)
        d = f32s(scales)[row * n // GROUP: (row + 1) * n // GROUP]
        out.append((values * np.repeat(d, GROUP)).astype(np.float32))
        written.append(token)
    return (np.concatenate(out) if out else np.zeros(0, dtype=np.float32)).tobytes(), written


def rope(q, k, v, keys, values, angles, shape, step):
    """ROPE (a prompt's block): each token's q turned in place (the first `turned` of each head, in pairs, by the block's
    row of angles of the token), its k turned and v as it is into the cache at the step's position and the token, as
    float16 pairs -> (q, the keys, the values), as bytes"""
    heads, kv_heads, size, turned = (int(w) for w in u32s(shape)[:4])
    tokens, pos = (int(w) for w in u32s(step)[:2])
    table = f32s(angles).astype(np.float64)
    qs, ks, vs = f32s(q).copy(), f32s(k).astype(np.float64), f32s(v)
    cache_k, cache_v = np.frombuffer(bytes(keys), dtype=np.float16).copy(), np.frombuffer(bytes(values), dtype=np.float16).copy()
    half, kv_dim = size // 2, kv_heads * size
    for token in range(tokens):
        cos, sin = table[token * size: token * size + half], table[token * size + half: (token + 1) * size]
        for h in range(heads):
            at = token * heads * size + h * size
            for i in range(0, turned, 2):
                v0, v1 = float(qs[at + i]), float(qs[at + i + 1])
                qs[at + i], qs[at + i + 1] = v0 * cos[i // 2] - v1 * sin[i // 2], v0 * sin[i // 2] + v1 * cos[i // 2]
        key = ks[token * kv_dim: (token + 1) * kv_dim].copy()
        for at in range(0, kv_dim, 2):
            if at % size < turned:
                c, s = cos[(at % size) // 2], sin[(at % size) // 2]
                key[at], key[at + 1] = key[at] * c - key[at + 1] * s, key[at] * s + key[at + 1] * c
        row = (pos + token) * kv_dim
        cache_k[row: row + kv_dim] = key.astype(np.float16)
        cache_v[row: row + kv_dim] = vs[token * kv_dim: (token + 1) * kv_dim].astype(np.float16)
    return qs.tobytes(), cache_k.tobytes(), cache_v.tobytes()


# ---- T874.1.2: Next-gen architecture WGSL shader NumPy references (Sparse MoE, Ergo, Sparse Attention, Gated Residuals)

def moe_router_topk(x, router, params):
    """MOE_ROUTER_TOPK: softmax routing + deterministic Top-K selection -> (topk_idx u32, topk_weight f32) as bytes"""
    words = u32s(params)
    dim, experts, top_k, norm_topk, layer_offset, x_stride, tokens = (int(w) for w in words[:7])
    xv = f32s(x).astype(np.float64)
    rv = f32s(router).astype(np.float64)
    idx_out = np.zeros(tokens * top_k, dtype=np.uint32)
    w_out = np.zeros(tokens * top_k, dtype=np.float32)
    for t in range(tokens):
        x_row = xv[t * x_stride: t * x_stride + dim]
        logits = np.array([float(rv[layer_offset + e * dim: layer_offset + (e + 1) * dim] @ x_row) for e in range(experts)], dtype=np.float64)
        shifted = logits - logits.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        work = probs.copy()
        w_sum = 0.0
        for k in range(top_k):
            best = int(np.argmax(work))
            idx_out[t * top_k + k] = best
            w_out[t * top_k + k] = probs[best]
            w_sum += probs[best]
            work[best] = -np.inf
        if norm_topk and w_sum > 0.0:
            w_out[t * top_k: (t + 1) * top_k] = (w_out[t * top_k: (t + 1) * top_k].astype(np.float64) / w_sum).astype(np.float32)
    return idx_out.tobytes(), w_out.tobytes()


def ergo_moe_router_topk(x, router, bias, params):
    """ERGO_MOE_ROUTER_TOPK: sigmoid routing + selection-only bias + norm_topk + scaling_factor -> (idx, weight) as bytes"""
    words = u32s(params)
    dim, experts, top_k, norm_topk, layer_offset, x_stride, tokens, has_bias = (int(w) for w in words[:8])
    scaling_factor = float(f32s(params)[8])
    xv = f32s(x).astype(np.float64)
    rv = f32s(router).astype(np.float64)
    bv = f32s(bias).astype(np.float64) if has_bias else np.zeros(experts, dtype=np.float64)
    idx_out = np.zeros(tokens * top_k, dtype=np.uint32)
    w_out = np.zeros(tokens * top_k, dtype=np.float32)
    for t in range(tokens):
        x_row = xv[t * x_stride: t * x_stride + dim]
        logits = np.array([float(rv[layer_offset + e * dim: layer_offset + (e + 1) * dim] @ x_row) for e in range(experts)], dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        sel = probs + (bv[:experts] if has_bias else 0.0)
        w_sum = 0.0
        for k in range(top_k):
            best = int(np.argmax(sel))
            idx_out[t * top_k + k] = best
            w_out[t * top_k + k] = probs[best]
            w_sum += probs[best]
            sel[best] = -np.inf
        scale = (1.0 / w_sum if norm_topk and w_sum > 0.0 else 1.0) * scaling_factor
        w_out[t * top_k: (t + 1) * top_k] = (w_out[t * top_k: (t + 1) * top_k].astype(np.float64) * scale).astype(np.float32)
    return idx_out.tobytes(), w_out.tobytes()


def sparse_block_indexer(q_index, k_blocks, params):
    """SPARSE_BLOCK_INDEXER: 4-token block Indexer scores averaged across index_heads -> block_scores f32 as bytes"""
    num_blocks, index_heads, index_dim, _ = (int(w) for w in u32s(params)[:4])
    q = f32s(q_index).astype(np.float64).reshape(index_heads, index_dim)
    k = f32s(k_blocks).astype(np.float64).reshape(num_blocks, index_dim)
    scale = 1.0 / math.sqrt(index_dim)
    scores = ((k @ q.T) * scale).mean(axis=1)
    return scores.astype(np.float32).tobytes()


def sparse_flash_attn(q, k, v, selected, params):
    """SPARSE_FLASH_ATTN: causal GQA attention over selected blocks -> out f32 [n_heads * head_size] as bytes"""
    n_heads, n_kv_heads, head_size, seq_len, pos, block_size, num_selected = (int(w) for w in u32s(params)[:7])
    qv = f32s(q).astype(np.float64).reshape(n_heads, head_size)
    kv = f32s(k).astype(np.float64).reshape(n_kv_heads, seq_len, head_size)
    vv = f32s(v).astype(np.float64).reshape(n_kv_heads, seq_len, head_size)
    sel = u32s(selected)[:num_selected]
    limit = pos + 1
    toks = [t for b in sel for t in range(int(b) * block_size, min((int(b) + 1) * block_size, limit))]
    out = np.zeros((n_heads, head_size), dtype=np.float64)
    if toks:
        kv_mul = n_heads // n_kv_heads
        scale = 1.0 / math.sqrt(head_size)
        for h in range(n_heads):
            kvh = h // kv_mul
            scores = (kv[kvh, toks] @ qv[h]) * scale
            weights = np.exp(scores - scores.max())
            out[h] = (weights @ vv[kvh, toks]) / weights.sum()
    return out.astype(np.float32).tobytes()


def gated_residual_mix(streams_in, sublayer_out, beta, mix, params):
    """GATED_RESIDUAL_MIX: multi-stream residual mixing + gated sublayer add -> streams_out f32 as bytes"""
    dim, streams = (int(w) for w in u32s(params)[:2])
    s_in = f32s(streams_in).astype(np.float64).reshape(streams, dim)
    sub = f32s(sublayer_out).astype(np.float64)[:dim]
    b = f32s(beta).astype(np.float64)[:streams]
    m = f32s(mix).astype(np.float64).reshape(streams, streams)
    out = m @ s_in + b[:, None] * sub[None, :]
    return out.astype(np.float32).tobytes()


def ergo_per_dim_residual(residual, sublayer, norm_out, gate, params):
    """ERGO_PER_DIM_RESIDUAL: post-sublayer RMSNorm + per-dim learned gate residual add -> residual f32 as bytes"""
    dim, use_sigmoid = int(u32s(params)[0]), int(u32s(params)[1])
    eps = float(f32s(params)[2])
    res = f32s(residual).astype(np.float64)[:dim]
    sub = f32s(sublayer).astype(np.float64)[:dim]
    nw = f32s(norm_out).astype(np.float64)[:dim]
    gw = f32s(gate).astype(np.float64)[:dim]
    inv = 1.0 / math.sqrt(float(np.mean(sub * sub)) + eps)
    y_norm = sub * inv * nw
    g = 1.0 / (1.0 + np.exp(-np.clip(gw, -60.0, 60.0))) if use_sigmoid else gw
    return (res + g * y_norm).astype(np.float32).tobytes()


def mxfp4_matvec(blocks, scales, x, y, params):
    """(T877.1) MXFP4_MATVEC: OCP FP4 E2M1 + E8M0 decode row-vector multiply -> y f32 as bytes"""
    from convert.mxfp4 import dequantize_mxfp4_split
    rows, cols, _, add_residual = (int(w) for w in u32s(params)[:4])
    b_u8 = np.frombuffer(bytes(blocks), dtype=np.uint8)[: rows * (cols // 2)].reshape(rows, cols // 2)
    s_u8 = np.frombuffer(bytes(scales), dtype=np.uint8)[: rows * (cols // 32)].reshape(rows, cols // 32)
    w = dequantize_mxfp4_split(b_u8, s_u8).astype(np.float64)
    xv = f32s(x).astype(np.float64)[:cols]
    out = w @ xv
    if add_residual:
        out = f32s(y).astype(np.float64)[:rows] + out
    return out.astype(np.float32).tobytes()


def mxfp4_matmul(blocks, scales, x, y, params):
    """(T877.2) MXFP4_MATMUL: OCP FP4 E2M1 + E8M0 batched prefill matmul -> y f32 [tokens, rows] as bytes"""
    from convert.mxfp4 import dequantize_mxfp4_split
    rows, cols, tokens, add_residual = (int(w) for w in u32s(params)[:4])
    b_u8 = np.frombuffer(bytes(blocks), dtype=np.uint8)[: rows * (cols // 2)].reshape(rows, cols // 2)
    s_u8 = np.frombuffer(bytes(scales), dtype=np.uint8)[: rows * (cols // 32)].reshape(rows, cols // 32)
    w = dequantize_mxfp4_split(b_u8, s_u8).astype(np.float64)
    xv = f32s(x).astype(np.float64)[: tokens * cols].reshape(tokens, cols)
    out = xv @ w.T
    if add_residual:
        out = f32s(y).astype(np.float64)[: tokens * rows].reshape(tokens, rows) + out
    return out.reshape(-1).astype(np.float32).tobytes()


def vit_patch_embed(patches, weight, bias, pos_embed, params):
    """(T884.3.1) VIT_PATCH_EMBED: patch projection + bias + optional pos_embed add -> [num_patches, embed_dim] f32 bytes"""
    num_patches, patch_dim, embed_dim, has_pos = (int(w) for w in u32s(params)[:4])
    p = f32s(patches).astype(np.float64)[: num_patches * patch_dim].reshape(num_patches, patch_dim)
    w = f32s(weight).astype(np.float64)[: embed_dim * patch_dim].reshape(embed_dim, patch_dim)
    b = f32s(bias).astype(np.float64)[:embed_dim]
    out = p @ w.T + b
    if has_pos:
        out = out + f32s(pos_embed).astype(np.float64)[: num_patches * embed_dim].reshape(num_patches, embed_dim)
    return out.reshape(-1).astype(np.float32).tobytes()


def vit_attn(q, k, v, params):
    """(T884.3.1) VIT_ATTN: bidirectional multi-head scaled dot-product attention -> [n_heads, num_patches, head_dim] f32 bytes"""
    num_patches, n_heads, head_dim = (int(w) for w in u32s(params)[:3])
    qf = f32s(q).astype(np.float64)[: n_heads * num_patches * head_dim].reshape(n_heads, num_patches, head_dim)
    kf = f32s(k).astype(np.float64)[: n_heads * num_patches * head_dim].reshape(n_heads, num_patches, head_dim)
    vf = f32s(v).astype(np.float64)[: n_heads * num_patches * head_dim].reshape(n_heads, num_patches, head_dim)
    scores = np.matmul(qf, kf.transpose(0, 2, 1)) / math.sqrt(head_dim)
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    out = np.matmul(weights, vf)
    return out.reshape(-1).astype(np.float32).tobytes()
