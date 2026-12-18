// Kernel quantization, superblock, activation, and f16 smoke checks split from tests/smoke.ts (T741).
export const KERNELS_SMOKE_PY = `
# T89: the converter's quantize() on the kernels gives the very bytes of NumPy's, for a whole conversion too
quantize_rows = llm.kernel_quantizer("simdkernel.so")
values = (np.random.default_rng(7).standard_normal((96, 256)) * 0.1).astype(np.float32)
values[0, :32] = 0.0
values[3, 9] = 5.0
ours, theirs = quantize_rows(values), llama2_convert.quantize(values)
assert np.array_equal(ours[0].reshape(-1), theirs[0].reshape(-1)) and np.array_equal(ours[1], theirs[1]), "quantize_x is not quantize()"
for tensors_of, config_of, arch in ((tensors, gpt2_config, "gpt2"), (neox_tensors, neox_config, "neox")):
    header = llama2_convert.checkpoint_header(llama2_convert.normalize(config_of), llama2_convert.Arrays(tensors_of), positions)
    numpy_int8, kernel_int8 = (bytearray(llama2_convert.checkpoint_size(header, "int8", {"arch": arch})) for _ in range(2))
    llama2_convert.convert_weights(llama2_convert.Arrays(tensors_of), config_of, "int8", positions, numpy_int8)
    llama2_convert.convert_weights(llama2_convert.Arrays(tensors_of), config_of, "int8", positions, kernel_int8, quantize_rows=quantize_rows)
    assert numpy_int8 == kernel_int8, f"the kernels' quantizer changed the int8 {arch} checkpoint"
# T123: bfloat16 widened on the kernels is NumPy's widening to the bit, every 16-bit pattern (NaNs, infinities,
# subnormals, both zeros), in a length that leaves a tail after the groups of 8
# (T359: the readers of every stored type that has a kernel come from one call, by the type's name)
kernel_readers = llama2_convert.kernel_readers("simdkernel.so")
assert set(kernel_readers) == {name for name, source in llama2_convert.SOURCES.items() if source.kernel} == {"BF16", "Q8_0", "PQ2_0", "PTQ1_0"}, \
    f"the kernels read {sorted(kernel_readers)}, which are not the stored types that name a kernel"
# and whatever type it is, its kernel reads what NumPy's reader reads, to the bit: every byte value in every place of a
# block (the values no file holds too), in numbers of blocks that leave a tail, and a block cut short is refused
for name, source in llama2_convert.SOURCES.items():
    if source.kernel:
        blocks = np.random.default_rng(source.ggml).integers(0, 256, (1024 + 3, source.size), dtype=np.uint8)
        for place in range(source.size):
            blocks[:256, place] = (np.arange(256) + 7 * place) % 256
        for count in (0, 1, 3, 1024 + 3):
            raw = blocks[:count].tobytes()
            widened, expected = kernel_readers[name](raw), source.read(raw)
            assert widened.dtype == expected.dtype == np.float32 and widened.shape == expected.shape == (count * source.values,), f"{name}: the kernel's shape"
            assert np.array_equal(widened.view(np.uint32), expected.view(np.uint32)), f"{source.kernel} is not NumPy's reader of {name} ({count} blocks)"
        if source.size > 1:
            try:
                kernel_readers[name](bytes(source.size + 1))
                raise AssertionError(f"{name}: a block cut short was read")
            except ValueError:
                pass
# T362: the ten readers of llama.cpp's K- and i-quantized types are NumPy's alone (no kernel), and NumPy's integers are
# 32 bits here: of blocks that are the same bytes everywhere they read what a 64-bit NumPy reads (the fixture, which
# pytest holds to a reference of one weight at a time), and a GGUF says each by its number
import json, superblock_cases
from convert.superblocks import SUPERBLOCKS
with open("superblocks.json") as f:
    # (T505.1: "widened", the eight that are read and never kept, blocks of 256 and of 32. T286.1: "signs", Q1_0's)
    read_natively, widened_natively = (lambda fixture: (fixture["read"], {**fixture["widened"], **fixture["signs"], **fixture.get("mxfp4", {}), **fixture.get("extended", {})}))(json.load(f))
assert set(read_natively) == set(SUPERBLOCKS) and all(read_natively[k] == widened_natively[k] for k in set(read_natively) & set(widened_natively)), \
    f"the fixture has {sorted(read_natively)}, the readers are {sorted(SUPERBLOCKS)}"
# (every type of ggml's that has no kernel to read it: F32 and F16 are NumPy's own, BF16 and Q8_0 have kernels; T283: and a
# safetensors' U8, which is no ggml type, NumPy's own too)
assert set(read_natively) | set(widened_natively) == {name for name, source in llama2_convert.SOURCES.items() if not source.kernel and source.ggml is not None} - {"F32", "F16"}, \
    f"the fixture has {sorted(widened_natively)} besides, the readers are {sorted(llama2_convert.SOURCES)}"
for name, natively in {**read_natively, **widened_natively}.items():
    source = llama2_convert.SOURCES[name]
    assert source.kernel is None and llama2_convert.GGUF_TENSORS[source.ggml] == name
    with np.errstate(invalid="ignore"):
        read_here = source.read(superblock_cases.blocks(name, source.size))
    assert read_here.shape == (superblock_cases.BLOCKS * source.values,) and superblock_cases.digest(read_here) == natively, \
        f"{name}: Pyodide's NumPy reads other values than a 64-bit NumPy's"
# T505.2: a Llama 3's rope_freqs table read back into its rope_scaling here too (a line fitted by NumPy's least squares,
# and whole numbers made of what it gives): a Llama 3.1 8B's and a Llama 3.2 1B's, as their real GGUFs have them
from convert.gguf import llama3_scaling
for width, factor in ((128, 8.0), (64, 32.0)):
    said = {"rope_type": "llama3", "factor": factor, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}
    table = (llm.rope_frequencies(width, 500000.0) / llm.rope_frequencies(width, 500000.0, said)).astype(np.float32)
    found = llama3_scaling(table, {"hidden_size": 4 * width, "num_attention_heads": 4, "rope_theta": 500000.0})
    assert found == said and type(found["original_max_position_embeddings"]) is int, f"a rope_freqs table read back as {found}"
widen = kernel_readers["BF16"]
patterns = np.arange(65536 + 5, dtype=np.uint32).astype(np.uint16).tobytes()
assert np.array_equal(widen(patterns).view(np.uint32), llama2_convert.bfloat16(patterns).view(np.uint32)), "widen_bf16 is not bfloat16()"
# T162: swiglu and gelu four at a time (vexp) are their scalar tails (fexp) to the bit, over both sides of exp's clamps
# (-87 and 88), large and small numbers, zeros and infinities: each value alone (n = 1) takes the tail
simd = llm.load_kernels("simdkernel.so")
edges = np.array([0.0, -0.0, 1e-30, -1e-30, 43.4, 43.6, 44.0, -43.6, -44.0, 86.9, 87.0, 87.1, 88.0, 88.1, 89.0, 200.0,
                  -86.9, -87.0, -87.1, -88.0, -88.1, -89.0, -200.0, 3e38, -3e38, np.inf, -np.inf], dtype=np.float32)
inputs = np.concatenate([edges, np.linspace(-120, 120, 4001, dtype=np.float32),
                         (rng.standard_normal(4000) * 4).astype(np.float32)])
inputs = inputs[:inputs.size & ~3]
others = rng.standard_normal(inputs.size).astype(np.float32)
# (T261: and geglu, a Gemma 3's gate, which is gelu's numbers times the other input: gelu with a bias of -0, which
# changes no value, then the product in float32, to the bit; and NumPy's gelu() times it, within float32's last digits)
for name, first, other in (("swiglu", inputs, others), ("gelu", others, inputs), ("geglu", inputs, others)):
    four, single = np.empty_like(inputs), np.empty_like(inputs)
    simd[name](four.ctypes.data, first.ctypes.data, other.ctypes.data, inputs.size)
    for j in range(inputs.size):
        simd[name](single[j:].ctypes.data, first[j:].ctypes.data, other[j:].ctypes.data, 1)
    assert np.array_equal(four.view(np.uint32), single.view(np.uint32)), f"{name} four at a time is not {name} one at a time"
gated, plain, zeros = np.empty_like(inputs), np.empty_like(inputs), np.full_like(inputs, -0.0)
simd["geglu"](gated.ctypes.data, inputs.ctypes.data, others.ctypes.data, inputs.size)
simd["gelu"](plain.ctypes.data, inputs.ctypes.data, zeros.ctypes.data, inputs.size)
with np.errstate(over="ignore", invalid="ignore"):
    assert np.array_equal(gated.view(np.uint32), (plain * others).view(np.uint32)), "geglu is not gelu times the other input"
    finite = np.isfinite(inputs) & (np.abs(inputs) < 1e6)
    assert np.allclose(gated[finite], (llm.gelu(inputs[finite].astype(np.float64)) * others[finite]), rtol=1e-5, atol=1e-6), "geglu is not NumPy's gelu() times the other input"
# T342: and geglu_erf, a Spark-X2.5's gate, the exact GELU: four at a time is one at a time to the bit (the loop above's
# check, over the same values), NumPy's gelu_erf() of the same steps times the other input within float32's last digits
# (their exps are not the same: the kernels' and NumPy's), and erf itself within 5e-7 times the other input
exact_gated, exact_single = np.empty_like(inputs), np.empty_like(inputs)
simd["geglu_erf"](exact_gated.ctypes.data, inputs.ctypes.data, others.ctypes.data, inputs.size)
for j in range(inputs.size):
    simd["geglu_erf"](exact_single[j:].ctypes.data, inputs[j:].ctypes.data, others[j:].ctypes.data, 1)
assert np.array_equal(exact_gated.view(np.uint32), exact_single.view(np.uint32)), "geglu_erf four at a time is not geglu_erf one at a time"
with np.errstate(over="ignore", invalid="ignore"):
    exact_finite = np.isfinite(inputs) & (np.abs(inputs) < 1e6)
    assert np.allclose(exact_gated[exact_finite], llm.gelu_erf(inputs[exact_finite]) * others[exact_finite], rtol=2e-6, atol=1e-7), \
        "geglu_erf is not NumPy's gelu_erf() times the other input"
    erf_said = np.array([0.5 * float(v) * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in inputs[exact_finite]])
    assert np.all(np.abs(exact_gated[exact_finite] - erf_said * others[exact_finite]) <= 5e-7 * np.maximum(np.abs(others[exact_finite]), 1) * np.maximum(1, np.abs(inputs[exact_finite]) / 4)), \
        "geglu_erf is not the exact GELU times the other input"
    assert np.array_equal(np.signbit(exact_gated[inputs == 0]), np.signbit(inputs[inputs == 0] * others[inputs == 0])), "geglu_erf's zeros"
# T283: and reglu2, a BitNet's gate, the square of a ReLU times the other input: four at a time is one at a time, and
# NumPy's relu2() times it (the same max and the same two products in float32), to the bit
from engine.layers import relu2 as numpy_relu2
squared, squared_single = np.empty_like(inputs), np.empty_like(inputs)
simd["reglu2"](squared.ctypes.data, inputs.ctypes.data, others.ctypes.data, inputs.size)
for j in range(inputs.size):
    simd["reglu2"](squared_single[j:].ctypes.data, inputs[j:].ctypes.data, others[j:].ctypes.data, 1)
assert np.array_equal(squared.view(np.uint32), squared_single.view(np.uint32)), "reglu2 four at a time is not reglu2 one at a time"
squared_finite = np.isfinite(inputs) & (np.abs(inputs) < 1e18)
with np.errstate(over="ignore", invalid="ignore"):
    squared_said = numpy_relu2(inputs[squared_finite]) * others[squared_finite]
assert np.array_equal(np.isnan(squared[squared_finite]), np.isnan(squared_said)) and \
    np.array_equal(squared[squared_finite][~np.isnan(squared[squared_finite])].view(np.uint32), squared_said[~np.isnan(squared[squared_finite])].view(np.uint32)), \
    "reglu2 is not NumPy's relu2() times the other input"
assert (squared[inputs < 0] == 0).all() and np.array_equal(squared[(inputs > 0) & (inputs < 1e3)], (inputs * inputs * others)[(inputs > 0) & (inputs < 1e3)]), \
    "reglu2 is not the square of a ReLU times the other input"
# T237: the rotated basis's kernels are NumPy's rotate() and unrotate() to the bit: every block from 1 to 4096, one to
# five blocks of it (lengths that are no multiple of four too, for blocks of 1 and 2), large and small numbers and
# both zeros, into another place and in place, and nothing written past n
# (in a function, with random numbers of its own: the test's values, blocks and draws further down stay what they were)
def rotated_kernels():
    rng = np.random.default_rng(237)
    for block in (2 ** e for e in range(13)):
        for blocks in (1, 2, 3, 5) + ((7, 9) if block < 4 else ()):
            n = blocks * block
            values = (rng.standard_normal(n) * 10.0 ** rng.integers(-20, 20, n)).astype(np.float32)
            values[:: 7] = 0.0
            values[3:: 11] = -0.0
            signs = rng.choice([-1.0, 1.0], n).astype(np.float32)
            scaled = (signs * np.float32(1.0 / np.sqrt(block))).astype(np.float32)
            for name, want in (("rotate", llm.rotate(values, signs, block)), ("unrotate", llm.unrotate(values, signs, block))):
                out = np.full(n + 3, np.nan, dtype=np.float32)
                simd[name](out.ctypes.data, values.ctypes.data, scaled.ctypes.data, n, block)
                assert np.array_equal(out[:n].view(np.uint32), want.view(np.uint32)), f"{name} is not NumPy's (block {block}, {n} values)"
                assert np.isnan(out[n:]).all(), f"{name} wrote past n {n} (block {block})"
                there = values.copy()
                simd[name](there.ctypes.data, there.ctypes.data, scaled.ctypes.data, n, block)
                assert np.array_equal(there.view(np.uint32), want.view(np.uint32)), f"{name} in place is not NumPy's (block {block}, {n} values)"
rotated_kernels()
# T648.3: Firefox Translations' int8 affine on the kernel (affine_q8) is engine/translation.py's NumPy one to the bit:
# the models' widths (384, 512, 1536, 2048) and those with a rest of 1 to 3 (the tails of 16 and of 1), 520 and 521
# (where NumPy's sums go from float32 to float64), one and several rows of x; the activations past ±127 / alpha (kept
# to ±127), at the halves (rounded to the even), infinities, both zeros; the largest sum there is (q = 254 against
# 127s, and against −128s, which intgemm does not write and the int32 sums hold all the same); nothing written past out
def translation_affines():
    from types import SimpleNamespace
    from engine.translation import Affine, KernelAffine
    rng = np.random.default_rng(6483)
    for k in (384, 385, 386, 387, 512, 513, 520, 521, 1536, 1539, 2048, 2051, 1, 2, 15, 17, 31, 33):
        n = 7
        rows = rng.integers(-127, 128, (n, k)).astype(np.int8)
        rows[0], rows[1], rows[2] = 127, -128, -127
        weight = SimpleNamespace(values=rows, quant_mult=np.float32(rng.uniform(20, 120)))
        bias = (rng.standard_normal(n) * 3).astype(np.float32)
        alpha = np.float32(rng.choice([4.0, 2.5, 17.3125]))
        x = (rng.standard_normal((5, k)) * 127 / alpha * rng.uniform(0.2, 2.0)).astype(np.float32)
        x[0] = 1e6
        x[1] = -np.float32(1e6) if k % 2 else np.inf
        halves = (np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5, 127.5, -126.5, -127.5, 0.0, -0.0, -np.inf, 3e38], np.float32) / alpha).astype(np.float32)
        x[2, :min(k, halves.size)] = halves[:k]
        x[3] = (rng.integers(-400, 400, k) / 2 / alpha).astype(np.float32)  # a half everywhere, many past ±127
        for m in (1, 2, 5):
            for b in (bias, None):
                want = Affine(weight, alpha, b)(x[:m])
                on = KernelAffine(weight, alpha, b, simd["affine_q8"])
                out = np.full((m * on.n + 3,), np.nan, np.float32)
                xq = np.empty(m * k, np.int8)
                xs = np.ascontiguousarray(x[:m])
                simd["affine_q8"](out.ctypes.data, xs.ctypes.data, xq.ctypes.data, m, k, on.rows.ctypes.data, n, on.alpha,
                                  on.shifts.ctypes.data, on.unquant, on.bias.ctypes.data)
                assert np.array_equal(out[:m * n].view(np.uint32), want.reshape(-1).view(np.uint32)), f"affine_q8 is not Affine (k {k}, {m} rows)"
                assert np.isnan(out[m * n:]).all(), f"affine_q8 wrote past out (k {k})"
                assert np.array_equal(on(x[:m]).view(np.uint32), want.view(np.uint32)), f"KernelAffine is not Affine (k {k}, {m} rows)"
translation_affines()
# (and the Python side keeps to the int32 sums: 254 * 128 * k is below 2**31 up to k 66,052, and a wider affine is refused)
from types import SimpleNamespace as _Weight
from engine.translation import KernelAffine
for _k, _refused in ((66052, False), (66053, True)):
    try:
        KernelAffine(_Weight(values=np.zeros((1, _k), np.int8), quant_mult=np.float32(50)), np.float32(2), None, simd["affine_q8"])
        assert not _refused, f"an affine of {_k} inputs was not refused"
    except ValueError:
        assert _refused, f"an affine of {_k} inputs was refused"
# T136: GGUF's Q8_0 widened on the kernels is NumPy's q8_0() to the bit: every float16 scale (NaNs, infinities,
# subnormals, both zeros) once, with every int8 (-128 and 127 included) across the blocks, in odd numbers of blocks
q8_0 = kernel_readers["Q8_0"]
rng = np.random.default_rng(11)
blocks = np.empty((65536 + 3, 34), dtype=np.uint8)
blocks[:, :2] = np.arange(65536 + 3, dtype=np.uint32).astype(np.uint16).view(np.uint8).reshape(-1, 2)
blocks[:, 2:] = rng.integers(0, 256, (65536 + 3, 32), dtype=np.uint8)
blocks[:256, 2:] = (np.arange(256 * 32) % 256).astype(np.uint8).reshape(256, 32)
for count in (0, 1, 3, 65536 + 3):
    raw = blocks[:count].tobytes()
    assert np.array_equal(q8_0(raw).view(np.uint32), llama2_convert.q8_0(raw).view(np.uint32)), f"widen_q8_0 is not q8_0() ({count} blocks)"
# and a whole conversion of Q8_0 tensors (Stream, fed in odd pieces) writes the same bytes with it as without
q8_tensors, q8_config = qwen3_model(64, 4, 2, 16)
q8_header, q8_file = {}, bytearray()
for name, tensor in q8_tensors.items():
    if tensor.ndim == 2:
        count = tensor.size // 32
        data = np.empty((count, 34), dtype=np.uint8)
        data[:, :2] = (np.abs(rng.standard_normal(count)) * 0.01).astype(np.float16).view(np.uint8).reshape(-1, 2)
        data[:, 2:] = rng.integers(0, 256, (count, 32), dtype=np.uint8)
        data, kind = data.tobytes(), "Q8_0"
    else:
        data, kind = tensor.tobytes(), "F32"
    q8_header[name] = {"dtype": kind, "shape": list(tensor.shape), "data_offsets": [len(q8_file), len(q8_file) + len(data)]}
    q8_file += data
for dtype in ("int8", "float32"):
    outs = []
    for widener in (None, q8_0):
        stream = llama2_convert.Stream(q8_header, 0, q8_config, dtype, 24, readers=widener and {"Q8_0": widener})
        for at in range(0, len(q8_file), 1000):
            stream.feed(bytes(q8_file[at:at + 1000]))
        stream.finish()
        outs.append(bytes(stream.out))
    assert outs[0] == outs[1], f"widen_q8_0 changed the {dtype} checkpoint"
# T273: the two ternary types widened on the kernels are NumPy's pq2_0() and ptq1_0() to the bit: every float16 scale
# once, every byte in every place of a block (the code 3 of PQ2_0 and the bytes past 242 of PTQ1_0, which no file
# holds, included), in odd numbers of blocks
ternary_readers = kernel_readers
for kind, size, numpy_reader in (("PQ2_0", 34, llama2_convert.pq2_0), ("PTQ1_0", 28, llama2_convert.ptq1_0)):
    scale_at = 0 if kind == "PQ2_0" else 26
    data_at = [at for at in range(size) if not scale_at <= at < scale_at + 2]
    blocks = np.empty((65536 + 3, size), dtype=np.uint8)
    blocks[:, data_at] = rng.integers(0, 256, (65536 + 3, size - 2), dtype=np.uint8)
    for place, at in enumerate(data_at):
        blocks[:256, at] = (np.arange(256) + 7 * place) % 256
    blocks[:, scale_at:scale_at + 2] = np.arange(65536 + 3, dtype=np.uint32).astype(np.uint16).view(np.uint8).reshape(-1, 2)
    for count in (0, 1, 3, 65536 + 3):
        raw = blocks[:count].tobytes()
        widened, expected = ternary_readers[kind](raw), numpy_reader(raw)
        assert widened.dtype == expected.dtype and widened.shape == expected.shape, f"{kind}: the kernel's shape"
        assert np.array_equal(widened.view(np.uint32), expected.view(np.uint32)), f"widen_{kind.lower()} is not NumPy's ({count} blocks)"
    try:
        ternary_readers[kind](bytes(size + 1))
        raise AssertionError(f"{kind}: a block cut short was read")
    except ValueError:
        pass
# and a whole conversion of ternary tensors (Stream, fed in odd pieces) writes the same bytes with them as without
t3_tensors, t3_config = qwen3_model(128, 2, 2, 64, hidden=256)
for kind, size in (("PQ2_0", 34), ("PTQ1_0", 28)):
    t3_header, t3_file = {}, bytearray()
    for name, tensor in t3_tensors.items():
        if tensor.ndim == 2:
            count = tensor.size // 128
            data = np.empty((count, size), dtype=np.uint8)
            scale = (0.01 + np.abs(rng.standard_normal(count)) * 0.01).astype(np.float16).view(np.uint8).reshape(-1, 2)
            if kind == "PQ2_0":
                codes = rng.integers(0, 3, (count, 32, 4), dtype=np.uint8)  # (no code 3: a ternary file has none)
                data[:, :2], data[:, 2:] = scale, codes[..., 0] | codes[..., 1] << 2 | codes[..., 2] << 4 | codes[..., 3] << 6
            else:
                data[:, 26:], data[:, :26] = scale, rng.integers(0, 243, (count, 26), dtype=np.uint8)
            data = data.tobytes()
        else:
            data, kind_of = tensor.tobytes(), "F32"
        t3_header[name] = {"dtype": kind if tensor.ndim == 2 else "F32", "shape": list(tensor.shape),
                           "data_offsets": [len(t3_file), len(t3_file) + len(data)]}
        t3_file += data
    for dtype in ("ternary", "int8", "float32"):
        outs = []
        for readers in (None, ternary_readers):
            stream = llama2_convert.Stream(t3_header, 0, t3_config, dtype, 24, readers=readers)
            for at in range(0, len(t3_file), 1000):
                stream.feed(bytes(t3_file[at:at + 1000]))
            stream.finish()
            outs.append(bytes(stream.out))
        assert outs[0] == outs[1] and len(outs[0]) > 100000, f"the kernels' {kind} changed the {dtype} checkpoint"
# T98: the six bits too: quantize6_x is quantize6() and pack6() to the byte (a group of zeros, ties that round to
# even, the largest value, and a whole conversion)
ties = values.copy()
ties[5, :32] = np.arange(32, dtype=np.float32) - 15.5  # halves: with the largest 31 the scale is 1, and they all tie
ties[5, 31] = 31.0
assert np.array_equal(np.rint(ties[5, :31]), np.rint(ties[5, :31] / 1.0)) and np.any(np.rint(ties[5, :31]) % 2 == 0)
packed, scales = quantize_rows(values, "int6")
sixes, quarter = llm.quantize6(values)
assert np.array_equal(packed.reshape(-1), llm.pack6(sixes).reshape(-1)) and np.array_equal(scales, quarter), "quantize6_x is not quantize6()"
packed, scales = quantize_rows(ties, "int6")
sixes, quarter = llm.quantize6(ties)
assert np.array_equal(packed.reshape(-1), llm.pack6(sixes).reshape(-1)) and np.array_equal(scales, quarter), "quantize6_x rounds otherwise"
for tensors_of, config_of, arch in ((tensors, gpt2_config, "gpt2"), (neox_tensors, neox_config, "neox")):
    header = llama2_convert.checkpoint_header(llama2_convert.normalize(config_of), llama2_convert.Arrays(tensors_of), positions)
    numpy_six, kernel_six = (bytearray(llama2_convert.checkpoint_size(header, "int6", {"arch": arch})) for _ in range(2))
    llama2_convert.convert_weights(llama2_convert.Arrays(tensors_of), config_of, "int6", positions, numpy_six)
    llama2_convert.convert_weights(llama2_convert.Arrays(tensors_of), config_of, "int6", positions, kernel_six, quantize_rows=quantize_rows)
    assert numpy_six == kernel_six, f"the kernels' quantizer changed the int6 {arch} checkpoint"
# T230: and the ternary dtype: ternary_x is ternary() to the byte (a group of zeros, scales of every size), refuses
# what ternary() refuses, and a whole conversion of PQ2_0 tensors is the same bytes with it as without
signs = np.random.default_rng(13).integers(-1, 2, (96, 256)).astype(np.float32)
trits = (signs.reshape(-1, 128) * (np.abs(np.random.default_rng(14).standard_normal((192, 1))) * 0.02).astype(np.float16).astype(np.float32)).reshape(96, 256)
trits[2, 128:] = 0.0
packed, scales = quantize_rows(trits, "ternary")
theirs = llm.ternary(trits)
assert packed.shape == theirs[0].shape and np.array_equal(packed, theirs[0]) and np.array_equal(scales, theirs[1]), "ternary_x is not ternary()"
for spoiled in (0.5, 2.0, float("nan")):
    wrong = trits.copy()
    wrong[40, 3] = spoiled * np.abs(trits[40, :128]).max()
    for pack in (llm.ternary, lambda rows: quantize_rows(rows, "ternary")):
        try:
            pack(wrong)
            raise AssertionError(f"a value of {spoiled} times its group's scale passed as ternary")
        except ValueError as error:
            assert str(error) == llm.NOT_TERNARY
pq_tensors, pq_config = qwen3_model(128, 4, 2, 32, hidden=256)
pq_header, pq_file = {}, bytearray()
for name, tensor in pq_tensors.items():
    if tensor.ndim == 2:
        count = tensor.size // 128
        data = np.empty((count, 34), dtype=np.uint8)
        data[:, :2] = (np.abs(rng.standard_normal(count)) * 0.01).astype(np.float16).view(np.uint8).reshape(-1, 2)
        data[:, 2:] = llm.pack_ternary(rng.integers(-1, 2, (count, 128))).reshape(count, 32)
        data, kind = data.tobytes(), "PQ2_0"
    else:
        data, kind = tensor.tobytes(), "F32"
    pq_header[name] = {"dtype": kind, "shape": list(tensor.shape), "data_offsets": [len(pq_file), len(pq_file) + len(data)]}
    pq_file += data
outs = []
for quantizer in (None, quantize_rows):
    stream = llama2_convert.Stream(pq_header, 0, pq_config, "ternary", 24, quantize_rows=quantizer)
    for at in range(0, len(pq_file), 1000):
        stream.feed(bytes(pq_file[at:at + 1000]))
    stream.finish()
    outs.append(bytes(stream.out))
assert outs[0] == outs[1], "ternary_x changed the ternary checkpoint"
# T634: and the binary dtype: binary_x is binary() to the byte (a group of zeros, scales of every size), refuses what
# binary() refuses (a 0 among signs too), and a whole conversion of Q1_0 tensors is the same bytes with it as without
bits = np.where(np.random.default_rng(15).standard_normal((96, 256)) < 0, -1.0, 1.0).astype(np.float32)
ones = (bits.reshape(-1, 128) * (np.abs(np.random.default_rng(16).standard_normal((192, 1))) * 0.02).astype(np.float16).astype(np.float32)).reshape(96, 256)
ones[2, 128:] = 0.0
packed, scales = quantize_rows(ones, "binary")
theirs = llm.binary(ones)
assert packed.shape == theirs[0].shape and np.array_equal(packed, theirs[0]) and np.array_equal(scales, theirs[1]), "binary_x is not binary()"
for spoiled in (0.5, 2.0, 0.0, float("nan")):
    wrong = ones.copy()
    wrong[40, 3] = spoiled * np.abs(ones[40, :128]).max()
    for pack in (llm.binary, lambda rows: quantize_rows(rows, "binary")):
        try:
            pack(wrong)
            raise AssertionError(f"a value of {spoiled} times its group's scale passed as binary")
        except ValueError as error:
            assert str(error) == llm.NOT_BINARY
q1_header, q1_file = {}, bytearray()
for name, tensor in pq_tensors.items():
    if tensor.ndim == 2:
        count = tensor.size // 128
        data = np.empty((count, 18), dtype=np.uint8)
        data[:, :2] = (np.abs(rng.standard_normal(count)) * 0.01).astype(np.float16).view(np.uint8).reshape(-1, 2)
        data[:, 2:] = rng.integers(0, 256, (count, 16), dtype=np.uint8)
        data, kind = data.tobytes(), "Q1_0"
    else:
        data, kind = tensor.tobytes(), "F32"
    q1_header[name] = {"dtype": kind, "shape": list(tensor.shape), "data_offsets": [len(q1_file), len(q1_file) + len(data)]}
    q1_file += data
outs = []
for quantizer in (None, quantize_rows):
    stream = llama2_convert.Stream(q1_header, 0, pq_config, "binary", 24, quantize_rows=quantizer)
    for at in range(0, len(q1_file), 1000):
        stream.feed(bytes(q1_file[at:at + 1000]))
    stream.finish()
    outs.append(bytes(stream.out))
assert outs[0] == outs[1], "binary_x changed the binary checkpoint"
# T110: float32 to float16 as NumPy rounds it, and attention over a float16 cache the same to the bit as over the
# float32 values it stands for (every head alone, and heads in two ranges)
kernel = llm.load_kernels("simdkernel.so")
rng = np.random.default_rng(11)
wide = np.concatenate([rng.standard_normal(4000).astype(np.float32) * 10 ** rng.uniform(-9, 5, 4000).astype(np.float32),
                       np.array([0.0, -0.0, 65504.0, 65520.0, 1e6, 2.0 ** -24, 2.0 ** -25, 3 * 2.0 ** -26, 5.96e-8, -1.5e-5,
                                 1.0 + 2.0 ** -11, 1.0 + 3 * 2.0 ** -11, 2.0 ** -14, 2.0 ** -14 * (1 - 2.0 ** -12),
                                 2.0 ** -14 * (1 - 2.0 ** -11)], dtype=np.float32)])  # the last: the subnormal that rounds up into the normals
halves = np.empty(wide.size, dtype=np.float16)
kernel["to_f16"](halves.ctypes.data, wide.ctypes.data, wide.size)
with np.errstate(over="ignore"):
    assert np.array_equal(halves.view(np.uint16), wide.astype(np.float16).view(np.uint16)), "to_f16 is not astype(float16)"
heads, kv_heads, head_size, count = 8, 2, 20, 37  # head_size 20: the loops' remainders too
q = rng.standard_normal(heads * head_size).astype(np.float32)
keys = (rng.standard_normal((count, kv_heads * head_size)) * 3).astype(np.float16)
values = rng.standard_normal((count, kv_heads * head_size)).astype(np.float16)
wide_keys, wide_values = keys.astype(np.float32), values.astype(np.float32)
scores = np.empty(heads * count, dtype=np.float32)
out32, out16 = (np.empty(heads * head_size, dtype=np.float32) for _ in range(2))
kernel["flash_attn"](out32.ctypes.data, q.ctypes.data, wide_keys.ctypes.data, wide_values.ctypes.data, scores.ctypes.data,
                    count - 1, heads, kv_heads, head_size, 0, heads)
kernel["flash_attn_f16"](out16.ctypes.data, q.ctypes.data, keys.ctypes.data, values.ctypes.data, scores.ctypes.data,
                        count - 1, heads, kv_heads, head_size, 0, 3)
kernel["flash_attn_f16"](out16.ctypes.data, q.ctypes.data, keys.ctypes.data, values.ctypes.data, scores.ctypes.data,
                        count - 1, heads, kv_heads, head_size, 3, heads)
assert np.array_equal(out32, out16), "attention_f16 is not attention over the widened cache"
# T160: every one of the 65536 halves widened, four at a time (one head of 65536) and one at a time (65536 heads of
# one): an infinity reads 65536 and a NaN 65536 times (1 + mantissa / 1024), as the kernel says. What shows is the
# values' path: with one position a key's score does not reach the output (its weight is 1 whatever it is, NaN and
# infinity aside), and neither does -0 (the output is summed from +0); the keys go through the same halves4 and half
every = np.arange(65536, dtype=np.uint32).astype(np.uint16)
top = (every & 0x7c00) == 0x7c00
stand = np.where(top, np.where(every & 0x8000, -1.0, 1.0) * 65536.0 * (1 + (every & 0x3ff) / 1024.0),
                 np.where(top, 0, every).astype(np.uint16).view(np.float16).astype(np.float64)).astype(np.float32)
query = (rng.standard_normal(65536) * 1e-6).astype(np.float32)
scores = np.empty(65536, dtype=np.float32)
out32, out16 = (np.empty(65536, dtype=np.float32) for _ in range(2))
for heads, head_size in ((1, 65536), (65536, 1)):
    kernel["flash_attn"](out32.ctypes.data, query.ctypes.data, stand.ctypes.data, stand.ctypes.data, scores.ctypes.data,
                        0, heads, heads, head_size, 0, heads)
    kernel["flash_attn_f16"](out16.ctypes.data, query.ctypes.data, every.ctypes.data, every.ctypes.data, scores.ctypes.data,
                            0, heads, heads, head_size, 0, heads)
    assert np.array_equal(out32.view(np.uint32), out16.view(np.uint32)), f"attention_f16 widens a half wrong ({heads} heads of {head_size})"
# T160 (the review of (4)): from_f16, the GPU's float16 keys and values into a float32 cache, widens every half as
# attention_f16 does (to the bit, -0 included), four at a time and the remainders, and writes nothing past n
widened = np.empty(65536 + 3, dtype=np.float32)
for count in (65536, 65535, 65534, 65533, 3, 0):
    widened[:] = np.nan
    kernel["from_f16"](widened.ctypes.data, every.ctypes.data, count)
    assert np.array_equal(widened[:count].view(np.uint32), stand[:count].view(np.uint32)), f"from_f16 widens a half wrong (n {count})"
    assert np.isnan(widened[count:]).all(), f"from_f16 wrote past n {count}"
# T243: finite_f16, the look at the GPU's float16 keys and values before they go into the cache: every one of the 65536
# halves alone (0 for the 2048 whose exponent's bits are all set, the NaNs and the two infinities, which the widening
# above makes finite numbers; 1 for the rest: NumPy's isfinite), one at every place of a run of 19 (the eights and the
# rest), and no half outside its n looked at
finite = np.array([kernel["finite_f16"](every.ctypes.data + 2 * i, 1) for i in range(65536)])
assert np.array_equal(finite, np.isfinite(every.view(np.float16)).astype(finite.dtype)), "finite_f16 is not isfinite"
assert kernel["finite_f16"](every.ctypes.data, 0x7c00) == 1 and kernel["finite_f16"](every.ctypes.data, 0x7c01) == 0, "finite_f16 of the positive halves"
row = np.empty(21, dtype=np.uint16)
for bad in (0x7c00, 0xfc00, 0x7e00, 0xffff):
    for at in range(21):
        row[:] = 0x7bff  # the largest half
        row[at] = bad
        assert kernel["finite_f16"](row.ctypes.data + 2, 19) == (1 if at in (0, 20) else 0), f"finite_f16 of 19 with {bad:#x} at {at - 1}"
# NumPy takes over when the kernels cannot be loaded
assert llm.Llama(read("stories15M.f32"), read("tokenizer.bin"), kernels="missing.so").backend == "NumPy"

f"Python {sys.version.split()[0]}: kernels {simd15.stats['tokens_per_second']:.0f} against NumPy {numpy15.stats['tokens_per_second']:.0f} tok/s, {fast.backend} {fast.stats['tokens_per_second']:.0f} tok/s, stories260K {stories.stats['tokens_per_second']:.0f} tok/s, tiny-lm {tiny.stats['tokens_per_second']:.0f} tok/s, {japanese!r}"
`;
