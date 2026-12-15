# Checkpoint assembly and llama.cpp superblock/IQ block generators split from made_up.py (T741).
import struct

import numpy as np
from engine.dtypes import BLOCK, BLOCKS, KINDS
from engine.layout import CODES, check_suited, kind_of, tensor_rows


def checkpoint(header, form=None, dtype="float32", *, tensor, blocks=None):
    """The file of a model with this header (the 7 ints) and form (llm.FORM's keys) in this dtype, as the
    engine reads it: the header, then every row of engine/layout.py's tensor_rows() in its order, each stored as its
    kind (kind_of(): the vectors of a quantized file are float32, and it has no RoPE tables; the form's "kinds", of a
    row or of each layer of a stack) by the registry of dtypes.
    tensor(row) -> the values of the row (its name, role, shape and layers: layout.py's Row), an array of the row's
    shape; it is asked for the rows the file holds, in file order, and for no other.
    T363: a tensor of one of llama.cpp's blocks is not made of values (there is no packing them: the values are what
    its bytes read as, and any bytes are blocks). blocks(the kind's name, how many blocks) -> their bytes (drawn_blocks()
    where none is given); tensor is not asked for a row that is blocks throughout, and what it says of a layer that is
    blocks is left unread. The codebooks such a file carries are the converter's (convert/grids.py's codebooks()).
    One tensor after the other, by nobody's table of places: that the places of placed() are these is what the
    engine's reading of the file checks."""
    rows = tensor_rows(header, form)
    check_suited(rows, dtype)
    blocks = blocks or drawn_blocks()
    out = [struct.pack("<7i", *header)]
    for row in rows:
        kind = kind_of(row, dtype)
        if kind is None:
            continue
        if row.role == CODES:
            from convert.grids import codebooks  # (the converter's: only a file with blocks reads it)
            out.append(codebooks()[0])
            continue
        layers = kind if isinstance(kind, tuple) else None
        values = None
        if not all(one in BLOCKS for one in layers or (kind,)):
            values = np.asarray(tensor(row))
            if values.shape != tuple(row.shape):
                raise ValueError(f"The tensor {row.name} of this model is {tuple(row.shape)}, and the values made up for it are {values.shape}.")
        for layer, one in enumerate(layers or (kind,)):
            shape = row.shape[1:] if layers else row.shape
            stored = KINDS[one]
            if one in BLOCKS:
                out.append(bytes(blocks(one, int(np.prod(shape)) // BLOCK)))
            elif not stored.group:
                out.append(np.ascontiguousarray(values[layer] if layers else values, dtype=stored.name).tobytes())
            else:
                part = np.asarray(values[layer] if layers else values, dtype=np.float32).reshape(-1, row.shape[-1])
                assert stored.pack is not None
                packed, scales = stored.pack(part)
                out += [np.ascontiguousarray(packed).tobytes(), np.ascontiguousarray(scales, dtype=stored.scale_type).tobytes()]
    return b"".join(out)


# where the float16 scales of a block of llama.cpp's are (two bytes each; IQ1_M's is the top four bits of the last four
# words of 16 bits of its 56 bytes)
BLOCK_SCALES = {"Q2_K": (80, 82), "Q3_K": (108,), "Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "IQ1_M": ()}


def drawn_blocks(seed=0):
    """blocks(name, count) -> the bytes of count blocks of llama.cpp's type called name: random bytes of one stream
    (any bytes are a block), with float16 scales of 2 ** -12 to 2 ** -11 and either sign in place of the random ones,
    which are an infinity or a NaN once in 32 and anything up to 65504 otherwise: a model's numbers stay finite and
    small."""
    rng = np.random.default_rng(seed)

    def blocks(name, count):
        raw = rng.integers(0, 256, (count, BLOCKS[name].block), dtype=np.uint8)
        scales = (rng.integers(0, 1 << 10, count) | 0x0C00 | (rng.integers(0, 2, count) << 15)).astype(np.uint16)
        if name == "IQ1_M":
            for word in range(4):
                raw[:, 49 + 2 * word] = (raw[:, 49 + 2 * word] & 15) | ((scales >> 4 * word & 15) << 4).astype(np.uint8)
        for at in BLOCK_SCALES.get(name, (0,)):
            raw[:, at], raw[:, at + 1] = scales & 255, scales >> 8
        return raw.tobytes()
    return blocks


def q4k_blocks(values):
    """T547.2.3: values (whole blocks of 256 along their last axis) quantized to Q4_K's blocks as llama.cpp lays them out
    (convert/superblocks.py reads them): for each group of 32, a step d s over the range from its smallest value (or 0)
    up, and dmin m the smallest's distance below 0; d and dmin the largest of a block's steps and distances over 63,
    float16. Not llama.cpp's search for the best s and m: a quantizer that gives blocks whose weights are the values,
    near enough (a step and a half of rounding), centred as they are."""
    groups = np.asarray(values, dtype=np.float32).reshape(-1, 8, 32)
    low = np.minimum(groups.min(axis=2), 0.0)
    steps, below = (groups.max(axis=2) - low) / 15, -low
    d = (steps.max(axis=1) / 63).astype(np.float16)
    dmin = (below.max(axis=1) / 63).astype(np.float16)
    d32, dmin32 = d.astype(np.float32)[:, None], dmin.astype(np.float32)[:, None]
    s = np.clip(np.rint(np.divide(steps, d32, out=np.zeros_like(steps), where=d32 > 0)), 1, 63).astype(np.uint8)
    m = np.clip(np.rint(np.divide(below, dmin32, out=np.zeros_like(below), where=dmin32 > 0)), 0, 63).astype(np.uint8)
    q = np.clip(np.rint((groups + (dmin32 * m)[:, :, None]) / (d32 * s)[:, :, None]), 0, 15).astype(np.uint8)
    out = np.zeros((len(groups), 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(-1, 2)
    out[:, 4:8] = (s[:, :4] & 63) | ((s[:, 4:] >> 4) << 6)
    out[:, 8:12] = (m[:, :4] & 63) | ((m[:, 4:] >> 4) << 6)
    out[:, 12:16] = (s[:, 4:] & 15) | ((m[:, 4:] & 15) << 4)
    for pair in range(4):
        out[:, 16 + 32 * pair:48 + 32 * pair] = q[:, 2 * pair] | (q[:, 2 * pair + 1] << 4)
    return out.tobytes()


def q2k_blocks(values):
    """T547.3.3: values (whole blocks of 256 along their last axis) quantized to Q2_K's blocks as llama.cpp lays them out
    (convert/superblocks.py reads them): for each half-group of 16, a step d s over the range from its smallest value (or
    0) up, and dmin m the smallest's distance below 0; d and dmin the largest of a block's steps and distances over 15,
    float16. As q4k_blocks(): weights near the values, not llama.cpp's search."""
    halves = np.asarray(values, dtype=np.float32).reshape(-1, 16, 16)
    low = np.minimum(halves.min(axis=2), 0.0)
    steps, below = (halves.max(axis=2) - low) / 3, -low
    d = (steps.max(axis=1) / 15).astype(np.float16)
    dmin = (below.max(axis=1) / 15).astype(np.float16)
    d32, dmin32 = d.astype(np.float32)[:, None], dmin.astype(np.float32)[:, None]
    s = np.clip(np.rint(np.divide(steps, d32, out=np.zeros_like(steps), where=d32 > 0)), 1, 15).astype(np.uint8)
    m = np.clip(np.rint(np.divide(below, dmin32, out=np.zeros_like(below), where=dmin32 > 0)), 0, 15).astype(np.uint8)
    q = np.clip(np.rint((halves + (dmin32 * m)[:, :, None]) / (d32 * s)[:, :, None]), 0, 3).astype(np.uint8).reshape(-1, 8, 32)
    out = np.zeros((len(halves), 84), dtype=np.uint8)
    out[:, 0:16] = s | (m << 4)
    for g in range(8):
        at = 16 + 32 * (g // 4)
        out[:, at:at + 32] |= q[:, g] << (2 * (g % 4))
    out[:, 80:82] = d.view(np.uint8).reshape(-1, 2)
    out[:, 82:84] = dmin.view(np.uint8).reshape(-1, 2)
    return out.tobytes()


def iq2_blocks(name):
    """T547.3.4: values (whole blocks of 256 along their last axis) -> IQ2_XXS's, IQ2_XS's or IQ2_S's blocks (name), as
    llama.cpp lays them out (convert/superblocks.py reads them): each 8 values the grid's entry nearest their magnitudes
    over their group's scale d (s + 1/2) / 4 (a scale a group of 32 for IQ2_XXS, of 16 for the others) and their signs;
    where 7 bits hold the signs (IQ2_XXS, IQ2_XS), an odd count of minus signs flips the smallest value's. d the largest
    scale a group wants over 15.5 / 4, float16. Near the values, not llama.cpp's search."""
    from convert.grids import grid
    table = grid({"IQ2_XXS": "IQ2XXS", "IQ2_XS": "IQ2XS", "IQ2_S": "IQ2S"}[name]).astype(np.float32)
    unit, size = (32, 66) if name == "IQ2_XXS" else (16, 74 if name == "IQ2_XS" else 82)

    def blocks(values):
        v = np.asarray(values, dtype=np.float32).reshape(-1, 256)
        n = len(v)
        want = np.abs(v).reshape(n, -1, unit).max(axis=2) / table.max()
        d = (want.max(axis=1) / (15.5 / 4)).astype(np.float16)
        d32 = d.astype(np.float32)[:, None]
        s = np.clip(np.rint(np.divide(want * 4, d32, out=np.zeros_like(want), where=d32 > 0) - 0.5), 0, 15).astype(np.uint8)
        scale = np.repeat(d32 * (np.float32(0.5) + s) / 4, unit // 8, axis=1)  # (n, 32): a scale an entry of 8
        eights = v.reshape(n, 32, 8)
        target = np.abs(eights) / np.where(scale > 0, scale, 1)[:, :, None]
        # (the nearest entry by |t|^2 - 2 t.g + |g|^2, a few blocks at a time: Pyodide's NumPy has 32-bit sizes)
        flat, norms = target.reshape(-1, 8), (table ** 2).sum(axis=1)
        index = np.concatenate([(norms[None] - 2 * flat[at:at + 4096] @ table.T).argmin(axis=1) for at in range(0, len(flat), 4096)]).reshape(n, 32)
        minus = eights < 0
        if name != "IQ2_S":
            odd = minus.sum(axis=2) % 2 == 1
            least = np.abs(eights).argmin(axis=2)
            rows, entries = np.nonzero(odd)
            minus[rows, entries, least[rows, entries]] ^= True
        signs = (minus * (1 << np.arange(8))).sum(axis=2).astype(np.uint32)
        out = np.zeros((n, size), dtype=np.uint8)
        out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
        if name == "IQ2_XXS":
            for g in range(8):
                out[:, 2 + 8 * g:6 + 8 * g] = index[:, 4 * g:4 * g + 4]
                aux = sum((signs[:, 4 * g + j] & 127) << (7 * j) for j in range(4)) | (s[:, g].astype(np.uint32) << 28)
                out[:, 6 + 8 * g:10 + 8 * g] = aux.astype("<u4").view(np.uint8).reshape(n, 4)
        else:
            nibbles = (s[:, 0::2] | (s[:, 1::2] << 4)).astype(np.uint8)
            if name == "IQ2_XS":
                words = (index | ((signs & 127) << 9)).astype("<u2")
                out[:, 2:66] = words.view(np.uint8).reshape(n, 64)
                out[:, 66:74] = nibbles
            else:
                out[:, 2:34] = index & 255
                out[:, 34:66] = signs
                out[:, 66:74] = sum(((index[:, k::4] >> 8) & 3) << (2 * k) for k in range(4))
                out[:, 74:82] = nibbles
        return out.tobytes()
    return blocks


def nearest(target, table):
    """The index of table's nearest row to each row of target (|t|^2 - 2 t.g + |g|^2), a few at a time (Pyodide's NumPy
    has 32-bit sizes)."""
    flat, norms = target.reshape(-1, table.shape[1]), (table ** 2).sum(axis=1)
    return np.concatenate([(norms[None] - 2 * flat[at:at + 4096] @ table.T).argmin(axis=1) for at in range(0, len(flat), 4096)])


def iq_rest_blocks(name):
    """T547.3.5: values (whole blocks of 256) -> IQ3_XXS's, IQ3_S's, IQ1_S's, IQ1_M's or IQ4_XS's blocks (name), as
    llama.cpp lays them out (convert/superblocks.py reads them), near the values: a group's scale from its largest
    magnitude, each entry the grid's (or IQ4NL's) nearest. IQ1's shift is the sign of the group's (IQ1_M: the 8's) mean
    left over, IQ3_XXS's eighth sign of 8 the parity (the smallest value's flipped). Not llama.cpp's search."""
    from convert.grids import IQ4NL, grid

    def blocks(values):
        v = np.asarray(values, dtype=np.float32).reshape(-1, 256)
        n = len(v)
        out = np.zeros((n, {"IQ3_XXS": 98, "IQ3_S": 110, "IQ1_S": 50, "IQ1_M": 56, "IQ4_XS": 136}[name]), dtype=np.uint8)
        groups = v.reshape(n, 8, 32)
        if name == "IQ4_XS":
            table = IQ4NL.astype(np.float32)
            want = np.abs(groups).max(axis=2) / 127
            d = (want.max(axis=1) / 31).astype(np.float16)
            d32 = d.astype(np.float32)[:, None]
            ls = np.clip(np.rint(np.divide(want, d32, out=np.zeros_like(want), where=d32 > 0)), 1, 31).astype(np.int32) + 32
            scale = d32 * (ls - 32)
            codes = np.abs(groups[..., None] / np.where(scale > 0, scale, 1)[:, :, None, None] - table).argmin(axis=3).astype(np.uint8)
            out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
            out[:, 2:4] = np.asarray((((ls >> 4) & 3) << (2 * np.arange(8))).sum(axis=1), dtype="<u2").view(np.uint8).reshape(n, 2)
            out[:, 4:8] = ((ls[:, 0::2] & 15) | ((ls[:, 1::2] & 15) << 4)).astype(np.uint8)
            out[:, 8:] = (codes[:, :, :16] | (codes[:, :, 16:] << 4)).reshape(n, 128)
            return out.tobytes()
        if name.startswith("IQ3"):
            table = grid("IQ3XXS" if name == "IQ3_XXS" else "IQ3S").astype(np.float32)
            want = np.abs(groups).max(axis=2) / table.max()
            if name == "IQ3_XXS":  # d (s + 1/2) / 2
                d = (want.max(axis=1) / (15.5 / 2)).astype(np.float16)
                d32 = d.astype(np.float32)[:, None]
                s = np.clip(np.rint(np.divide(want * 2, d32, out=np.zeros_like(want), where=d32 > 0) - 0.5), 0, 15).astype(np.uint32)
                scale = d32 * (0.5 + s) / 2
            else:  # d (2 s + 1)
                d = (want.max(axis=1) / 31).astype(np.float16)
                d32 = d.astype(np.float32)[:, None]
                s = np.clip(np.rint((np.divide(want, d32, out=np.zeros_like(want), where=d32 > 0) - 1) / 2), 0, 15).astype(np.uint32)
                scale = d32 * (2 * s + 1)
            target = np.abs(groups) / np.where(scale > 0, scale, 1)[:, :, None]
            index = nearest(target.reshape(-1, 4), table).reshape(n, 8, 8)
            minus = (groups < 0).reshape(n, 8, 4, 8)
            if name == "IQ3_XXS":
                odd = minus.sum(axis=3) % 2 == 1
                least = np.abs(groups.reshape(n, 8, 4, 8)).argmin(axis=3)
                a, b, c = np.nonzero(odd)
                minus[a, b, c, least[a, b, c]] ^= True
            signs = (minus * (1 << np.arange(8))).sum(axis=3).astype(np.uint32)
            out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
            if name == "IQ3_XXS":
                out[:, 2:66] = index.reshape(n, 64)
                aux = sum((signs[:, :, j] & 127) << (7 * j) for j in range(4)) | (s << 28)
                out[:, 66:98] = aux.astype("<u4").view(np.uint8).reshape(n, 32)
            else:
                out[:, 2:66] = (index & 255).reshape(n, 64)
                out[:, 66:74] = ((index >> 8) << np.arange(8)).sum(axis=2)
                out[:, 74:106] = signs.reshape(n, 32)
                out[:, 106:110] = (s[:, 0::2] | (s[:, 1::2] << 4)).astype(np.uint8)
            return out.tobytes()
        # IQ1: d (2 s + 1) (v +- 1/8), v of -1, 0 and 1
        table = grid("IQ1S").astype(np.float32)
        unit = 32 if name == "IQ1_S" else 16
        units = v.reshape(n, -1, unit)
        shift = np.where(units.reshape(n, -1, 8 if name == "IQ1_M" else unit).mean(axis=2) < 0, -0.125, 0.125).astype(np.float32)
        want = np.abs(units).max(axis=2) / 1.125
        d = (want.max(axis=1) / 15).astype(np.float16)
        d32 = d.astype(np.float32)[:, None]
        s = np.clip(np.rint((np.divide(want, d32, out=np.zeros_like(want), where=d32 > 0) - 1) / 2), 0, 7).astype(np.uint32)
        scale = np.repeat(d32 * (2 * s + 1), unit // 8, axis=1)  # an entry of 8's
        eighths = v.reshape(n, 32, 8)
        shifts = np.repeat(shift, unit // 8, axis=1) if name == "IQ1_S" else shift
        target = eighths / np.where(scale > 0, scale, 1)[:, :, None] - shifts[:, :, None]
        index = nearest(target, table).reshape(n, 32)
        if name == "IQ1_S":
            out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
            out[:, 2:34] = index & 255
            qh = sum(((index[:, l::4] >> 8) & 7) << (3 * l) for l in range(4)) | (s << 12) | ((shift < 0) << 15)
            out[:, 34:50] = qh.astype("<u2").view(np.uint8).reshape(n, 16)
        else:
            out[:, 0:32] = index & 255
            four = ((index >> 8) & 7) | ((shift < 0) << 3)
            out[:, 32:48] = (four[:, 0::2] | (four[:, 1::2] << 4)).astype(np.uint8)
            bits = d.view(np.uint16).astype(np.uint32)
            words = sum(s[:, k::4] << (3 * k) for k in range(4)) | (((bits[:, None] >> (4 * np.arange(4))) & 15) << 12)
            out[:, 48:56] = words.astype("<u2").view(np.uint8).reshape(n, 8)
        return out.tobytes()
    return blocks


VALUED = {"Q4_K": q4k_blocks, "Q2_K": q2k_blocks, **{name: iq2_blocks(name) for name in ("IQ2_XXS", "IQ2_XS", "IQ2_S")},
          **{name: iq_rest_blocks(name) for name in ("IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS")}}


def valued_blocks(seed=0, scale=0.3):
    """T547.2.3: blocks(name, count) -> count blocks of Q4_K of values scale N, quantized (q4k_blocks()): a model's
    matrices of blocks as drawn() draws an int8 one's, around 0 (drawn_blocks()'s random bytes are weights of one sign
    mostly, which grow the stream layer after layer). Q4_K's and (T547.3.3) Q2_K's: VALUED."""
    rng = np.random.default_rng(seed)

    def blocks(name, count):
        if name not in VALUED:
            raise ValueError(f"valued_blocks makes the blocks of {', '.join(VALUED)}, not {name}'s")
        return VALUED[name]((rng.standard_normal((count, 256)) * scale).astype(np.float32))
    return blocks


