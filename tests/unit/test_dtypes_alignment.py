"""T3013 unit tests for Dtype.ends_aligned() and 4-byte offset alignment of kept-block tensors."""

import pytest
from engine.dtypes import BLOCKS, DTYPES, KINDS
from engine.layout import MATRIX, VECTOR, Row, check_suited, placed, suited, unsuited

TWO_MOD_FOUR_BLOCKS = ("Q3_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ3_S", "IQ2_S")
ZERO_MOD_FOUR_BLOCKS = ("Q2_K", "Q4_K", "Q5_K", "IQ4_XS", "IQ1_M")


def test_ends_aligned_returns_bool_for_all_kinds():
    for name, kind in KINDS.items():
        length = kind.group(256) if kind.group else 16
        res = kind.ends_aligned(length, length)
        assert isinstance(res, bool), f"{name}.ends_aligned returned {type(res).__name__}, expected bool"


def test_mxfp4_ends_aligned_17_byte_blocks():
    mxfp4 = BLOCKS["MXFP4"]
    assert mxfp4.block == 17

    # 1, 2, 3 blocks = 17, 34, 51 bytes (all unaligned mod 4)
    assert mxfp4.ends_aligned(1 * 32, 32) is False
    assert mxfp4.ends_aligned(2 * 32, 32) is False
    assert mxfp4.ends_aligned(3 * 32, 32) is False
    # 4 blocks = 68 bytes (68 % 4 == 0)
    assert mxfp4.ends_aligned(4 * 32, 32) is True

    # Multi-row shapes (e.g. 2880-wide rows = 90 blocks/row = 1530 B/row, 2 mod 4)
    assert mxfp4.ends_aligned(1 * 2880, 2880) is False
    assert mxfp4.ends_aligned(2 * 2880, 2880) is True
    assert mxfp4.ends_aligned(3 * 32, 32) is False
    assert mxfp4.ends_aligned(4 * 32, 32) is True


@pytest.mark.parametrize("name", TWO_MOD_FOUR_BLOCKS)
def test_two_mod_four_blocks_ends_aligned(name):
    kind = BLOCKS[name]
    assert kind.block % 4 == 2

    # Odd block counts leave 2 mod 4 bytes -> unaligned
    assert kind.ends_aligned(1 * 256, 256) is False
    assert kind.ends_aligned(3 * 256, 256) is False
    assert kind.ends_aligned(3 * 768, 768) is False

    # Even block counts produce 0 mod 4 bytes -> aligned
    assert kind.ends_aligned(2 * 256, 256) is True
    assert kind.ends_aligned(4 * 256, 256) is True
    assert kind.ends_aligned(1 * 512, 512) is True


@pytest.mark.parametrize("name", ZERO_MOD_FOUR_BLOCKS)
def test_zero_mod_four_blocks_always_ends_aligned(name):
    kind = BLOCKS[name]
    assert kind.block % 4 == 0
    assert kind.ends_aligned(1 * 256, 256) is True
    assert kind.ends_aligned(2 * 256, 256) is True
    assert kind.ends_aligned(3 * 256, 256) is True


def test_non_block_dtypes_ends_aligned_unchanged():
    assert DTYPES["float32"].ends_aligned(12, 12) is True
    assert DTYPES["float16"].ends_aligned(12, 12) is True
    assert DTYPES["int8"].ends_aligned(64, 64) is True
    assert DTYPES["int6"].ends_aligned(32, 32) is True
    # Ternary and binary have float16 (2-byte) scales: odd groups unaligned, even aligned
    assert DTYPES["ternary"].ends_aligned(128, 128) is False
    assert DTYPES["ternary"].ends_aligned(256, 128) is True
    assert DTYPES["binary"].ends_aligned(128, 128) is False
    assert DTYPES["binary"].ends_aligned(256, 128) is True


def test_suited_rejects_unaligned_mxfp4_and_two_mod_four_rows():
    # MXFP4 with 3 blocks (51 B) before an FP32 bias vector
    bad_mxfp4 = [
        Row("moe_w1", MATRIX, (3, 32), kind="MXFP4"),
        Row("moe_b1", VECTOR, (3,)),
    ]
    assert suited(bad_mxfp4, "int8") is False
    assert unsuited(bad_mxfp4, "int8") == ["MXFP4"]
    with pytest.raises(ValueError):
        check_suited(bad_mxfp4, "int8")

    # 2-mod-4 K/I-quant blocks with odd block count (1 block) before an FP32 vector
    for name in ("Q3_K", "Q6_K", "IQ2_XS"):
        bad_rows = [
            Row("w", MATRIX, (1, 256), kind=name),
            Row("rms_final_weight", VECTOR, (256,)),
        ]
        assert suited(bad_rows, "int8") is False
        assert unsuited(bad_rows, "int8") == [name]
        with pytest.raises(ValueError):
            check_suited(bad_rows, "int8")

    # Mixed-kind layer stack where one layer is unaligned
    bad_stack = [
        Row("layers", MATRIX, (2, 1, 256), kind=("Q6_K", "Q4_K")),
        Row("rms_final_weight", VECTOR, (256,)),
    ]
    assert suited(bad_stack, "int8") is False
    assert unsuited(bad_stack, "int8") == ["Q6_K"]


def test_placed_produces_4_byte_aligned_offsets_for_all_suited_rows():
    rows = [
        Row("moe_w1", MATRIX, (4, 32), kind="MXFP4"),
        Row("moe_b1", VECTOR, (4,)),
        Row("moe_w2", MATRIX, (2, 2880), kind="MXFP4"),
        Row("q3k_w", MATRIX, (2, 256), kind="Q3_K"),
        Row("q6k_w", MATRIX, (2, 256), kind="Q6_K"),
        Row("iq2xs_w", MATRIX, (4, 256), kind="IQ2_XS"),
        Row("mixed_stack", MATRIX, (2, 2, 256), kind=("Q6_K", "MXFP4")),
        Row("rms_final_weight", VECTOR, (256,)),
    ]
    assert suited(rows, "int8") is True
    check_suited(rows, "int8")

    places = placed(rows, "int8")
    for place in places:
        assert place.offset % 4 == 0, f"{place.row.name} offset {place.offset} is not 4-byte aligned"
        assert place.size % 4 == 0, f"{place.row.name} size {place.size} is not 4-byte aligned"
        for part in place.parts:
            assert part.offset % 4 == 0, f"{part.row.name} part offset {part.offset} is not 4-byte aligned"
            assert part.size % 4 == 0, f"{part.row.name} part size {part.size} is not 4-byte aligned"
