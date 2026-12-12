"""T1626: Resilience, edge-case, abnormal-input, and boundary tests for engine/gpu_layouts.py."""

from __future__ import annotations

import math
from typing import Any

import pytest
from engine.gpu_layouts import (
    LAYOUT_BY_SIGNATURE,
    MAX_BIND_GROUPS,
    MAX_BINDING_INDEX,
    PIPELINE_LAYOUT_CATALOG,
    BindGroupBindingSpec,
    PipelineLayoutSpec,
    extract_wgsl_bindings,
    group0_layout_signature,
    layout_catalog_json,
    strip_wgsl_comments,
)


class TestDataclassValidation:
    def test_bind_group_binding_spec_valid_and_short_codes(self) -> None:
        assert BindGroupBindingSpec(0, "uniform", "params").short_code == "u"
        assert BindGroupBindingSpec(1, "read-only-storage", "w").short_code == "r"
        assert BindGroupBindingSpec(2, "storage", "out").short_code == "rw"

    @pytest.mark.parametrize("bad_binding", [-1, True, False, MAX_BINDING_INDEX, math.nan, "0", None])
    def test_bind_group_binding_spec_rejects_invalid_binding_index(self, bad_binding: Any) -> None:
        with pytest.raises(ValueError, match="binding must be an integer"):
            BindGroupBindingSpec(bad_binding, "uniform")

    @pytest.mark.parametrize("bad_type", ["", "readonly", "write-only", None, 42])
    def test_bind_group_binding_spec_rejects_invalid_buffer_type(self, bad_type: Any) -> None:
        with pytest.raises(ValueError, match="buffer_type"):
            BindGroupBindingSpec(0, bad_type)

    def test_bind_group_binding_spec_rejects_non_str_role(self) -> None:
        with pytest.raises(TypeError, match="role must be a str"):
            BindGroupBindingSpec(0, "uniform", 123)  # type: ignore[arg-type]

    def test_pipeline_layout_spec_validation(self) -> None:
        b0 = BindGroupBindingSpec(0, "uniform")
        b1 = BindGroupBindingSpec(1, "storage")
        spec = PipelineLayoutSpec("test_layout", "desc", (b1, b0))
        assert spec.signature == "0:u|1:rw"

        with pytest.raises(ValueError, match="non-empty string"):
            PipelineLayoutSpec("   ", "desc", (b0,))
        with pytest.raises(TypeError, match="description must be a str"):
            PipelineLayoutSpec("ok", 123, (b0,))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-empty tuple"):
            PipelineLayoutSpec("ok", "desc", ())
        with pytest.raises(TypeError, match="BindGroupBindingSpec"):
            PipelineLayoutSpec("ok", "desc", ("bad",))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Duplicate binding index 0"):
            PipelineLayoutSpec("ok", "desc", (b0, BindGroupBindingSpec(0, "storage")))


class TestWgslCommentAndBindingExtractionResilience:
    @pytest.mark.parametrize("bad_code", [None, 123, b"@group(0)", ["code"]])
    def test_strip_and_extract_reject_non_str_code(self, bad_code: Any) -> None:
        with pytest.raises(TypeError, match="code must be a str"):
            strip_wgsl_comments(bad_code)
        with pytest.raises(TypeError, match="code must be a str"):
            extract_wgsl_bindings(bad_code)

    def test_empty_and_whitespace_wgsl_return_empty_and_none(self) -> None:
        assert strip_wgsl_comments("") == ""
        assert extract_wgsl_bindings("") == {}
        assert extract_wgsl_bindings("   \n// only comment\n/* block */") == {}
        assert group0_layout_signature("") is None

    def test_memory_boundary_rejects_oversized_wgsl_source(self) -> None:
        with pytest.raises(ValueError, match="max_bytes"):
            strip_wgsl_comments("x", max_bytes=0)
        with pytest.raises(ValueError, match="exceeds maximum allowed size"):
            strip_wgsl_comments("a" * 65, max_bytes=64)
        # Multi-byte UTF-8 characters counted by byte length
        with pytest.raises(ValueError, match="exceeds maximum allowed size"):
            extract_wgsl_bindings("あ" * 20, max_bytes=32)

    def test_webgpu_group_and_binding_index_limits(self) -> None:
        with pytest.raises(ValueError, match="max_groups"):
            extract_wgsl_bindings("", max_groups=0)
        with pytest.raises(ValueError, match="max_binding_index"):
            extract_wgsl_bindings("", max_binding_index=True)  # type: ignore[arg-type]

        too_high_group = f"@group({MAX_BIND_GROUPS}) @binding(0) var<uniform> p: u32;"
        with pytest.raises(ValueError, match="exceeds max_groups"):
            extract_wgsl_bindings(too_high_group)

        too_high_binding = f"@group(0) @binding({MAX_BINDING_INDEX}) var<uniform> p: u32;"
        with pytest.raises(ValueError, match="exceeds max_binding_index"):
            extract_wgsl_bindings(too_high_binding)

    def test_duplicate_binding_in_same_group_raises_value_error(self) -> None:
        dup_shader = """
        @group(0) @binding(0) var<storage, read> a: array<f32>;
        @group(0) @binding(0) var<uniform> b: vec4<u32>;
        """
        with pytest.raises(ValueError, match=r"Duplicate WGSL binding @group\(0\) @binding\(0\)"):
            extract_wgsl_bindings(dup_shader)

    def test_storage_default_access_and_multi_group_sorting(self) -> None:
        shader = """
        @group(2) @binding(5) var<storage> ro_default: array<f32>;
        @group(0) @binding(1) var<storage, read_write> rw_buf: array<f32>;
        @group(0) @binding(0) var<uniform> u_buf: vec4<u32>;
        """
        grouped = extract_wgsl_bindings(shader)
        assert list(grouped.keys()) == [0, 2]
        assert grouped[0] == (
            BindGroupBindingSpec(0, "uniform"),
            BindGroupBindingSpec(1, "storage"),
        )
        assert grouped[2] == (BindGroupBindingSpec(5, "read-only-storage"),)
        assert group0_layout_signature(shader) is None

    def test_catalog_invariants_and_json_serialization(self) -> None:
        assert len(PIPELINE_LAYOUT_CATALOG) == len(LAYOUT_BY_SIGNATURE)
        rows = layout_catalog_json()
        assert len(rows) == len(PIPELINE_LAYOUT_CATALOG)
        for spec, row in zip(PIPELINE_LAYOUT_CATALOG, rows, strict=True):
            assert row["name"] == spec.name
            assert row["signature"] == spec.signature
            assert isinstance(row["bindings"], list) and len(row["bindings"]) == len(spec.bindings)
