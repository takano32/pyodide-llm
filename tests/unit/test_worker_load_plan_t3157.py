"""T3157.3.2: In-process unit tests for engine.worker_load_plan state machines & unified load paths."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
from engine import worker_load_plan as wlp

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "src" / "python" / "engine" / "worker_load_plan.py"


class TestPlacementAndOffsets:
    def test_normalize_device_memory_gib(self) -> None:
        assert wlp.normalize_device_memory_gib(None) == 4.0
        assert wlp.normalize_device_memory_gib(math.nan) == 4.0
        assert wlp.normalize_device_memory_gib(math.inf) == 4.0
        assert wlp.normalize_device_memory_gib(0) == 4.0
        assert wlp.normalize_device_memory_gib(-2.0) == 4.0
        assert wlp.normalize_device_memory_gib(True) == 4.0
        assert wlp.normalize_device_memory_gib(8) == 8.0
        assert wlp.normalize_device_memory_gib(16.0) == 16.0

    def test_placement_room_bytes(self) -> None:
        assert wlp.placement_room_bytes(4) == 2 * wlp.GIB
        assert wlp.placement_room_bytes(8) == wlp.BOTH_ON_8_BYTES
        assert wlp.placement_room_bytes(16) == wlp.BOTH_ON_8_BYTES
        assert wlp.placement_room_bytes(None) == 2 * wlp.GIB

    def test_decide_weights_placement_modes(self) -> None:
        both = wlp.decide_weights_placement(
            cpu_bytes=1 * wlp.GIB,
            gpu_bytes=1 * wlp.GIB,
            device_memory_gib=4,
            eligible=True,
        )
        assert both.mode == "both"
        assert both.gpu_room_bytes == 1 * wlp.GIB

        forced = wlp.decide_weights_placement(
            cpu_bytes=1 * wlp.GIB,
            gpu_bytes=1 * wlp.GIB,
            device_memory_gib=4,
            eligible=True,
            forced=True,
        )
        assert forced.mode == "gpu"
        assert forced.gpu_room_bytes is None

        gpu_on_8 = wlp.decide_weights_placement(
            cpu_bytes=4 * wlp.GIB,
            gpu_bytes=3 * wlp.GIB,
            device_memory_gib=8,
            eligible=True,
        )
        assert gpu_on_8.mode == "gpu"

        gpu_on_4 = wlp.decide_weights_placement(
            cpu_bytes=1.5 * wlp.GIB,
            gpu_bytes=1.0 * wlp.GIB,
            gpu_only_bytes=0.5 * wlp.GIB,
            device_memory_gib=4,
            eligible=True,
        )
        assert gpu_on_4.mode == "gpu"

        cpu_fallback = wlp.decide_weights_placement(
            cpu_bytes=2 * wlp.GIB,
            gpu_bytes=1.5 * wlp.GIB,
            gpu_only_bytes=1.0 * wlp.GIB,
            device_memory_gib=4,
            eligible=True,
        )
        assert cpu_fallback.mode == "cpu"

    def test_translate_offset_for_holes(self) -> None:
        holes = [(100, 200), (300, 450)]
        assert wlp.translate_offset_for_holes(50, holes) == 50
        assert wlp.translate_offset_for_holes(200, holes) == 100
        assert wlp.translate_offset_for_holes(250, holes) == 150
        assert wlp.translate_offset_for_holes(500, holes) == 250


class TestBackendAndDtypeSelection:
    def test_should_run_packed(self) -> None:
        assert wlp.should_run_packed(has_js_kernels=True, disabled_switches=[]) is True
        assert wlp.should_run_packed(has_js_kernels=True, disabled_switches=["kernels"]) is False
        assert wlp.should_run_packed(has_js_kernels=True, disabled_switches=["int8"]) is False
        assert wlp.should_run_packed(has_js_kernels=False, disabled_switches=[]) is False

    def test_select_conversion_dtype(self) -> None:
        assert (
            wlp.select_conversion_dtype(
                requested_dtype="int6",
                int8_bytes=100,
                after_bytes=100,
                wasm32_limit_bytes=1000,
                has_memory64=True,
                has_forward_module=True,
            )
            == "int6"
        )
        assert (
            wlp.select_conversion_dtype(
                requested_dtype=None,
                int8_bytes=900,
                after_bytes=200,
                wasm32_limit_bytes=1000,
                has_memory64=False,
                has_forward_module=True,
            )
            == "int6"
        )
        assert (
            wlp.select_conversion_dtype(
                requested_dtype=None,
                int8_bytes=900,
                after_bytes=200,
                wasm32_limit_bytes=1000,
                has_memory64=True,
                has_forward_module=True,
            )
            == "int8"
        )
        assert (
            wlp.select_conversion_dtype(
                requested_dtype=None,
                int8_bytes=900,
                after_bytes=200,
                wasm32_limit_bytes=1000,
                has_memory64=False,
                has_forward_module=False,
            )
            == "int8"
        )

    def test_decide_keep_as_is(self) -> None:
        assert (
            wlp.decide_keep_as_is(
                has_keeper=False,
                is_direct=True,
                has_hole=True,
                resumable=True,
                final_dtype="int8",
                kept_dtype="int8",
            )
            is False
        )
        assert (
            wlp.decide_keep_as_is(
                has_keeper=True,
                is_direct=True,
                has_hole=False,
                resumable=False,
                final_dtype="int8",
                kept_dtype="int6",
            )
            is True
        )
        assert (
            wlp.decide_keep_as_is(
                has_keeper=True,
                is_direct=False,
                has_hole=False,
                resumable=True,
                final_dtype="int8",
                kept_dtype="int8",
            )
            is True
        )
        assert (
            wlp.decide_keep_as_is(
                has_keeper=True,
                is_direct=False,
                has_hole=False,
                resumable=True,
                final_dtype="int6",
                kept_dtype="int8",
            )
            is False
        )

    def test_backend_plan_and_label(self) -> None:
        plan = wlp.select_backend_plan(
            has_gpu_factory=True,
            plan_half_kv=True,
            explicit_half_keys=None,
            shared_memory=True,
            kv_heads=8,
            heads=8,
            is_int8=True,
            plan_relaxed=True,
            has_relaxed_kernel=True,
            use_wide=True,
            has_tabled_blocks=False,
            wo_kind="ternary",
            wo_has_layers=False,
        )
        assert plan.use_gpu_wrapper is True
        assert plan.use_half_kv is True
        assert plan.use_relaxed_simd is True
        assert plan.use_wide_memory is True
        assert plan.label == "SIMD kernels, ternary, relaxed SIMD, 64-bit memory"

        blocks_label = wlp.format_cpu_backend_label(
            is_int8=True,
            has_tabled_blocks=True,
            wo_kind="int8",
            wo_has_layers=False,
            use_relaxed=False,
            use_wide=False,
        )
        assert blocks_label == "SIMD kernels, llama.cpp's blocks"

        f32_label = wlp.format_cpu_backend_label(
            is_int8=False,
            has_tabled_blocks=False,
            wo_kind="f32",
            wo_has_layers=False,
            use_relaxed=False,
            use_wide=True,
        )
        assert f32_label == "SIMD kernels, float32, 64-bit memory"

    def test_alone_verdict_and_key_kind(self) -> None:
        verdict = wlp.evaluate_alone_verdict(
            size_bytes=1e9,
            layer_weights=1e9,
            cpu_gbps=100.0,
            cpu_prompt_gmacs=100.0,
            gpu_step_ms=20.0,
            gpu_prompt_ms=20.0,
        )
        assert verdict.cpu_faster is True
        assert verdict.cpu_ms == pytest.approx(20.0)
        assert verdict.gpu_ms == pytest.approx(40.0)

        no_cpu = wlp.evaluate_alone_verdict(
            size_bytes=1e9,
            layer_weights=1e9,
            gpu_step_ms=20.0,
        )
        assert no_cpu.cpu_faster is False

        assert wlp.key_kind_of("ternary", is_blocks=True) == "ternary"
        assert wlp.key_kind_of("Q4_K", is_blocks=True) == "blocks"
        assert wlp.key_kind_of("int8", is_blocks=False) == "plain"

        assert (
            wlp.alone_verdict_holds(
                saved_key="k1",
                current_key="k1",
                saved_gbps=50.0,
                current_gbps=50.0,
                saved_prompt_gmacs=10.0,
                current_prompt_gmacs=10.0,
            )
            is True
        )
        assert (
            wlp.alone_verdict_holds(
                saved_key="k1",
                current_key="k2",
                saved_gbps=50.0,
                current_gbps=50.0,
                saved_prompt_gmacs=10.0,
                current_prompt_gmacs=10.0,
            )
            is False
        )


class TestStateMachines:
    def test_conversion_state_machine_happy_and_resume_paths(self) -> None:
        sm = wlp.ConversionStateMachine()
        assert sm.stage == "idle"
        assert sm.transition("probe_cache") == "probing_cache"
        assert sm.transition("cache_miss") == "downloading"
        assert sm.transition("begin_convert") == "converting"
        assert sm.transition("pause_partial", error_kind="fatal") == "paused_partial"
        assert sm.can_resume is True
        assert sm.transition("begin_convert") == "downloading"
        assert sm.transition("allocate") == "allocating"
        assert sm.transition("construct") == "constructing"
        assert sm.transition("persist") == "persisting"
        assert sm.transition("complete") == "ready"
        assert sm.can_resume is False
        assert sm.error_kind is None

    def test_conversion_state_machine_gpu_fallback_and_invalid(self) -> None:
        sm = wlp.ConversionStateMachine()
        sm.transition("probe_cache")
        assert (
            sm.transition("gpu_lost_reload_cpu", reason="device lost")
            == "loading_cpu_fallback"
        )
        assert sm.fallback_reason == "device lost"
        assert sm.transition("probe_cache") == "probing_cache"
        assert sm.transition("cache_hit") == "allocating"
        assert sm.transition("construct") == "constructing"
        assert sm.transition("complete") == "ready"

        with pytest.raises(ValueError, match="Invalid conversion transition"):
            sm.transition("cache_hit")

        assert sm.transition("reset") == "idle"
        assert sm.fallback_reason is None

    def test_gpu_side_state_machine_recovery_and_direct_loss(self) -> None:
        sm = wlp.GpuSideStateMachine(has_gpu_factory=True, max_recovery_attempts=2)
        assert sm.state == "initializing"
        assert sm.mark_ready() == "ready"
        assert sm.handle_device_lost("lost 1") == "recover"
        assert sm.state == "recovering"
        assert sm.recovery_attempts == 1
        assert sm.handle_device_lost("lost 2") == "recover"
        assert sm.recovery_attempts == 2
        assert sm.handle_device_lost("lost 3") == "fallback_cpu"
        assert sm.state == "cpu_fallback"
        assert sm.release() == "released"

        direct_sm = wlp.GpuSideStateMachine(has_gpu_factory=True, direct=True)
        assert direct_sm.mark_ready() == "ready"
        assert direct_sm.handle_device_lost("oom") == "reload_cpu"
        assert direct_sm.state == "lost_direct"

        disabled_sm = wlp.GpuSideStateMachine(has_gpu_factory=False)
        assert disabled_sm.state == "disabled"
        assert disabled_sm.start(unfit_reason="no gpu") == "disabled"


class TestRoutingAndClassification:
    def test_gpu_prompt_and_step_routing(self) -> None:
        assert (
            wlp.decide_gpu_prompt_block(
                gpu_on=False,
                forced_side=None,
                always=True,
                block_faster=True,
                recheck_gpu=False,
                written=0,
            )
            == wlp.DEFAULT_BATCH
        )
        assert (
            wlp.decide_gpu_prompt_block(
                gpu_on=True,
                forced_side=None,
                always=False,
                block_faster=True,
                recheck_gpu=False,
                written=0,
            )
            == wlp.DEFAULT_GPU_BLOCK
        )
        assert (
            wlp.decide_gpu_step_route(
                tokens_on=True,
                gpu_on=True,
                forced_side=None,
                always=False,
                searching_threads=True,
                token_recheck=None,
                step_faster=True,
            )
            == "cpu"
        )
        assert (
            wlp.decide_gpu_step_route(
                tokens_on=True,
                gpu_on=True,
                forced_side="gpu",
                always=False,
                searching_threads=True,
                token_recheck="cpu",
                step_faster=False,
            )
            == "gpu"
        )

    def test_kept_error_and_gpu_reply_actions(self) -> None:
        assert wlp.decide_kept_error_action(aborted=True, gpu_only_gone=False) == "rethrow"
        assert wlp.decide_kept_error_action(aborted=False, gpu_only_gone=True) == "rethrow"
        assert (
            wlp.decide_kept_error_action(aborted=False, gpu_only_gone=False)
            == "convert_fresh"
        )

        assert wlp.classify_gpu_reply(reply="stalled") == "stop_stalled"
        assert wlp.classify_gpu_reply(reply="failed") == "stop_failed"
        assert (
            wlp.classify_gpu_reply(reply="done", direct=True, not_finite_logits=True)
            == "throw_outside_vocab"
        )
        assert (
            wlp.classify_gpu_reply(reply="done", direct=False, not_finite_logits=True)
            == "stop_not_finite_logits"
        )
        assert (
            wlp.classify_gpu_reply(reply="done", sampled=0, requested=4)
            == "stop_sampled_few"
        )
        assert (
            wlp.classify_gpu_reply(reply="done", direct=False, staging_finite=False)
            == "stop_unfinite_keys"
        )
        assert wlp.classify_gpu_reply(reply="done", sampled=2, requested=4) == "accept"

    def test_split_gguf_routing(self) -> None:
        assert wlp.parse_split_gguf_filename("single.gguf") is None
        parsed = wlp.parse_split_gguf_filename("m-00002-of-00003.gguf")
        assert parsed is not None
        assert parsed.prefix == "m"
        assert parsed.shard_no == 2
        assert parsed.split_count == 3

        expected = (
            "m-00001-of-00003.gguf",
            "m-00002-of-00003.gguf",
            "m-00003-of-00003.gguf",
        )
        assert wlp.expected_split_gguf_shards("m-00002-of-00003.gguf") == expected
        assert wlp.validate_split_gguf_shards(list(reversed(expected))) == expected

        with pytest.raises(ValueError, match="Out-of-order"):
            wlp.validate_split_gguf_shards(list(reversed(expected)), require_order=True)

        route = wlp.resolve_split_gguf_plan(
            None,
            ["mmproj-00001-of-00002.gguf", expected[2], expected[0], expected[1]],
        )
        assert route.first_weight == expected[0]
        assert route.shards == expected

    def test_progress_and_error_classification(self) -> None:
        assert wlp.should_emit_progress(100, 50, 250, done_edge=True) is True
        assert wlp.should_emit_progress(100, 50, 250, done_edge=False) is False
        assert wlp.should_emit_progress(300, 50, 250, done_edge=False) is True

        assert wlp.compute_throughput_bps(500, 100, 1000, 0) is None
        assert wlp.compute_throughput_bps(2100, 100, 4100, 100) == pytest.approx(2000.0)
        assert wlp.should_persist_partial(5000, 0) is True
        assert wlp.should_pause_partial(aborted=False, has_keeper=True, done=10, total=20) is True
        assert wlp.should_pause_partial(aborted=True, has_keeper=True, done=10, total=20) is False

        assert wlp.classify_load_error("x", error_name="AbortError") == "abort"
        assert wlp.classify_load_error("x", gpu_only_gone=True) == "gpu_only_lost"
        assert (
            wlp.classify_load_error("16 GB at most") == "oom_browser_limit"
        )
        assert (
            wlp.classify_load_error("no 64-bit WebAssembly memory")
            == "oom_wasm32_unsupported"
        )
        assert (
            wlp.classify_load_error("SIMD kernels only") == "blocks_simd_only"
        )
        assert (
            wlp.classify_load_error("could not read what is kept") == "evicted_cache"
        )
        assert wlp.classify_load_error("boom") == "fatal"


class TestModuleHygieneAndUnifiedHelpers:
    def test_worker_load_plan_hygiene(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        assert "# pyright: ignore" not in source
        assert "# noqa" not in source
        tree = ast.parse(source, filename=str(MODULE_PATH))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert)
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("engine")

    def test_ts_unified_helpers_wired(self) -> None:
        alone_ts = (REPO_ROOT / "src/runtime/forward/alone.ts").read_text(encoding="utf-8")
        gpuside_ts = (REPO_ROOT / "src/runtime/forward/gpuside.ts").read_text(encoding="utf-8")
        engine_ts = (REPO_ROOT / "src/runtime/forward/engine.ts").read_text(encoding="utf-8")
        weights_ts = (REPO_ROOT / "src/runtime/worker/weights.ts").read_text(encoding="utf-8")
        convert_ts = (REPO_ROOT / "src/runtime/worker/convert.ts").read_text(encoding="utf-8")

        assert "export const normalizeDeviceMemoryGiB" in alone_ts
        assert "export function formatCpuBackendLabel" in alone_ts
        assert "function prepareGpuCall(" in gpuside_ts
        assert "function commitGpuStaging(" in gpuside_ts
        assert "formatCpuBackendLabel(" in engine_ts
        assert "export function destroyProxies(" in weights_ts
        assert "export async function runCleanup(" in weights_ts
        assert "export function stripTemplateOption(" in weights_ts
        assert "destroyProxies(" in convert_ts
        assert "runCleanup(" in convert_ts
        assert "stripTemplateOption(" in convert_ts
