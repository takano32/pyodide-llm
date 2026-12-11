"""T1205: Unit tests lifting coverage for lowest-coverage src/python/engine/ modules."""

from __future__ import annotations

import json
import math
import struct

import numpy as np
import pytest
from engine.arch_setup import (
    can_rewind_rwkv7_position,
    chunked_attention_start,
    dequantize_ple_row,
    estimate_rwkv7_memory,
    ngram_bucket,
    nope_temperature_scale,
    plan_ergo_routing,
    plan_gated_residual,
    plan_mla_cache,
    ple_row_stride,
    should_use_sparse_attn_gpu,
)
from engine.benchmark_check import (
    max_relative_error,
    plan_benchmark_sections,
    verify_float16_roundtrip,
    verify_layer_output,
    verify_sampler_step,
    verify_ternary_packing,
)
from engine.benchmark_report import (
    aggregate_benchmark_runs,
    format_benchmark_markdown,
    quick_mode_budget_ok,
    summarize_samples,
)
from engine.sampler_cpu import (
    argmax_like_cpu,
    finite_like_cpu,
    penalize_like_cpu,
    sample_like_cpu,
    walk_like_cpu,
)
from engine.sentence_stream import SentenceStreamSplitter, strip_for_speech
from engine.storage_plan import (
    KeptPlacement,
    classify_failure,
    classify_model_source_kind,
    find_expired_partials,
    is_of_this_build,
    plan_kept_placement,
)
from engine.structured_doc_glossary import (
    apply_glossary_post,
    format_glossary_prompt,
    parse_glossary,
    pre_replace_glossary,
)
from engine.ui_panels import (
    build_openai_chat_request,
    build_support_report,
    export_history_json,
    sanitize_display_text,
    sanitize_href,
    validate_checkpoint_transfer_manifest,
)
from engine.worker_rpc import WorkerRpcController

# ---------------------------------------------------------------------------
# sampler_cpu.py
# ---------------------------------------------------------------------------


def test_sampler_cpu_penalize_and_argmax_and_finite() -> None:
    logits = np.array([2.0, -1.5, 0.5, 4.0], dtype=np.float32)
    # No-op when penalty == 1.0 and presence == 0.0
    same = penalize_like_cpu(logits, [0, 1], penalty=1.0, presence=0.0)
    assert same is logits

    # Repetition + presence penalty with written slice
    out = penalize_like_cpu(logits.copy(), [0, 1, 3], penalty=2.0, presence=0.5, written=1)
    assert math.isclose(float(out[0]), 1.0, rel_tol=1e-5)  # positive divided by 2.0, not in written
    assert math.isclose(float(out[1]), -3.0, rel_tol=1e-5)  # negative multiplied by 2.0
    assert math.isclose(float(out[3]), 1.5, rel_tol=1e-5)  # 4.0/2.0 - 0.5

    # Presence-only (penalty == 1.0, presence > 0.0)
    out2 = penalize_like_cpu(logits.copy(), [2], penalty=1.0, presence=0.25)
    assert math.isclose(float(out2[2]), 0.25, rel_tol=1e-5)

    assert argmax_like_cpu([math.nan, -1.0, 3.0, 3.0]) == 2
    assert finite_like_cpu([1.0, -2.0]) == [1.0, -2.0]
    with pytest.raises(ValueError, match="not finite"):
        finite_like_cpu([1.0, math.nan])
    with pytest.raises(ValueError, match="not finite"):
        finite_like_cpu([-math.inf, -math.inf])


def test_sampler_cpu_walk_and_sample() -> None:
    logits = np.array([1.0, 3.0, 2.0, 0.5, -100.0, 0.1], dtype=np.float32)
    assert sample_like_cpu(logits, temperature=0.0, topp=1.0, random_value=0.5) == 1

    # Nucleus + topk + minp path
    walk = walk_like_cpu(logits, temperature=0.8, topp=0.9, topk=3, minp=0.05)
    assert walk["tokens"][0] == 1
    assert walk["mass"] > 0.0
    assert sample_like_cpu(logits, temperature=0.8, topp=0.9, random_value=0.0, topk=3, minp=0.05) == 1
    assert sample_like_cpu(logits, temperature=0.8, topp=0.9, random_value=1.0, topk=3, minp=0.05) == walk["tokens"][-1]

    # minp-only path (no nucleus, no topk)
    walk_minp = walk_like_cpu(logits, temperature=1.0, topp=1.0, topk=0, minp=0.2)
    assert 1 in walk_minp["tokens"]
    assert 4 not in walk_minp["tokens"]


# ---------------------------------------------------------------------------
# arch_setup.py
# ---------------------------------------------------------------------------


def test_arch_setup_planners_and_ple() -> None:
    assert nope_temperature_scale(0) == 1.0
    assert nope_temperature_scale(16384) > 1.0
    assert chunked_attention_start(100, 0) == 0
    assert chunked_attention_start(250, 128) == 128

    mem = estimate_rwkv7_memory(layers=12, heads=8, head_dim=64, dim=512, seq_len=8192)
    assert mem["total_state_bytes"] > 0
    assert mem["savings_bytes"] > 0

    assert can_rewind_rwkv7_position(10, 10, False) is True
    assert can_rewind_rwkv7_position(0, 10, False) is True
    assert can_rewind_rwkv7_position(5, 10, True) is True
    assert can_rewind_rwkv7_position(5, 10, False) is False
    assert can_rewind_rwkv7_position(12, 10, True) is False

    mla = plan_mla_cache(layers=4, seq_len=128, kv_lora_rank=64, qk_rope_head_dim=32)
    assert mla == {"row_dim": 96, "bytes_per_layer": 128 * 96 * 2, "total_bytes": 4 * 128 * 96 * 2}

    assert should_use_sparse_attn_gpu(seq_len=4096, block_size=64, top_blocks=8, has_webgpu=False)["reason"] == "no_webgpu"
    assert should_use_sparse_attn_gpu(seq_len=512, block_size=64, top_blocks=4, has_webgpu=True)["reason"] == "short_sequence"
    assert should_use_sparse_attn_gpu(seq_len=2048, block_size=128, top_blocks=4, has_webgpu=True)["reason"] == "few_blocks"
    assert should_use_sparse_attn_gpu(seq_len=4096, block_size=64, top_blocks=40, has_webgpu=True)["reason"] == "dense_enough"
    good = should_use_sparse_attn_gpu(seq_len=4096, block_size=64, top_blocks=8, has_webgpu=True)
    assert good["use_gpu"] is True and good["num_blocks"] == 64

    assert plan_ergo_routing([], 2) == {"indices": [], "weights": []}
    routed = plan_ergo_routing([0.1, 2.0, 1.0, -0.5], top_k=2)
    assert routed["indices"] == [1, 2]
    assert math.isclose(sum(routed["weights"]), 1.0, rel_tol=1e-5)

    assert plan_gated_residual(num_streams=4, dim=16)["stream_bytes_f32"] == 256
    with pytest.raises(ValueError, match="positive"):
        plan_gated_residual(num_streams=0, dim=16)

    assert 0 <= ngram_bucket([10, 20, 30], 2, 1024) < 1024
    with pytest.raises(ValueError, match="positive"):
        ngram_bucket([1], 1, 0)

    assert ple_row_stride(8, "int8") == 12
    assert ple_row_stride(5, "int4") == 7
    with pytest.raises(ValueError, match="Unsupported PLE quant"):
        ple_row_stride(8, "fp8")

    # int8 PLE row
    raw_i8 = struct.pack("<f", 0.5) + bytes(np.array([2, -4, 6, -8], dtype=np.int8).view(np.uint8).tobytes())
    np.testing.assert_allclose(dequantize_ple_row(raw_i8, 4, "int8"), [1.0, -2.0, 3.0, -4.0])
    # int4 PLE row (lo=2, hi=-3 -> 0xD2; lo=-1 -> 0x0F)
    raw_i4 = struct.pack("<f", 2.0) + bytes([0xD2, 0x0F])
    np.testing.assert_allclose(dequantize_ple_row(raw_i4, 3, "int4"), [4.0, -6.0, -2.0])
    with pytest.raises(ValueError, match="Unsupported PLE quant"):
        dequantize_ple_row(raw_i8, 4, "fp8")


# ---------------------------------------------------------------------------
# storage_plan.py
# ---------------------------------------------------------------------------


def test_storage_plan_all_branches() -> None:
    assert is_of_this_build("https://example.com/app/_astro/x.js", "https://example.com") is True
    assert is_of_this_build("https://other.com/_astro/x.js", "https://example.com") is False
    assert is_of_this_build("/relative/_astro/x.js", "https://example.com") is False

    assert classify_failure(kind="late", message="timeout") == {"kind": "late", "message": "timeout", "retryable": True}
    assert classify_failure(aborted=True)["kind"] == "cut-short"
    assert classify_failure(status=404)["kind"] == "refused"
    assert classify_failure(status=503)["retryable"] is True
    assert classify_failure(status=429)["retryable"] is True
    assert classify_failure(message="WebAssembly OOM allocation failed")["kind"] == "memory"
    assert classify_failure(message="unexpected")["kind"] == "runtime"

    assert plan_kept_placement(model_bytes=0, opfs_available=True, cache_available=True, quota_remaining=100) == KeptPlacement("none", "invalid_size")
    assert plan_kept_placement(model_bytes=10, opfs_available=False, cache_available=False, quota_remaining=100) == KeptPlacement("none", "no_storage_backend")
    assert plan_kept_placement(model_bytes=50, opfs_available=True, cache_available=True, quota_remaining=100) == KeptPlacement("opfs", "fits_quota")
    evicted = plan_kept_placement(
        model_bytes=100,
        opfs_available=False,
        cache_available=True,
        quota_remaining=20,
        existing_entries=[
            {"key": "pinned", "bytes": 90, "last_used_ms": 1, "pinned": True},
            {"key": "old", "bytes": 50, "last_used_ms": 2},
            {"key": "newer", "bytes": 40, "last_used_ms": 3},
        ],
    )
    assert evicted == KeptPlacement("cache", "fits_after_lru_eviction", ("old", "newer"))
    too_big = plan_kept_placement(
        model_bytes=500,
        opfs_available=True,
        cache_available=True,
        quota_remaining=10,
        existing_entries=[{"key": "a", "bytes": 20, "last_used_ms": 1}],
    )
    assert too_big == KeptPlacement("none", "exceeds_quota_even_after_eviction")

    assert find_expired_partials([{"key": "a", "updated_ms": 10}, {"key": "b", "updated_ms": 95}], now_ms=100, ttl_ms=50) == ["a"]

    assert classify_model_source_kind({"translation": True}) == "translation"
    assert classify_model_source_kind({"hf": {"files": ["a"]}}) == "local-folder"
    assert classify_model_source_kind({"hf": {"repo": "org/model"}}) == "huggingface"
    assert classify_model_source_kind({"files": ["w", "t"]}) == "two-files"
    assert classify_model_source_kind({"urls": ["u1", "u2"]}) == "two-urls"
    assert classify_model_source_kind({}) == "site-checkpoint"


# ---------------------------------------------------------------------------
# worker_rpc.py
# ---------------------------------------------------------------------------


def test_worker_rpc_controller() -> None:
    ctrl = WorkerRpcController()
    with pytest.raises(ValueError, match="Unsupported"):
        ctrl.register("bogus", lambda _m, _e: {})

    assert ctrl.dispatch({"type": "unknown"})["type"] == "error"
    assert ctrl.dispatch({"type": "generate"})["type"] == "error"

    # Default load + ack + stop
    queued = ctrl.dispatch({"type": "load", "model": {"id": "m1"}})
    assert queued["type"] == "status" and "m1" in queued["text"]
    assert ctrl.dispatch({"type": "reset"})["type"] == "ack"
    assert ctrl.dispatch({"type": "stop"})["type"] == "stopped"

    # Registered handlers + ready -> generate lifecycle
    ctrl.register("load", lambda m, ep: {"type": "custom_load", "epoch": ep, "id": m["model"]["id"]})
    ctrl.register("threads", lambda _m, ep: {"type": "threads_ok", "epoch": ep})
    res = ctrl.dispatch({"type": "load", "model": {"id": "m2"}})
    assert res["type"] == "custom_load"
    ctrl.lifecycle.mark_ready(res["epoch"])
    assert ctrl.dispatch({"type": "generate"})["type"] == "done"

    ctrl.register("generate", lambda _m, ep: {"type": "gen_ok", "epoch": ep})
    assert ctrl.dispatch({"type": "generate"})["type"] == "gen_ok"
    assert ctrl.lifecycle.state == "ready"
    assert ctrl.dispatch({"type": "threads"})["type"] == "threads_ok"


# ---------------------------------------------------------------------------
# benchmark_report.py & benchmark_check.py
# ---------------------------------------------------------------------------


def test_benchmark_report_and_check() -> None:
    assert summarize_samples([]) == {"median": 0.0, "min": 0.0, "max": 0.0, "spread": 0.0}
    stats = summarize_samples([10.0, 12.0, 14.0])
    assert stats["median"] == 12.0 and stats["min"] == 10.0 and stats["max"] == 14.0
    assert quick_mode_budget_ok(256) is True
    assert quick_mode_budget_ok(1024) is False

    agg = aggregate_benchmark_runs(
        "quick",
        [{"section": "cpu", "name": "q4", "tok_s": 12.5, "ms": 80.0, "ok": True}, {"name": "fallback", "ok": False}],
    )
    assert agg["section_count"] == 2 and agg["row_count"] == 2
    md = format_benchmark_markdown(agg)
    assert "# Benchmark Report (quick)" in md
    assert "| q4 | 12.50 | 80.00 | pass |" in md
    assert "| fallback | - | - | fail |" in md

    assert max_relative_error(np.array([]), np.array([])) == 0.0
    assert math.isinf(max_relative_error(np.array([math.nan]), np.array([1.0])))
    with pytest.raises(ValueError, match="Shape mismatch"):
        max_relative_error(np.array([1.0]), np.array([1.0, 2.0]))

    assert verify_layer_output(np.array([1.0, 2.0]), np.array([1.0001, 2.0]))["ok"] is True
    assert verify_ternary_packing([-1, 0, 1, -1, 1]) == {"ok": True, "packed_bytes": 2, "count": 5}
    with pytest.raises(ValueError, match="Ternary"):
        verify_ternary_packing([2])
    assert verify_float16_roundtrip(np.array([1.0, -2.5, 0.25], dtype=np.float32))["ok"] is True

    logits = np.array([1.0, 3.0, 2.9999], dtype=np.float32)
    assert verify_sampler_step(logits, gpu_token=1, history=[], temperature=0.0, topp=1.0, random_value=0.0)["exact"] is True
    assert verify_sampler_step(logits, gpu_token=2, history=[], temperature=0.0, topp=1.0, random_value=0.0)["ok"] is False
    # Stochastic boundary fallback check
    step = verify_sampler_step(logits, gpu_token=2, history=[], temperature=1.0, topp=1.0, random_value=0.0, edge=0.0)
    assert step["exact"] is False

    assert plan_benchmark_sections("quick", has_webgpu=True) == ["device", "cpu", "gpu"]
    assert plan_benchmark_sections("quick", has_webgpu=False) == ["device", "cpu"]
    assert plan_benchmark_sections("gpu", has_webgpu=True) == ["device", "gpu", "gpu-check"]
    assert plan_benchmark_sections("gpu", has_webgpu=False) == ["device"]
    assert "gpu-check" in plan_benchmark_sections("everything", has_webgpu=True)
    with pytest.raises(ValueError, match="Unknown benchmark mode"):
        plan_benchmark_sections("invalid", has_webgpu=True)


# ---------------------------------------------------------------------------
# ui_panels.py
# ---------------------------------------------------------------------------


def test_ui_panels_sanitization_and_payloads() -> None:
    assert sanitize_display_text('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    assert sanitize_href("javascript:alert(1)") == "#"
    assert sanitize_href("  data:text/html,<svg>") == "#"
    assert sanitize_href("") == "#"
    assert sanitize_href("https://example.com/a") == "https://example.com/a"

    rep = build_support_report(
        model_id="<b>m</b>",
        backend="webgpu",
        pyodide_version="0.27",
        user_agent="UA",
        error="err",
        timings_ms={"load": 12.345},
    )
    assert rep["model_id"] == "&lt;b&gt;m&lt;/b&gt;"
    assert rep["timings_ms"] == {"load": 12.35}

    req = build_openai_chat_request(model="m", messages=[{"role": "user", "content": "hi"}], temperature=9.0, max_tokens=0)
    assert req["temperature"] == 2.0 and req["max_tokens"] == 1

    exported = json.loads(export_history_json([{"id": 1}], presets=[{"name": "p"}]))
    assert exported["version"] == 1 and len(exported["conversations"]) == 1

    valid = validate_checkpoint_transfer_manifest({"model_id": "m", "dtype": "q4", "total_bytes": 1024})
    assert valid["shards"] == 1
    with pytest.raises(ValueError, match="Missing"):
        validate_checkpoint_transfer_manifest({"model_id": "m"})
    with pytest.raises(ValueError, match="positive"):
        validate_checkpoint_transfer_manifest({"model_id": "m", "dtype": "q4", "total_bytes": 0})


# ---------------------------------------------------------------------------
# sentence_stream.py
# ---------------------------------------------------------------------------


def test_sentence_stream_splitter() -> None:
    assert strip_for_speech("# Title\n> **Bold** [link](https://example.com) `code` ```py\nx=1\n```") == "Title\nBold link code"

    sp = SentenceStreamSplitter()
    assert sp.push("") == []
    # Abbreviations, decimals, ellipses, quotes, parentheses, and Japanese terminators
    out = sp.push('Dr. Smith paid 3.14 USD... "Wait." (Note.) Next sentence! 日本語です。')
    assert out == ['Dr. Smith paid 3.14 USD... "Wait." (Note.) Next sentence!', "日本語です。"]

    # Code fence spanning chunks + newline split + flush + reset
    assert sp.push("Intro\nBefore ```python\nprint(1)\n") == ["Intro", "Before"]
    assert sp.push("``` After.") == []
    assert sp.flush() == ["After."]
    # Unclosed code fence discarded on flush
    sp.push("```unclosed")
    assert sp.flush() == []
    sp.reset()
    assert sp.flush() == []


# ---------------------------------------------------------------------------
# structured_doc_glossary.py
# ---------------------------------------------------------------------------


def test_structured_doc_glossary() -> None:
    assert parse_glossary("") == []
    assert parse_glossary("# only comment\n") == []
    assert parse_glossary("source,target\nAI,人工知能\nbadrow\nGPU,GPU\n") == [("AI", "人工知能"), ("GPU", "GPU")]
    assert parse_glossary("foo\tbar\nbaz\tqux\n") == [("foo", "bar"), ("baz", "qux")]
    assert parse_glossary("alpha => アルファ\nbeta → ベータ\ngamma = ガンマ\nnosep\n") == [
        ("alpha", "アルファ"),
        ("beta", "ベータ"),
        ("gamma", "ガンマ"),
    ]

    assert format_glossary_prompt([]) == ""
    assert "- AI => 人工知能" in format_glossary_prompt([("AI", "人工知能")])

    pairs = [("AI", "人工知能"), ("AI agent", "AIエージェント")]
    masked, mapping, hits = pre_replace_glossary("WAIT for AI agent and AI!", pairs)
    assert hits == 2
    assert "WAIT" in masked
    assert set(mapping.values()) == {"AIエージェント", "人工知能"}
    # Empty inputs
    assert pre_replace_glossary("", pairs) == ("", {}, 0)

    post, post_hits = apply_glossary_post("WAIT for AI agent and AI!", [("AI", "人工知能"), ("AI agent", "自律エージェント")])
    assert post_hits == 2 and post == "WAIT for 自律エージェント and 人工知能!"
    assert apply_glossary_post("hello", []) == ("hello", 0)
