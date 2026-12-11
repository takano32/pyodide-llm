"""T916: Unit & performance tests for JSON Schema grammar parser, logit mask, sampler hook, and /decide/ wiring."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pytest
from engine.decide import evaluate_decision, evaluate_decision_constrained
from engine.grammar import (
    JsonSchemaGrammar,
    SchemaError,
    VocabIndex,
    allowed_token_mask,
    schema_from_questions,
    validate_json_value,
    validate_schema,
)
from engine.sampler import NumpySampler, Sampling, apply_logit_mask


class _MockTokenizer:
    def __init__(self, vocab: list[str], eos_id: int) -> None:
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.eos_id = eos_id
        self.bos_id = 0

    def encode(self, text: str) -> list[int]:
        return [0]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids if 0 <= i < len(self.vocab))


class _RandomLogitsModel:
    """Mock model producing random logits over the vocabulary on every step."""

    def __init__(self, vocab: list[str], eos_id: int, seed: int = 0) -> None:
        self.tokenizer = _MockTokenizer(vocab, eos_id)
        self._rng = np.random.default_rng(seed)

    def forward(self, token: int, pos: int) -> np.ndarray:
        return self._rng.standard_normal(self.tokenizer.vocab_size).astype(np.float32)


def _build_json_vocab() -> tuple[list[str], int]:
    """Build a mixed single-char + multi-char BPE-style JSON vocabulary with an EOS token."""
    base_chars = list(' {}[]":,.-+0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_\\/')
    multi = [
        '{"',
        '":',
        '": ',
        '", "',
        'true',
        'false',
        'null',
        'Approve',
        ' refund',
        'Request',
        ' details',
        'Escalate',
        'high',
        'medium',
        'low',
        'yes',
        'no',
        'action',
        'priority',
        'tags',
        'meta',
        'note',
        'score',
        'approved',
        'count',
        'reason',
        '"},',
        '"}]}',
        '],',
        '[]',
        '{}',
        '0.5',
        '1.25',
        '42',
    ]
    seen: set[str] = set()
    vocab: list[str] = ["<bos>"]
    seen.add("<bos>")
    for tok in base_chars + multi:
        if tok not in seen:
            vocab.append(tok)
            seen.add(tok)
    eos_id = len(vocab)
    vocab.append("")  # EOS token emits no text
    return vocab, eos_id


def _sample_constrained(
    schema: dict[str, Any],
    vocab: list[str],
    eos_id: int,
    *,
    seed: int = 0,
    temperature: float = 0.8,
    max_tokens: int = 200,
    max_string_length: int | None = 12,
) -> tuple[str, Any, list[str]]:
    grammar = JsonSchemaGrammar(schema, max_string_length=max_string_length)
    index = VocabIndex(vocab, eos_token_id=eos_id)
    rng = np.random.default_rng(seed)
    logits_rng = np.random.default_rng(seed + 1000)

    state = grammar.initial_state()
    draw = NumpySampler().drawing(
        Sampling(temperature=temperature, topp=0.95),
        rng,
        logit_mask=lambda _h, _w: allowed_token_mask(grammar, state, index, eos_token_id=eos_id),
    )

    history = [0]
    written: list[int] = []
    pieces: list[str] = []

    for _ in range(max_tokens):
        logits = logits_rng.standard_normal(index.size).astype(np.float32)
        tok = draw(logits, history, written)
        if tok == eos_id:
            break
        history.append(tok)
        written.append(tok)
        piece = index.vocab[tok]
        pieces.append(piece)
        state = grammar.advance_text(state, piece)
        assert not state.is_dead(), f"Grammar reached dead state after {''.join(pieces)!r}"

    assert state.is_complete(), f"Grammar did not complete within {max_tokens} tokens: {''.join(pieces)!r}"
    text = "".join(pieces)
    parsed = json.loads(text)
    ok, errors = validate_json_value(parsed, schema)
    assert ok, f"Schema validation failed for {text!r}: {errors}"
    return text, parsed, errors


def test_complex_nested_schema_100_percent_parse_and_valid() -> None:
    """T916.3.1: Nested objects, arrays, enum, nullable (both forms), booleans, integers, numbers."""
    schema = {
        "type": "object",
        "required": ["action", "meta", "tags", "note", "alt_note"],
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["Approve refund", "Request details", "Escalate"]},
            "meta": {
                "type": "object",
                "required": ["priority", "approved", "count", "score"],
                "additionalProperties": False,
                "properties": {
                    "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                    "approved": {"type": "boolean"},
                    "count": {"type": "integer"},
                    "score": {"type": "number"},
                },
            },
            "tags": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": "string", "enum": ["billing", "vip", "fraud"]},
            },
            "note": {"type": "string", "nullable": True, "maxLength": 8},
            "alt_note": {"type": ["string", "null"], "maxLength": 6},
        },
    }
    vocab, eos_id = _build_json_vocab()
    # Add enum tokens so multi-char and single-char both work
    for extra in ("billing", "vip", "fraud", "alt_note"):
        if extra not in vocab:
            vocab.insert(eos_id, extra)
            eos_id += 1

    trials = 25
    saw_null = False
    saw_non_null = False
    for seed in range(trials):
        _text, parsed, _errors = _sample_constrained(schema, vocab, eos_id, seed=seed, max_tokens=260)
        assert parsed["action"] in {"Approve refund", "Request details", "Escalate"}
        assert isinstance(parsed["meta"]["approved"], bool)
        assert isinstance(parsed["meta"]["count"], int) and not isinstance(parsed["meta"]["count"], bool)
        assert isinstance(parsed["meta"]["score"], (int, float))
        assert 1 <= len(parsed["tags"]) <= 3
        if parsed["note"] is None or parsed["alt_note"] is None:
            saw_null = True
        if isinstance(parsed["note"], str) or isinstance(parsed["alt_note"], str):
            saw_non_null = True

    assert saw_null or saw_non_null


def test_anyof_and_root_primitives() -> None:
    """T916.3.1: Verify anyOf union and root-level number/boolean/null schemas."""
    vocab, eos_id = _build_json_vocab()
    anyof_schema = {
        "anyOf": [
            {"type": "integer"},
            {"type": "boolean"},
            {"type": "null"},
        ]
    }
    for seed in range(15):
        _text, parsed, _ = _sample_constrained(anyof_schema, vocab, eos_id, seed=seed, max_tokens=32)
        assert parsed is None or isinstance(parsed, (bool, int))


def test_invalid_schemas_raise_explicit_schema_error() -> None:
    """T916.3.2: Invalid schemas must raise SchemaError explicitly."""
    invalid_cases: list[Any] = [
        None,
        "string",
        {},
        {"type": "unknown_type"},
        {"type": []},
        {"type": "string", "enum": []},
        {"type": "object", "properties": "not-a-dict"},
        {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["missing"]},
        {"type": "array"},  # missing items
        {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 1},
        {"anyOf": []},
        {"type": "string", "nullable": "yes"},
    ]
    for bad in invalid_cases:
        with pytest.raises(SchemaError):
            validate_schema(bad)
        with pytest.raises(SchemaError):
            JsonSchemaGrammar(bad)  # type: ignore[arg-type]


def test_apply_logit_mask_rejects_all_masked_and_supports_additive() -> None:
    """T916.1.3: apply_logit_mask handles boolean and additive float masks and rejects all-masked."""
    logits = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    apply_logit_mask(logits, np.array([False, True, False, True], dtype=np.bool_))
    assert np.isneginf(logits[0]) and np.isneginf(logits[2])
    assert logits[1] == 2.0 and logits[3] == 4.0

    logits2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    apply_logit_mask(logits2, np.array([-np.inf, 0.0, -np.inf], dtype=np.float32))
    assert np.isneginf(logits2[0]) and logits2[1] == 2.0 and np.isneginf(logits2[2])

    with pytest.raises(ValueError, match="disallowed all tokens"):
        apply_logit_mask(np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.bool_))


def test_decide_constrained_wiring_and_invalid_schema_fallback() -> None:
    """T916.2.1 & T916.3.2: evaluate_decision grammar mode + explicit error + fallback."""
    vocab, eos_id = _build_json_vocab()
    model = _RandomLogitsModel(vocab, eos_id, seed=7)
    record = {
        "state": {"ticket": "Refund request after 14 days"},
        "questions": [
            {"name": "action", "type": "choice", "options": ["Approve refund", "Request details", "Escalate"]},
            {"name": "approved", "type": "noul"},
            {"name": "score", "type": "score"},
        ],
    }

    result = evaluate_decision(
        model,
        record,
        head_kind="grammar",
        sampling=Sampling(temperature=0.7, topp=0.95),
        rng=np.random.default_rng(42),
        max_tokens=160,
    )
    assert result["constraint_applied"] is True
    assert result["fallback_used"] is False
    assert result["valid"] is True, result["validation_errors"]
    assert result["parsed"]["action"] in {"Approve refund", "Request details", "Escalate"}
    assert result["parsed"]["approved"] in {"yes", "no"}
    assert isinstance(result["parsed"]["score"], (int, float))
    assert result["mask_overhead_ms_per_tok"] >= 0.0

    # Invalid schema without fallback raises SchemaError
    with pytest.raises(SchemaError):
        evaluate_decision(
            model,
            record,
            head_kind="grammar",
            json_schema={"type": "bogus"},
            fallback_unconstrained=False,
        )

    # Invalid schema with fallback_unconstrained=True falls back explicitly
    fb = evaluate_decision_constrained(
        model,
        record,
        json_schema={"type": "bogus"},
        fallback_unconstrained=True,
        max_tokens=12,
    )
    assert fb["constraint_applied"] is False
    assert fb["fallback_used"] is True
    assert fb["valid"] is False
    assert fb["fallback_reason"] is not None and "unsupported type" in fb["fallback_reason"]


def test_schema_from_questions_validation() -> None:
    schema = schema_from_questions(
        [
            {"name": "action", "type": "choice", "options": ["A", "B"]},
            {"name": "flag", "type": "noul", "nullable": True},
        ]
    )
    assert schema["required"] == ["action", "flag"]
    assert schema["properties"]["flag"]["nullable"] is True
    with pytest.raises(SchemaError):
        schema_from_questions([])
    with pytest.raises(SchemaError):
        schema_from_questions([{"name": "", "type": "choice"}])


def test_mask_generation_overhead_ms_per_tok() -> None:
    """T916.3.3: Measure per-token mask generation overhead on an 8192-token vocabulary."""
    base_vocab, _ = _build_json_vocab()
    # Expand to 8192 realistic subword tokens
    vocab = list(base_vocab)
    prefixes = list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-":,{}[]')
    idx = 0
    while len(vocab) < 8191:
        p = prefixes[idx % len(prefixes)]
        vocab.append(f"{p}tok{idx}")
        idx += 1
    eos_id = len(vocab)
    vocab.append("")
    assert len(vocab) == 8192

    schema = {
        "type": "object",
        "required": ["action", "priority", "score", "tags"],
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["Approve refund", "Request details", "Escalate"]},
            "priority": {"type": "string", "enum": ["high", "medium", "low"]},
            "score": {"type": "number"},
            "tags": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": ["yes", "no"]}},
        },
    }
    grammar = JsonSchemaGrammar(schema)
    index = VocabIndex(vocab, eos_token_id=eos_id)

    # Walk a full valid JSON sequence token-by-token and measure mask generation overhead
    sample_tokens = ['{"', "action", '": ', '"', "Approve", " refund", '", "', "priority", '": ', '"', "high", '", "', "score", '": ', "0.5", ', "', "tags", '": ', "[", '"', "yes", '"', "]", "}"]
    state = grammar.initial_state()
    rounds = 5
    total_ns = 0
    total_steps = 0
    for _ in range(rounds):
        state = grammar.initial_state()
        for piece in sample_tokens:
            t0 = time.perf_counter_ns()
            mask = allowed_token_mask(grammar, state, index, eos_token_id=eos_id)
            total_ns += time.perf_counter_ns() - t0
            total_steps += 1
            assert mask.any()
            state = grammar.advance_text(state, piece)
            assert not state.is_dead()

    ms_per_tok = (total_ns / 1_000_000.0) / total_steps
    print(f"[T916.3.3] vocab=8192 steps={total_steps} overhead={ms_per_tok:.3f} ms/tok")
    assert ms_per_tok < 5.0, f"Mask overhead too high: {ms_per_tok:.3f} ms/tok"
# ---------------------------------------------------------------------------
# T1266: oneOf, recursive $ref, minLength, pattern, and adversarial schema guards
# ---------------------------------------------------------------------------


def test_oneof_minlength_and_pattern_grammar_and_validation() -> None:
    schema = {
        "type": "object",
        "required": ["code", "payload"],
        "additionalProperties": False,
        "properties": {
            "code": {"type": "string", "minLength": 4, "maxLength": 8, "pattern": r"^[A-Z]{2}-\d{2,4}$"},
            "payload": {
                "oneOf": [
                    {"type": "integer"},
                    {"type": "string", "minLength": 2, "maxLength": 10},
                ]
            },
        },
    }
    grammar = JsonSchemaGrammar(schema)

    # Valid code + integer payload
    st_ok = grammar.advance_text(grammar.initial_state(), '{"code":"AB-12","payload":42}')
    assert st_ok.is_complete()
    ok, errs = validate_json_value({"code": "AB-12", "payload": 42}, schema)
    assert ok, errs

    # Valid code + string payload
    st_ok2 = grammar.advance_text(grammar.initial_state(), '{"code":"XY-999","payload":"ok"}')
    assert st_ok2.is_complete()

    # Too short for minLength -> closing quote rejected
    st_short = grammar.advance_text(grammar.initial_state(), '{"code":"AB"')
    assert st_short.is_dead()

    # Pattern mismatch -> closing quote rejected
    st_bad_pat = grammar.advance_text(grammar.initial_state(), '{"code":"ab-12"')
    assert st_bad_pat.is_dead()

    # oneOf ambiguity check in validate_json_value (matches 2 branches -> rejected)
    ambiguous = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
    ok_amb, errs_amb = validate_json_value(5, ambiguous)
    assert not ok_amb
    assert any("expected exactly 1" in e for e in errs_amb)


def test_recursive_ref_linked_list_and_adversarial_schema_guards() -> None:
    # Productive recursive $ref (Node -> optional nullable next: $ref Node)
    recursive_schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "required": ["val"],
                "additionalProperties": False,
                "properties": {
                    "val": {"type": "integer"},
                    "next": {"$ref": "#/$defs/Node", "nullable": True},
                },
            }
        },
        "$ref": "#/$defs/Node",
    }
    grammar = JsonSchemaGrammar(recursive_schema)
    nested_json = '{"val":1,"next":{"val":2,"next":{"val":3,"next":null}}}'
    st = grammar.advance_text(grammar.initial_state(), nested_json)
    assert st.is_complete()
    ok, errs = validate_json_value({"val": 1, "next": {"val": 2, "next": None}}, recursive_schema)
    assert ok, errs

    # Direct non-productive circular $ref must raise SchemaError (no RecursionError)
    with pytest.raises(SchemaError, match="circular"):
        JsonSchemaGrammar({"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"})

    # External $ref URL must be rejected
    with pytest.raises(SchemaError, match="local '#'"):
        JsonSchemaGrammar({"$ref": "https://example.com/evil.json"})

    # Unresolved $ref must be rejected
    with pytest.raises(SchemaError, match="unresolved"):
        JsonSchemaGrammar({"$ref": "#/$defs/Missing"})

    # ReDoS nested quantifier regex must be rejected
    with pytest.raises(SchemaError, match="ReDoS"):
        JsonSchemaGrammar({"type": "string", "pattern": "^(a+)+$"})

    # minLength > maxLength must be rejected
    with pytest.raises(SchemaError, match="minLength"):
        JsonSchemaGrammar({"type": "string", "minLength": 10, "maxLength": 5})

    # Excessive nesting depth (> 32) must be rejected cleanly
    deep: dict = {"type": "integer"}
    for _ in range(40):
        deep = {"type": "array", "items": deep}
    with pytest.raises(SchemaError, match="depth"):
        JsonSchemaGrammar(deep)
# ---------------------------------------------------------------------------
# T1267: 150K-256K vocabulary mask generation latency & bit-exactness
# ---------------------------------------------------------------------------


def test_mask_generation_150k_vocab_latency_and_exactness() -> None:
    """T1267: Verify 2-level prefix pruning + LRU cache stays fast on 151,936-token (Qwen3-scale) vocab."""
    base_vocab, _ = _build_json_vocab()
    vocab = list(base_vocab)
    prefixes = list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-":,{}[]\n\t')
    n_pref = len(prefixes)
    target_vocab = 151_936
    idx = 0
    while len(vocab) < target_vocab - 1:
        p0 = prefixes[idx % n_pref]
        p1 = prefixes[(idx // n_pref) % n_pref]
        vocab.append(f"{p0}{p1}t{idx}")
        idx += 1
    eos_id = len(vocab)
    vocab.append("")
    assert len(vocab) == target_vocab

    schema = {
        "type": "object",
        "required": ["action", "score"],
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["Approve refund", "Escalate"]},
            "score": {"type": "number"},
        },
    }
    grammar = JsonSchemaGrammar(schema)
    index = VocabIndex(vocab, eos_token_id=eos_id)

    sample_tokens = ['{"', "action", '": ', '"', "Approve", " refund", '", "', "score", '": ', "0.5", "}"]

    # Cold-cache latency (use_cache=False)
    state = grammar.initial_state()
    cold_ns = 0
    for piece in sample_tokens:
        t0 = time.perf_counter_ns()
        mask = allowed_token_mask(grammar, state, index, eos_token_id=eos_id, use_cache=False)
        cold_ns += time.perf_counter_ns() - t0
        assert mask.any()
        # Bit-exact check on a sample of tokens
        for tid in range(0, min(64, len(vocab))):
            tok = vocab[tid]
            expected = (tid == eos_id and state.is_complete()) or (
                bool(tok) and not grammar.advance_text(state, tok).is_dead()
            )
            assert bool(mask[tid]) == expected
        state = grammar.advance_text(state, piece)
        assert not state.is_dead()

    cold_ms = (cold_ns / 1_000_000.0) / len(sample_tokens)

    # Warm-cache latency
    state = grammar.initial_state()
    for piece in sample_tokens:
        allowed_token_mask(grammar, state, index, eos_token_id=eos_id, use_cache=True)
        state = grammar.advance_text(state, piece)

    warm_ns = 0
    state = grammar.initial_state()
    for piece in sample_tokens:
        t0 = time.perf_counter_ns()
        mask = allowed_token_mask(grammar, state, index, eos_token_id=eos_id, use_cache=True)
        warm_ns += time.perf_counter_ns() - t0
        assert mask.any()
        state = grammar.advance_text(state, piece)

    warm_ms = (warm_ns / 1_000_000.0) / len(sample_tokens)
    print(f"[T1267] vocab={target_vocab} cold={cold_ms:.3f} ms/tok warm={warm_ms:.4f} ms/tok")
    assert cold_ms < 25.0, f"Cold 150K mask overhead too high: {cold_ms:.3f} ms/tok"
    assert warm_ms < 1.0, f"Warm 150K mask overhead too high: {warm_ms:.4f} ms/tok"
