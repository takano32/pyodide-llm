"""T698 / T916: Unified structured decision evaluation with JointSchemaHead, PointerHead, and JSON Schema grammar sampling."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from engine.grammar import (
    JsonSchemaGrammar,
    SchemaError,
    VocabIndex,
    allowed_token_mask,
    schema_from_questions,
    validate_json_value,
)
from engine.joint_head import JointSchemaHead
from engine.pointer_head import PointerHead, predict_decision
from engine.sampler import NumpySampler, Sampling
from engine.schema_record import encode_record, option_rows


def _extract_vocab_index(tokenizer) -> VocabIndex:
    """Build a VocabIndex from any tokenizer exposing vocab/id_to_token/decode."""
    eos_id = getattr(tokenizer, "eos_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    raw_vocab = getattr(tokenizer, "vocab", None)
    if isinstance(raw_vocab, (list, tuple)):
        return VocabIndex(raw_vocab, eos_token_id=eos_id)
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if isinstance(vocab_size, int) and vocab_size > 0:
        if hasattr(tokenizer, "id_to_token"):
            pieces = [str(tokenizer.id_to_token(i)) for i in range(vocab_size)]
            return VocabIndex(pieces, eos_token_id=eos_id)
        if hasattr(tokenizer, "decode"):
            pieces = [str(tokenizer.decode([i])) for i in range(vocab_size)]
            return VocabIndex(pieces, eos_token_id=eos_id)
    raise ValueError("tokenizer must expose vocab list, id_to_token(), or decode() with vocab_size")


def _encode_prompt(tokenizer, record: dict[str, Any]) -> list[int]:
    if hasattr(tokenizer, "encode"):
        prompt = json.dumps(record, ensure_ascii=False, sort_keys=True)
        ids = tokenizer.encode(prompt)
        if ids:
            return [int(t) for t in ids]
    bos = getattr(tokenizer, "bos_id", 0)
    return [int(bos) if bos is not None else 0]


def _next_logits(model, token: int, pos: int) -> np.ndarray:
    if hasattr(model, "forward"):
        out = model.forward(int(token), pos)
    elif callable(model):
        out = model(int(token), pos)
    else:
        raise TypeError("model must implement forward(token, pos) or be callable")
    return np.array(out, dtype=np.float32, copy=True)


def evaluate_decision_constrained(
    model,
    record: dict[str, Any],
    *,
    json_schema: dict[str, Any] | None = None,
    sampling: Sampling | None = None,
    rng: np.random.Generator | None = None,
    max_tokens: int = 256,
    fallback_unconstrained: bool = False,
) -> dict[str, Any]:
    """Run JSON Schema constrained sampling for a /decide/ record using grammar.py + sampler.py."""
    try:
        schema = json_schema if json_schema is not None else schema_from_questions(record.get("questions", []))
        grammar = JsonSchemaGrammar(schema)
    except SchemaError as exc:
        if not fallback_unconstrained:
            raise
        return _run_unconstrained_fallback(
            model,
            record,
            reason=str(exc),
            sampling=sampling,
            rng=rng,
            max_tokens=max_tokens,
        )

    tokenizer = model.tokenizer
    vocab_index = _extract_vocab_index(tokenizer)
    eos_id = vocab_index.eos_token_id

    active_sampling = sampling if sampling is not None else Sampling(temperature=0.0)
    active_rng = rng if rng is not None else np.random.default_rng(0)

    state = grammar.initial_state()
    mask_time_ns = 0
    mask_calls = 0

    def logit_mask(_history, _written):
        nonlocal mask_time_ns, mask_calls
        t0 = time.perf_counter_ns()
        mask = allowed_token_mask(grammar, state, vocab_index, eos_token_id=eos_id)
        mask_time_ns += time.perf_counter_ns() - t0
        mask_calls += 1
        return mask

    draw = NumpySampler().drawing(active_sampling, active_rng, logit_mask=logit_mask)
    prompt_ids = _encode_prompt(tokenizer, record)
    history = list(prompt_ids)
    written: list[int] = []

    pos = 0
    logits = np.empty(vocab_index.size, dtype=np.float32)
    for tok in prompt_ids:
        logits = _next_logits(model, tok, pos)
        pos += 1

    pieces: list[str] = []
    for _ in range(max_tokens):
        if state.is_complete() and eos_id is None:
            break
        token_id = draw(logits, history, written)
        if eos_id is not None and token_id == eos_id:
            break
        history.append(token_id)
        written.append(token_id)
        piece = vocab_index.vocab[token_id]
        pieces.append(piece)
        state = grammar.advance_text(state, piece)
        if state.is_dead():
            break
        if state.is_complete() and eos_id is None:
            break
        logits = _next_logits(model, token_id, pos)
        pos += 1

    text = "".join(pieces)
    parsed: Any = None
    valid = False
    errors: list[str] = []
    try:
        parsed = json.loads(text)
        valid, errors = validate_json_value(parsed, schema)
    except json.JSONDecodeError as exc:
        errors = [f"JSONDecodeError: {exc}"]

    overhead_ms = (mask_time_ns / 1_000_000.0) / max(mask_calls, 1)
    return {
        "head_kind": "grammar",
        "constraint_applied": True,
        "fallback_used": False,
        "fallback_reason": None,
        "schema": schema,
        "text": text,
        "parsed": parsed,
        "valid": valid,
        "validation_errors": errors,
        "tokens_generated": len(written),
        "mask_overhead_ms_per_tok": overhead_ms,
    }


def _run_unconstrained_fallback(
    model,
    record: dict[str, Any],
    *,
    reason: str,
    sampling: Sampling | None,
    rng: np.random.Generator | None,
    max_tokens: int,
) -> dict[str, Any]:
    tokenizer = model.tokenizer
    vocab_index = _extract_vocab_index(tokenizer)
    eos_id = vocab_index.eos_token_id
    active_sampling = sampling if sampling is not None else Sampling(temperature=0.0)
    active_rng = rng if rng is not None else np.random.default_rng(0)
    draw = NumpySampler().drawing(active_sampling, active_rng)

    prompt_ids = _encode_prompt(tokenizer, record)
    history = list(prompt_ids)
    written: list[int] = []
    pos = 0
    logits = np.empty(vocab_index.size, dtype=np.float32)
    for tok in prompt_ids:
        logits = _next_logits(model, tok, pos)
        pos += 1

    pieces: list[str] = []
    for _ in range(min(max_tokens, 64)):
        token_id = draw(logits, history, written)
        if eos_id is not None and token_id == eos_id:
            break
        history.append(token_id)
        written.append(token_id)
        pieces.append(vocab_index.vocab[token_id])
        logits = _next_logits(model, token_id, pos)
        pos += 1

    text = "".join(pieces)
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    return {
        "head_kind": "grammar",
        "constraint_applied": False,
        "fallback_used": True,
        "fallback_reason": reason,
        "schema": None,
        "text": text,
        "parsed": parsed,
        "valid": False,
        "validation_errors": [reason],
        "tokens_generated": len(written),
        "mask_overhead_ms_per_tok": 0.0,
    }


def evaluate_decision(
    model,
    record: dict,
    *,
    head_kind: str = "joint",
    head=None,
    head_bytes: bytes | bytearray | memoryview | None = None,
    head_config: dict | None = None,
    temperature: float = 1.0,
    enforce_schema: bool = False,
    json_schema: dict[str, Any] | None = None,
    sampling: Sampling | None = None,
    rng: np.random.Generator | None = None,
    max_tokens: int = 256,
    fallback_unconstrained: bool = False,
) -> dict:
    """Evaluate a typed decision record using JointSchemaHead, PointerHead, or JSON Schema constrained sampling."""
    if enforce_schema or head_kind == "grammar":
        active_sampling = sampling if sampling is not None else Sampling(temperature=temperature)
        return evaluate_decision_constrained(
            model,
            record,
            json_schema=json_schema,
            sampling=active_sampling,
            rng=rng,
            max_tokens=max_tokens,
            fallback_unconstrained=fallback_unconstrained,
        )

    if head_kind == "pointer":
        ptr_head = head if head is not None else PointerHead.from_safetensors(head_bytes)
        return predict_decision(model, model.tokenizer, ptr_head, record, temperature=temperature)

    if head_kind != "joint":
        raise ValueError(f"Unknown decision head_kind: {head_kind!r}")

    joint_head = head if head is not None else JointSchemaHead.from_safetensors(head_bytes, head_config or {})
    encoded = encode_record(model.tokenizer, record)
    if hasattr(model, "hidden_states"):
        hidden_states = np.asarray(model.hidden_states(encoded.input_ids, pos=0), dtype=np.float32)
    elif hasattr(model, "forward_hidden"):
        hidden_states = np.stack(
            [np.asarray(model.forward_hidden(int(tok), pos), dtype=np.float32) for pos, tok in enumerate(encoded.input_ids)],
            axis=0,
        )
    else:
        hidden_states = np.stack(
            [
                np.asarray(model.forward(int(tok), pos, need_logits=False, return_hidden=True), dtype=np.float32)
                for pos, tok in enumerate(encoded.input_ids)
            ],
            axis=0,
        )
    output_emb = getattr(model, "output_embedding", None)
    if output_emb is None:
        output_emb = model if (hasattr(model, "embedding") and hasattr(model, "wcls")) else model.weights.token_embedding_table
    lexical = option_rows(output_emb, encoded)
    return joint_head.probabilities(hidden_states, encoded, lexical)
