"""T698 / T916: Unified structured decision evaluation with JointSchemaHead, PointerHead, and JSON Schema grammar sampling."""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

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


def _extract_vocab_index(tokenizer: Any) -> VocabIndex:
    """Build a VocabIndex from any tokenizer exposing vocab/id_to_token/decode."""
    eos_id = getattr(tokenizer, "eos_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    raw_vocab = getattr(tokenizer, "vocab", None)
    if isinstance(raw_vocab, (list, tuple)):
        return VocabIndex(list(cast(list[Any] | tuple[Any, ...], raw_vocab)), eos_token_id=eos_id)
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if isinstance(vocab_size, int) and vocab_size > 0:
        if hasattr(tokenizer, "id_to_token"):
            pieces = [str(tokenizer.id_to_token(i)) for i in range(vocab_size)]
            return VocabIndex(pieces, eos_token_id=eos_id)
        if hasattr(tokenizer, "decode"):
            pieces = [str(tokenizer.decode([i])) for i in range(vocab_size)]
            return VocabIndex(pieces, eos_token_id=eos_id)
    raise ValueError("tokenizer must expose vocab list, id_to_token(), or decode() with vocab_size")


def _encode_prompt(tokenizer: Any, record: dict[str, Any]) -> list[int]:
    if hasattr(tokenizer, "encode"):
        prompt = json.dumps(record, ensure_ascii=False, sort_keys=True)
        ids = tokenizer.encode(prompt)
        if ids:
            return [int(t) for t in ids]
    bos = getattr(tokenizer, "bos_id", 0)
    return [int(bos) if bos is not None else 0]


def _next_logits(model: Any, token: int, pos: int) -> NDArray[np.float32]:
    if hasattr(model, "forward"):
        out = model.forward(int(token), pos)
    elif callable(model):
        out = model(int(token), pos)
    else:
        raise TypeError("model must implement forward(token, pos) or be callable")
    return np.array(out, dtype=np.float32, copy=True)


def evaluate_decision_constrained(
    model: Any,
    record: dict[str, Any],
    *,
    json_schema: dict[str, Any] | None = None,
    sampling: Sampling | None = None,
    rng: np.random.Generator | None = None,
    max_tokens: int = 256,
    fallback_unconstrained: bool = False,
) -> dict[str, Any]:
    """Run JSON Schema constrained sampling for a /decide/ record using grammar.py + sampler.py."""
    raw_max_tokens = cast(object, max_tokens)
    if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")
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

    def logit_mask(_history: list[int], _written: list[int]) -> NDArray[Any]:
        nonlocal mask_time_ns, mask_calls
        t0 = time.perf_counter_ns()
        mask = allowed_token_mask(grammar, state, vocab_index, eos_token_id=eos_id)
        mask_time_ns += time.perf_counter_ns() - t0
        mask_calls += 1
        return mask

    sampler_obj: Any = NumpySampler()
    draw: Callable[[NDArray[Any], list[int], list[int]], int] = sampler_obj.drawing(
        active_sampling, active_rng, logit_mask=logit_mask
    )
    prompt_ids = _encode_prompt(tokenizer, record)
    history = list(prompt_ids)
    written: list[int] = []

    pos = 0
    logits: NDArray[np.float32] = np.empty(vocab_index.size, dtype=np.float32)
    for tok in prompt_ids:
        logits = _next_logits(model, tok, pos)
        pos += 1

    pieces: list[str] = []
    for _ in range(max_tokens):
        if state.is_complete() and eos_id is None:
            break
        token_id = int(draw(logits, history, written))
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
    model: Any,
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
    sampler_obj: Any = NumpySampler()
    draw: Callable[[NDArray[Any], list[int], list[int]], int] = sampler_obj.drawing(active_sampling, active_rng)

    prompt_ids = _encode_prompt(tokenizer, record)
    history = list(prompt_ids)
    written: list[int] = []
    pos = 0
    logits: NDArray[np.float32] = np.empty(vocab_index.size, dtype=np.float32)
    for tok in prompt_ids:
        logits = _next_logits(model, tok, pos)
        pos += 1

    pieces: list[str] = []
    for _ in range(min(max_tokens, 64)):
        token_id = int(draw(logits, history, written))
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
    model: Any,
    record: dict[str, Any],
    *,
    head_kind: str = "joint",
    head: Any = None,
    head_bytes: bytes | bytearray | memoryview | None = None,
    head_config: dict[str, Any] | None = None,
    temperature: float = 1.0,
    enforce_schema: bool = False,
    json_schema: dict[str, Any] | None = None,
    sampling: Sampling | None = None,
    rng: np.random.Generator | None = None,
    max_tokens: int = 256,
    fallback_unconstrained: bool = False,
) -> dict[str, Any]:
    """Evaluate a typed decision record using JointSchemaHead, PointerHead, or JSON Schema constrained sampling."""
    raw_record = cast(object, record)
    if not isinstance(raw_record, dict):
        raise TypeError(f"record must be a dict, got {type(record).__name__}")
    raw_temp = cast(object, temperature)
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or not math.isfinite(raw_temp) or raw_temp < 0:
        raise ValueError(f"temperature must be a finite non-negative number, got {temperature!r}")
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
        if head is not None:
            ptr_head: PointerHead = head
        else:
            if head_bytes is None:
                raise ValueError("head_bytes is required when head is not provided")
            ptr_head = PointerHead.from_safetensors(head_bytes)
        return predict_decision(model, model.tokenizer, ptr_head, record, temperature=temperature)

    if head_kind != "joint":
        raise ValueError(f"Unknown decision head_kind: {head_kind!r}")

    if head is not None:
        joint_head: JointSchemaHead = head
    else:
        if head_bytes is None:
            raise ValueError("head_bytes is required when head is not provided")
        joint_head = JointSchemaHead.from_safetensors(head_bytes, head_config or {})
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


def _extract_question_summaries(
    record: dict[str, Any],
    raw_result: dict[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    """Normalize evaluate_decision() output into per-question probabilities and mean confidence."""
    raw_q_field: Any = record.get("questions", [])
    questions: list[dict[str, Any]]
    if isinstance(raw_q_field, dict):
        q_dict = cast(dict[Any, Any], raw_q_field)
        questions = [{"name": k, **cast(dict[str, Any], v)} for k, v in q_dict.items() if isinstance(v, dict)]
    else:
        questions = list(raw_q_field)
    summaries: list[dict[str, Any]] = []
    confidences: list[float] = []

    raw_result_obj = cast(object, raw_result)
    is_result_dict = isinstance(raw_result_obj, dict)
    raw_questions: Any = raw_result.get("questions") if is_result_dict else None
    raw_probs_map: Any = raw_result.get("probabilities") if is_result_dict else None

    for idx, q in enumerate(questions):
        name = str(q.get("name", f"q{idx}"))
        q_type = str(q.get("type", "choice"))
        raw_opts: Any = q.get("options")
        if not raw_opts and isinstance(q.get("criteria"), dict):
            raw_opts = sorted(str(k) for k in q["criteria"])
        options = [str(o) for o in (raw_opts or (["yes", "no"] if q_type == "noul" else ["0", "1"]))]

        probs: list[float] | None = None
        if isinstance(raw_questions, list):
            rq_list = cast(list[Any], raw_questions)
            if idx < len(rq_list):
                item: Any = rq_list[idx]
                if isinstance(item, dict):
                    item_dict = cast(dict[str, Any], item)
                    if isinstance(item_dict.get("probabilities"), (list, tuple)):
                        item_probs = cast(list[Any] | tuple[Any, ...], item_dict["probabilities"])
                        probs = [float(x) for x in item_probs]
        elif isinstance(raw_probs_map, dict) and name in raw_probs_map:
            val: Any = cast(dict[str, Any], raw_probs_map)[name]
            if isinstance(val, dict):
                val_dict = cast(dict[str, Any], val)
                probs = [float(val_dict.get(opt, 0.0)) for opt in options]
            elif isinstance(val, (list, tuple)):
                val_seq = cast(list[Any] | tuple[Any, ...], val)
                probs = [float(x) for x in val_seq]
        elif is_result_dict and name in raw_result:
            val = raw_result[name]
            if isinstance(val, dict) and isinstance(cast(dict[str, Any], val).get("probabilities"), (list, tuple)):
                val_probs = cast(list[Any] | tuple[Any, ...], cast(dict[str, Any], val)["probabilities"])
                probs = [float(x) for x in val_probs]
            elif isinstance(val, dict):
                val_dict = cast(dict[str, Any], val)
                probs = [float(val_dict.get(opt, 0.0)) for opt in options]
            elif isinstance(val, (list, tuple)):
                val_seq = cast(list[Any] | tuple[Any, ...], val)
                probs = [float(x) for x in val_seq]

        if not probs or len(probs) != len(options):
            # Fallback to grammar parsed answer or uniform
            parsed: Any = raw_result.get("parsed") if is_result_dict else None
            if isinstance(parsed, dict) and name in parsed:
                chosen = str(cast(dict[str, Any], parsed)[name])
                probs = [1.0 if opt == chosen else 0.0 for opt in options]
            else:
                u = 1.0 / max(1, len(options))
                probs = [u for _ in options]

        clean_probs = [max(0.0, p) if math.isfinite(p) else 0.0 for p in probs]
        total = sum(clean_probs)
        if total > 0.0:
            probs = [p / total for p in clean_probs]
        elif clean_probs:
            u = 1.0 / len(clean_probs)
            probs = [u for _ in clean_probs]

        best_idx = int(np.argmax(np.asarray(probs, dtype=np.float32))) if probs else 0
        top_choice = options[best_idx] if options else ""
        confidence = float(probs[best_idx]) if probs else 0.0
        confidences.append(confidence)
        summaries.append(
            {
                "name": name,
                "type": q_type,
                "options": options,
                "probabilities": probs,
                "top_choice": top_choice,
                "confidence": round(confidence, 6),
            }
        )

    mean_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
    return summaries, round(mean_conf, 6)


def evaluate_decision_with_metrics(
    model: Any,
    record: dict[str, Any],
    *,
    head_kind: str = "joint",
    head: Any = None,
    head_bytes: bytes | bytearray | memoryview | None = None,
    head_config: dict[str, Any] | None = None,
    temperature: float = 1.0,
    enforce_schema: bool = False,
    json_schema: dict[str, Any] | None = None,
    sampling: Sampling | None = None,
    rng: np.random.Generator | None = None,
    max_tokens: int = 256,
    fallback_unconstrained: bool = False,
) -> dict[str, Any]:
    """T954.1.1: Run evaluate_decision() and attach latency_ms, confidence, and normalized distributions."""
    t0 = time.perf_counter()
    raw = evaluate_decision(
        model,
        record,
        head_kind=head_kind,
        head=head,
        head_bytes=head_bytes,
        head_config=head_config,
        temperature=temperature,
        enforce_schema=enforce_schema,
        json_schema=json_schema,
        sampling=sampling,
        rng=rng,
        max_tokens=max_tokens,
        fallback_unconstrained=fallback_unconstrained,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    questions, confidence = _extract_question_summaries(record, raw)
    return {
        "head_kind": head_kind,
        "temperature": float(temperature),
        "latency_ms": latency_ms,
        "confidence": confidence,
        "questions": questions,
        "raw": raw,
    }


def evaluate_jsonl_batch(
    model: Any,
    jsonl_text: str,
    *,
    head_kind: str = "joint",
    head: Any = None,
    head_bytes: bytes | bytearray | memoryview | None = None,
    head_config: dict[str, Any] | None = None,
    temperature: float = 1.0,
    enforce_schema: bool = False,
    on_progress: Any = None,
    cancel_check: Any = None,
    eval_fn: Any = None,
) -> dict[str, Any]:
    """T954.2.1: Evaluate a JSONL batch with malformed-line resilience, cancellation, and summary stats."""
    non_empty = [
        (lineno, line.strip())
        for lineno, line in enumerate(jsonl_text.splitlines(), start=1)
        if line.strip()
    ]
    total = len(non_empty)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    choice_distribution: dict[str, dict[str, int]] = {}
    cancelled = False

    for idx, (lineno, raw_line) in enumerate(non_empty):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        try:
            record_raw: Any = json.loads(raw_line)
            if not isinstance(record_raw, dict):
                raise ValueError("JSONL line must decode to a JSON object")
            record = cast(dict[str, Any], record_raw)
        except Exception as exc:
            errors.append({"line": lineno, "error": str(exc), "raw": raw_line})
            if on_progress is not None:
                on_progress(idx + 1, total)
            continue

        try:
            if eval_fn is not None:
                t0 = time.perf_counter()
                raw_out = eval_fn(record, temperature)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                questions, confidence = _extract_question_summaries(record, raw_out)
                item: dict[str, Any] = {
                    "line": lineno,
                    "head_kind": head_kind,
                    "temperature": float(temperature),
                    "latency_ms": latency_ms,
                    "confidence": confidence,
                    "questions": questions,
                }
            else:
                evaluated = evaluate_decision_with_metrics(
                    model,
                    record,
                    head_kind=head_kind,
                    head=head,
                    head_bytes=head_bytes,
                    head_config=head_config,
                    temperature=temperature,
                    enforce_schema=enforce_schema,
                )
                item = {"line": lineno, **evaluated}
            results.append(item)
            for q in item["questions"]:
                q_name = str(q["name"])
                choice = str(q["top_choice"])
                dist = choice_distribution.setdefault(q_name, {})
                dist[choice] = dist.get(choice, 0) + 1
        except Exception as exc:
            errors.append({"line": lineno, "error": str(exc), "raw": raw_line})

        if on_progress is not None:
            on_progress(idx + 1, total)

    avg_confidence = (
        round(sum(float(r["confidence"]) for r in results) / len(results), 6)
        if results
        else 0.0
    )
    total_latency_ms = round(sum(float(r["latency_ms"]) for r in results), 3)
    avg_latency_ms = (
        round(total_latency_ms / len(results), 3) if results else 0.0
    )

    return {
        "total_lines": total,
        "evaluated_count": len(results),
        "error_count": len(errors),
        "cancelled": cancelled,
        "avg_confidence": avg_confidence,
        "avg_latency_ms": avg_latency_ms,
        "total_latency_ms": total_latency_ms,
        "choice_distribution": choice_distribution,
        "results": results,
        "errors": errors,
    }


def export_batch_csv(batch_result: dict[str, Any]) -> str:
    """T954.2.3: Export batch evaluation results as RFC 4180 CSV."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["line", "question", "top_choice", "confidence", "latency_ms", "probabilities_json"]
    )
    for row in batch_result.get("results", []):
        line_no = row.get("line", "")
        latency = row.get("latency_ms", 0.0)
        for q in row.get("questions", []):
            prob_map = dict(zip(q.get("options", []), q.get("probabilities", []), strict=False))
            writer.writerow(
                [
                    line_no,
                    q.get("name", ""),
                    q.get("top_choice", ""),
                    q.get("confidence", 0.0),
                    latency,
                    json.dumps(prob_map, ensure_ascii=False),
                ]
            )
    return buf.getvalue()


def export_batch_json(batch_result: dict[str, Any]) -> str:
    """T954.2.3: Export batch evaluation results as formatted JSON."""
    return json.dumps(batch_result, ensure_ascii=False, indent=2) + "\n"


def validate_questions_payload(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize a JSON array of `/decide/` questions (T966.2).

    Replaces the client-side `valibot` schema in `src/page/decide.tsx` with a
    Python SSOT contract.
    """
    if not isinstance(raw, list):
        raise ValueError("Expected a JSON array of questions")
    out: list[dict[str, Any]] = []
    for item_raw in cast(list[Any], raw):
        if not isinstance(item_raw, dict):
            raise ValueError("Expected each question item to be an object")
        item = cast(dict[str, Any], item_raw)
        name = item.get("name", "")
        qtype = item.get("type", "")
        prompt = item.get("prompt", "")
        options = item.get("options")
        nullable = item.get("nullable", False)
        if not isinstance(name, str) or not isinstance(qtype, str) or not isinstance(prompt, str):
            raise ValueError("Question fields name/type/prompt must be strings")
        if options is not None and (
            not isinstance(options, list) or not all(isinstance(o, str) for o in cast(list[Any], options))
        ):
            raise ValueError("Question field options must be a list of strings")
        if not isinstance(nullable, bool):
            raise ValueError("Question field nullable must be a boolean")
        normalized = dict(item)
        normalized["name"] = name
        normalized["type"] = qtype
        normalized["prompt"] = prompt
        normalized["nullable"] = nullable
        if options is not None:
            normalized["options"] = list(cast(list[str], options))
        out.append(normalized)
    return out
