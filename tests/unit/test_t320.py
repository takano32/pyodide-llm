"""T320: encode_record input assembly (piece-by-piece spans, state truncation, no BOS) and option lexical rows."""
import numpy as np
import pytest
from conftest import pack_tokenizer
from engine.schema_record import (
    QUESTION_TYPES,
    encode_record,
    option_rows,
    question_options,
    render,
)
from engine.tokenizer import Tokenizer


def _byte_tokenizer_with_im_specials():
    """Minimal byte-level tokenizer with <|im_start|> and <|im_end|> specials."""
    pieces = [(-1e9, b"<unk>"), (-1e9, b"<s>"), (-1e9, b"</s>")]
    pieces += [(-1e9, b"<0x%02X>" % b) for b in range(256)]
    pieces += [(-1.0, b"<|im_start|>"), (-1.0, b"<|im_end|>")]
    return Tokenizer(pack_tokenizer(pieces), len(pieces), prefixed="never")


def _decode_span(tok, ids):
    return b"".join(tok.decode(0, t) for t in ids).decode("utf-8")


def test_render_and_question_options():
    assert render("plain") == "plain"
    assert render({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert question_options({"type": "noul"}) == [
        ("true", "The proposition is true or the answer is yes."),
        ("false", "The proposition is false or the answer is no."),
    ]
    assert question_options({"type": "noul", "criteria": {"true": "Custom yes"}})[0] == ("true", "Custom yes")
    assert question_options({"type": "choice", "criteria": {"b": "B", "a": "A"}}) == [("a", "A"), ("b", "B")]
    assert question_options({"type": "score", "criteria": ["low", "high"]}) == [("0", "low"), ("1", "high")]
    with pytest.raises(ValueError, match="Unknown question type"):
        question_options({"type": "bogus"})


def test_encode_record_spans_and_no_bos():
    tok = _byte_tokenizer_with_im_specials()
    im_start_id = tok.index[b"<|im_start|>"]
    record = {
        "id": "rec-1",
        "state": {"temp": 22, "city": "Sakura"},
        "questions": {
            "is_warm": {"type": "noul", "instructions": "Is it warm?"},
            "mood": {"type": "choice", "instructions": "Pick mood", "criteria": {"sunny": "Bright", "calm": "Quiet"}},
            "rating": {"type": "score", "instructions": "", "criteria": ["bad", "good"]},
        },
    }
    enc = encode_record(tok, record, max_length=4096)
    assert enc.record_id == "rec-1"
    # No leading BOS: starts directly with <|im_start|>
    assert enc.input_ids[0] == im_start_id
    assert len(enc.questions) == 3

    # Verify question and option spans decode back to exact text
    q0, q1, q2 = enc.questions
    assert q0.question_type == QUESTION_TYPES["noul"]
    assert _decode_span(tok, enc.input_ids[q0.question_span[0]:q0.question_span[1]]) == "Is it warm?"
    assert q0.option_ids == ("true", "false")
    assert '"option_id":"true"' in _decode_span(tok, enc.input_ids[q0.option_spans[0][0]:q0.option_spans[0][1]])

    assert q1.question_type == QUESTION_TYPES["choice"]
    assert q1.option_ids == ("calm", "sunny")  # sorted alphabetically
    assert _decode_span(tok, enc.input_ids[q1.question_span[0]:q1.question_span[1]]) == "Pick mood"

    assert q2.question_type == QUESTION_TYPES["score"]
    # Empty instructions fall back to question_id
    assert _decode_span(tok, enc.input_ids[q2.question_span[0]:q2.question_span[1]]) == "rating"
    assert q2.option_ids == ("0", "1")


def test_encode_record_truncates_state_and_refuses_schema_overflow():
    tok = _byte_tokenizer_with_im_specials()
    record = {
        "state": "x" * 500,
        "questions": {"q1": {"type": "noul", "instructions": "ok?"}},
    }
    full = encode_record(tok, record, max_length=4096)
    capped = encode_record(tok, record, max_length=len(full.input_ids) - 100)
    assert len(capped.input_ids) == len(full.input_ids) - 100
    # Shifted question span still decodes to exact instruction
    q = capped.questions[0]
    assert _decode_span(tok, capped.input_ids[q.question_span[0]:q.question_span[1]]) == "ok?"

    with pytest.raises(ValueError, match="schema requires"):
        encode_record(tok, record, max_length=50)


def test_option_rows_averages_output_embedding():
    tok = _byte_tokenizer_with_im_specials()
    record = {
        "state": "hi",
        "questions": {"q": {"type": "noul", "instructions": "yes?"}},
    }
    enc = encode_record(tok, record, max_length=4096)
    rng = np.random.default_rng(7)
    lm_head = rng.normal(0, 1, (len(tok.vocab), 16)).astype(np.float32)

    out = option_rows(lm_head, enc)
    assert len(out) == 1
    assert out[0].shape == (2, 16)
    for i, (s, e) in enumerate(enc.questions[0].option_spans):
        expected = lm_head[list(enc.input_ids[s:e])].mean(axis=0)
        assert np.allclose(out[0][i], expected, atol=1e-6)

    # Also works with a callable row reader
    out_fn = option_rows(lambda tid: lm_head[tid], enc)
    assert np.allclose(out_fn[0], out[0], atol=1e-6)


def test_schema_validation_error_reports_exact_jsonpath():
    from engine.schema_record import SchemaValidationError, format_jsonpath, validate_record_schema

    assert format_jsonpath(()) == "$"
    assert format_jsonpath(("questions", "mood", "criteria")) == "$.questions.mood.criteria"
    assert format_jsonpath(("questions", "a.b", "criteria", 2)) == "$.questions['a.b'].criteria[2]"

    with pytest.raises(SchemaValidationError) as exc0:
        validate_record_schema("not a dict")
    assert exc0.value.path == "$"

    with pytest.raises(SchemaValidationError) as exc1:
        validate_record_schema({"questions": {"q": {"type": "noul"}}})
    assert exc1.value.path == "$.state"

    with pytest.raises(SchemaValidationError) as exc2:
        validate_record_schema({"state": {}, "questions": {}})
    assert exc2.value.path == "$.questions"

    with pytest.raises(SchemaValidationError) as exc3:
        validate_record_schema({"state": {}, "questions": {"mood": {"type": "invalid"}}})
    assert exc3.value.path == "$.questions.mood.type"
    assert "$.questions.mood.type:" in str(exc3.value)

    with pytest.raises(SchemaValidationError) as exc4:
        validate_record_schema({"state": {}, "questions": {"a.b": {"type": "choice", "criteria": {}}}})
    assert exc4.value.path == "$.questions['a.b'].criteria"

    with pytest.raises(SchemaValidationError) as exc5:
        validate_record_schema({"state": {}, "questions": {"rating": {"type": "score", "criteria": []}}})
    assert exc5.value.path == "$.questions.rating.criteria"

    tok = _byte_tokenizer_with_im_specials()
    with pytest.raises(SchemaValidationError) as exc6:
        encode_record(tok, {"state": "hi", "questions": {"bad_q": {"type": "noul", "criteria": ["not-dict"]}}})
    assert exc6.value.path == "$.questions.bad_q.criteria"
