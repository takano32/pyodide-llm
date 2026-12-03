"""T698: Unified structured decision evaluation wiring schema_record, joint_head, and pointer_head."""
from __future__ import annotations

import numpy as np

from engine.joint_head import JointSchemaHead
from engine.pointer_head import PointerHead, predict_decision
from engine.schema_record import encode_record, option_rows


def evaluate_decision(
    model,
    record: dict,
    *,
    head_kind: str = "joint",
    head=None,
    head_bytes: bytes | bytearray | memoryview | None = None,
    head_config: dict | None = None,
    temperature: float = 1.0,
) -> dict:
    """Evaluate a typed decision record using either Clef-Flash JointSchemaHead or NeoHorse PointerHead."""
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
