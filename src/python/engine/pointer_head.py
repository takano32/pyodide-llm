# engine/pointer_head.py (T336): NeoHorse-Jev-4B decision model support in pure NumPy.
# Ported from TokenRhythm/NeoHorse-Jev-4B's _vendor/model.py & _vendor/schema.py (Apache-2.0).
# Because NeoHorse-Jev-4B uses a hybrid Qwen3.5 backbone (option_isolation=False), each question runs as its own
# causal sequence (state_ids + branch_ids) via Llama.hidden_states() (T318), with PointerHead scoring option
# representations against the <decide> token representation.
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.joint_head import load_safetensors_weights, softmax

SPECIAL = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")
MAX_STATE, MAX_BRANCH = 2048, 8192
MAX_OPTIONS = 255
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def render_text(value: Any, indent: int = 0) -> str:
    """Flatten str | dict | list | scalar into indented text (matches NeoHorse _vendor/schema.py render)."""
    pad = "  " * indent
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, list):
        items = cast(list[Any], value)
        return "\n".join(f"{pad}- {render_text(x, indent + 1).lstrip()}" for x in items)
    if isinstance(value, dict):
        mapping = cast(dict[Any, Any], value)
        return "\n".join(
            f"{pad}{k}:\n{render_text(v, indent + 1)}" if isinstance(v, (dict, list)) else f"{pad}{k}: {render_text(v)}"
            for k, v in mapping.items()
        )
    return str(value)


def option_text(name: str, desc: Any) -> str:
    return name if desc is None or desc == "" else f"{name}: {render_text(desc)}"


def to_record(request: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert a SystemOneRequest-shaped dict {state, questions} into (record, meta)."""
    questions: dict[str, Any] = dict(request.get("questions") or {})
    if not questions:
        raise ValueError("request must contain at least one question")
    qs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for qid, q in questions.items():
        qtype = q["type"]
        instr = render_text(q["instructions"])
        if qtype == "noul":
            c: dict[str, Any] = dict(q.get("criteria") or {})
            opts = [option_text("no", c.get("false")), option_text("yes", c.get("true"))]
            meta.append({"id": qid, "type": "noul"})
        elif qtype == "choice":
            criteria = q["criteria"]
            if not 1 <= len(criteria) <= MAX_OPTIONS:
                raise ValueError(f"criteria must have 1..{MAX_OPTIONS} options")
            opts = [option_text(k, v) for k, v in criteria.items()]
            meta.append({"id": qid, "type": "choice", "keys": list(criteria.keys())})
        elif qtype == "score":
            criteria = q["criteria"]
            if not 2 <= len(criteria) <= MAX_OPTIONS:
                raise ValueError(f"score criteria must have 2..{MAX_OPTIONS} levels")
            opts = [render_text(x) for x in criteria]
            meta.append({"id": qid, "type": "score", "legend": {str(i): render_text(x) for i, x in enumerate(criteria)}})
        else:
            raise ValueError(f"Unknown question type: {qtype!r}")
        qs.append({"instr": instr, "options": opts, "label": 0})
    return {"state": render_text(request.get("state")), "questions": qs}, meta


def _encode_no_bos(tokenizer: Any, text: str, specials: Sequence[str] = ()) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return [int(t) for t in tokenizer.encode(text, specials=specials)]
    return [int(t) for t in tokenizer(text)]


def _token_id(tokenizer: Any, special: str) -> int:
    ids = _encode_no_bos(tokenizer, special, specials=SPECIAL)
    if len(ids) != 1:
        raise ValueError(f"Special delimiter {special!r} did not map to a single token id: {ids}")
    return int(ids[0])


def user_tokens(tokenizer: Any, text: str) -> list[int]:
    """Tokenize caller-supplied text so it cannot forge delimiter tokens (<|name|> -> <¦name¦>)."""
    sanitized = _SPECIAL_RE.sub(r"<¦\1¦>", text)
    return _encode_no_bos(tokenizer, sanitized)


def encode_decision(
    tokenizer: Any,
    rec: Mapping[str, Any],
    max_state: int = MAX_STATE,
    max_branch: int = MAX_BRANCH,
    strict: bool = False,
) -> dict[str, Any]:
    """Pack one decision record: [<state> ...] then per-question [<q> instr <opt> o </opt>... <decide>]."""
    state_id, q_id, o_id, c_id, d_id = (_token_id(tokenizer, s) for s in SPECIAL)
    state_tokens = user_tokens(tokenizer, rec["state"])
    if strict and len(state_tokens) + 1 > max_state:
        raise ValueError(f"state exceeds {max_state} tokens: {len(state_tokens) + 1}")
    s_tokens = [state_id, *state_tokens[:max_state - 1]]
    ids = list(s_tokens)
    seg = [0] * len(s_tokens)
    pos = list(range(len(s_tokens)))
    decide_idx: list[int] = []
    opt_idx: list[list[int]] = []
    for k, q in enumerate(rec["questions"], start=1):
        instr = [q_id, *user_tokens(tokenizer, q["instr"])]
        spans = [[o_id, *user_tokens(tokenizer, o), c_id] for o in q["options"]]
        br = instr + [t for sp in spans for t in sp] + [d_id]
        if len(br) > max_branch - len(s_tokens):
            raise ValueError(f"branch too long: {len(br)}")
        base = len(ids)
        p0 = len(s_tokens)
        ends: list[int] = []
        cursor = len(instr)
        for sp in spans:
            cursor += len(sp)
            ends.append(cursor - 1)
        ids.extend(br)
        seg.extend([k] * len(br))
        pos.extend(range(p0, p0 + len(br)))
        decide_idx.append(base + len(br) - 1)
        opt_idx.append([base + e for e in ends])
    return {
        "ids": ids,
        "seg": seg,
        "pos": pos,
        "decide_idx": decide_idx,
        "opt_idx": opt_idx,
        "state_truncated": len(state_tokens) + 1 > max_state,
    }


def rows_of(enc: Mapping[str, Any]) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    """Split a packed encoding into (state_ids, state_pos, rows) for independent causal evaluation per question."""
    seg: list[int] = enc["seg"]
    n_state = seg.count(0)
    rows: list[dict[str, Any]] = []
    start = n_state
    for k, (d, oi) in enumerate(zip(enc["decide_idx"], enc["opt_idx"], strict=False), start=1):
        end = int(d) + 1
        if seg[start] != k or seg[end - 1] != k:
            raise ValueError("branch layout mismatch")
        rows.append({
            "ids": enc["ids"][start:end],
            "pos": enc["pos"][start:end],
            "decide": int(d) - start,
            "opts": [int(o) - start for o in oi],
        })
        start = end
    return enc["ids"][:n_state], enc["pos"][:n_state], rows


class PointerHead:
    """Pure-NumPy PointerHead (q, k linear projections + scaled dot product) for NeoHorse-Jev-4B."""

    q_weight: NDArray[np.float32]
    q_bias: NDArray[np.float32] | None
    k_weight: NDArray[np.float32]
    k_bias: NDArray[np.float32] | None
    head_dim: int
    scale: np.float32

    def __init__(self, weights: Mapping[str, ArrayLike]) -> None:
        self.q_weight = np.asarray(weights["q.weight"], dtype=np.float32)
        self.q_bias = np.asarray(weights["q.bias"], dtype=np.float32) if "q.bias" in weights else None
        self.k_weight = np.asarray(weights["k.weight"], dtype=np.float32)
        self.k_bias = np.asarray(weights["k.bias"], dtype=np.float32) if "k.bias" in weights else None
        self.head_dim = int(self.q_weight.shape[0])
        self.scale = np.float32(1.0 / math.sqrt(self.head_dim))

    @classmethod
    def from_safetensors(cls, data: bytes | bytearray | memoryview) -> PointerHead:
        return cls(load_safetensors_weights(data))

    def logits(self, h_decide: ArrayLike, h_opts: ArrayLike) -> NDArray[np.float32]:
        """h_decide: (D,), h_opts: (K, D) -> logits (K,) float32."""
        q = np.asarray(h_decide, dtype=np.float32) @ self.q_weight.T
        if self.q_bias is not None:
            q = q + self.q_bias
        k = np.asarray(h_opts, dtype=np.float32) @ self.k_weight.T
        if self.k_bias is not None:
            k = k + self.k_bias
        return np.asarray((k @ q) * self.scale, dtype=np.float32)

    def probs(self, h_decide: ArrayLike, h_opts: ArrayLike, temperature: float = 1.0) -> NDArray[np.float32]:
        z = self.logits(h_decide, h_opts)
        if temperature != 1.0:
            z = z / np.float32(temperature)
        return softmax(z, axis=-1)


def predict_decision(
    model: Any,
    tokenizer: Any,
    head: PointerHead,
    request: Mapping[str, Any],
    max_state: int = MAX_STATE,
    max_branch: int = MAX_BRANCH,
    strict: bool = True,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Run NeoHorse-Jev-4B decision inference via model.hidden_states() + PointerHead.

    Each question runs as its own causal sequence (state_ids + branch_ids), matching DecisionModel.forward_rows_batch()
    for hybrid Qwen3.5 backbones with zero branch_mask needed.
    """
    rec, meta = to_record(request)
    enc = encode_decision(tokenizer, rec, max_state=max_state, max_branch=max_branch, strict=strict)
    state_ids, _, rows = rows_of(enc)
    n_state = len(state_ids)
    answers: dict[str, Any] = {}
    for row, m in zip(rows, meta, strict=False):
        seq = state_ids + row["ids"]
        h = model.hidden_states(seq, pos=0)
        h_decide = h[n_state + row["decide"]]
        h_opts = h[[n_state + o for o in row["opts"]]]
        p = [float(x) for x in head.probs(h_decide, h_opts, temperature=temperature)]
        if m["type"] == "choice":
            best = m["keys"][max(range(len(p)), key=p.__getitem__)]
            answers[m["id"]] = {"type": "choice", "choice": best, "probabilities": dict(zip(m["keys"], p, strict=False))}
        elif m["type"] == "noul":
            answers[m["id"]] = {"type": "noul", "noul": p[1], "probabilities": {"false": p[0], "true": p[1]}}
        else:
            answers[m["id"]] = {
                "type": "score",
                "score": sum(i * v for i, v in enumerate(p)),
                "legend": m["legend"],
                "probabilities": {str(i): v for i, v in enumerate(p)},
            }
    return {"answers": answers, "input_tokens": len(enc["ids"]), "state_truncated": enc["state_truncated"]}
