# engine/pointer_head.py (T336): NeoHorse-Jev-4B decision model support in pure NumPy.
# Ported from TokenRhythm/NeoHorse-Jev-4B's _vendor/model.py & _vendor/schema.py (Apache-2.0).
# Because NeoHorse-Jev-4B uses a hybrid Qwen3.5 backbone (option_isolation=False), each question runs as its own
# causal sequence (state_ids + branch_ids) via Llama.hidden_states() (T318), with PointerHead scoring option
# representations against the <decide> token representation.
import math
import re

import numpy as np

from engine.joint_head import _softmax, load_safetensors_weights

SPECIAL = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")
MAX_STATE, MAX_BRANCH = 2048, 8192
MAX_OPTIONS = 255
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def render_text(value, indent=0):
    """Flatten str | dict | list | scalar into indented text (matches NeoHorse _vendor/schema.py render)."""
    pad = "  " * indent
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(f"{pad}- {render_text(x, indent + 1).lstrip()}" for x in value)
    if isinstance(value, dict):
        return "\n".join(
            f"{pad}{k}:\n{render_text(v, indent + 1)}" if isinstance(v, (dict, list)) else f"{pad}{k}: {render_text(v)}"
            for k, v in value.items()
        )
    return str(value)


def option_text(name, desc):
    return name if desc is None or desc == "" else f"{name}: {render_text(desc)}"


def to_record(request):
    """Convert a SystemOneRequest-shaped dict {state, questions} into (record, meta)."""
    questions = request.get("questions") or {}
    if not questions:
        raise ValueError("request must contain at least one question")
    qs, meta = [], []
    for qid, q in questions.items():
        qtype = q["type"]
        instr = render_text(q["instructions"])
        if qtype == "noul":
            c = q.get("criteria") or {}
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


def _encode_no_bos(tokenizer, text, specials=()):
    if hasattr(tokenizer, "encode"):
        return list(tokenizer.encode(text, specials=specials))
    return list(tokenizer(text))


def _token_id(tokenizer, special):
    ids = _encode_no_bos(tokenizer, special, specials=SPECIAL)
    if len(ids) != 1:
        raise ValueError(f"Special delimiter {special!r} did not map to a single token id: {ids}")
    return int(ids[0])


def user_tokens(tokenizer, text):
    """Tokenize caller-supplied text so it cannot forge delimiter tokens (<|name|> -> <¦name¦>)."""
    sanitized = _SPECIAL_RE.sub(r"<¦\1¦>", text)
    return _encode_no_bos(tokenizer, sanitized)


def encode_decision(tokenizer, rec, max_state=MAX_STATE, max_branch=MAX_BRANCH, strict=False):
    """Pack one decision record: [<state> ...] then per-question [<q> instr <opt> o </opt>... <decide>]."""
    state_id, q_id, o_id, c_id, d_id = (_token_id(tokenizer, s) for s in SPECIAL)
    state_tokens = user_tokens(tokenizer, rec["state"])
    if strict and len(state_tokens) + 1 > max_state:
        raise ValueError(f"state exceeds {max_state} tokens: {len(state_tokens) + 1}")
    s_tokens = [state_id] + state_tokens[:max_state - 1]
    ids = list(s_tokens)
    seg = [0] * len(s_tokens)
    pos = list(range(len(s_tokens)))
    decide_idx, opt_idx = [], []
    for k, q in enumerate(rec["questions"], start=1):
        instr = [q_id] + user_tokens(tokenizer, q["instr"])
        spans = [[o_id] + user_tokens(tokenizer, o) + [c_id] for o in q["options"]]
        br = instr + [t for sp in spans for t in sp] + [d_id]
        if len(br) > max_branch - len(s_tokens):
            raise ValueError(f"branch too long: {len(br)}")
        base = len(ids)
        p0 = len(s_tokens)
        ends, cursor = [], len(instr)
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


def rows_of(enc):
    """Split a packed encoding into (state_ids, state_pos, rows) for independent causal evaluation per question."""
    seg = enc["seg"]
    n_state = seg.count(0)
    rows, start = [], n_state
    for k, (d, oi) in enumerate(zip(enc["decide_idx"], enc["opt_idx"], strict=False), start=1):
        end = d + 1
        if seg[start] != k or seg[end - 1] != k:
            raise ValueError("branch layout mismatch")
        rows.append({
            "ids": enc["ids"][start:end],
            "pos": enc["pos"][start:end],
            "decide": d - start,
            "opts": [o - start for o in oi],
        })
        start = end
    return enc["ids"][:n_state], enc["pos"][:n_state], rows


class PointerHead:
    """Pure-NumPy PointerHead (q, k linear projections + scaled dot product) for NeoHorse-Jev-4B."""

    def __init__(self, weights):
        self.q_weight = np.asarray(weights["q.weight"], dtype=np.float32)
        self.q_bias = np.asarray(weights["q.bias"], dtype=np.float32) if "q.bias" in weights else None
        self.k_weight = np.asarray(weights["k.weight"], dtype=np.float32)
        self.k_bias = np.asarray(weights["k.bias"], dtype=np.float32) if "k.bias" in weights else None
        self.head_dim = int(self.q_weight.shape[0])
        self.scale = np.float32(1.0 / math.sqrt(self.head_dim))

    @classmethod
    def from_safetensors(cls, data):
        return cls(load_safetensors_weights(data))

    def logits(self, h_decide, h_opts):
        """h_decide: (D,), h_opts: (K, D) -> logits (K,) float32."""
        q = np.asarray(h_decide, dtype=np.float32) @ self.q_weight.T
        if self.q_bias is not None:
            q = q + self.q_bias
        k = np.asarray(h_opts, dtype=np.float32) @ self.k_weight.T
        if self.k_bias is not None:
            k = k + self.k_bias
        return (k @ q) * self.scale

    def probs(self, h_decide, h_opts, temperature=1.0):
        z = self.logits(h_decide, h_opts)
        if temperature != 1.0:
            z = z / np.float32(temperature)
        return _softmax(z, axis=-1)


def predict_decision(model, tokenizer, head, request, max_state=MAX_STATE, max_branch=MAX_BRANCH, strict=True, temperature=1.0):
    """Run NeoHorse-Jev-4B decision inference via model.hidden_states() + PointerHead.

    Each question runs as its own causal sequence (state_ids + branch_ids), matching DecisionModel.forward_rows_batch()
    for hybrid Qwen3.5 backbones with zero branch_mask needed.
    """
    rec, meta = to_record(request)
    enc = encode_decision(tokenizer, rec, max_state=max_state, max_branch=max_branch, strict=strict)
    state_ids, _, rows = rows_of(enc)
    n_state = len(state_ids)
    answers = {}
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
