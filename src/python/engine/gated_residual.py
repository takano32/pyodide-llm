"""T838.1: NumPy reference implementation for Gated Residuals (multi-stream rank-256 residual mix)."""

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def compute_residual_gates(
    streams: np.ndarray,
    w_down: np.ndarray,
    w_read: np.ndarray,
    w_write: np.ndarray,
    w_mix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute low-rank residual gates (alpha_read, beta_write, mix_matrix) from `streams` [S, D].

    - `w_down`: [R, D] down-projection from stream mean to rank R (e.g. 256)
    - `w_read`: [S, R] read-gate weights -> alpha_read [S]
    - `w_write`: [S, R] write-gate weights -> beta_write [S]
    - `w_mix`: [S * S, R] stream-mix weights -> mix_matrix [S, S] (identity + gated delta)
    """
    s_cnt = streams.shape[0]
    mean_stream = streams.astype(np.float32).mean(axis=0)
    h = (w_down.astype(np.float32) @ mean_stream).astype(np.float32)
    alpha = _sigmoid(w_read.astype(np.float32) @ h)
    beta = _sigmoid(w_write.astype(np.float32) @ h)
    raw_mix = (w_mix.astype(np.float32) @ h).reshape(s_cnt, s_cnt)
    # Row-normalized softmax mix weights for stability
    shifted = raw_mix - raw_mix.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    mix = (exps / exps.sum(axis=1, keepdims=True)).astype(np.float32)
    return alpha, beta, mix


def gated_residual_read(streams: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Collapse `streams` [S, D] into single sublayer input [D] using read gate `alpha` [S]."""
    return (alpha.astype(np.float32)[:, None] * streams.astype(np.float32)).sum(axis=0).astype(np.float32)


def gated_residual_write(
    streams: np.ndarray,
    sublayer_out: np.ndarray,
    beta: np.ndarray,
    mix: np.ndarray,
) -> np.ndarray:
    """Mix `streams` [S, D] by `mix` [S, S] and add gated `sublayer_out` [D] weighted by `beta` [S]."""
    mixed = mix.astype(np.float32) @ streams.astype(np.float32)
    return (mixed + beta.astype(np.float32)[:, None] * sublayer_out.astype(np.float32)[None, :]).astype(np.float32)
