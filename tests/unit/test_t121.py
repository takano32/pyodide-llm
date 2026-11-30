"""T121: Tests for CFG sampling, im2col Conv2D, and VQ-16 decoder (Janus-Pro-1B & LlamaGen-B)."""
import numpy as np

from engine.image_gen import VQ16Decoder, cfg_logits, conv2d_im2col, generate_image_tokens


def _naive_conv2d(x, w, b, stride=1, padding=1):
    c_in, h, w_in = x.shape
    c_out, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    oh = (xp.shape[1] - kh) // stride + 1
    ow = (xp.shape[2] - kw) // stride + 1
    out = np.zeros((c_out, oh, ow), dtype=np.float32)
    for oc in range(c_out):
        for r in range(oh):
            for c in range(ow):
                patch = xp[:, r * stride:r * stride + kh, c * stride:c * stride + kw]
                out[oc, r, c] = np.sum(patch * w[oc]) + (b[oc] if b is not None else 0.0)
    return out


def test_conv2d_im2col_matches_naive():
    rng = np.random.default_rng(121)
    x = rng.standard_normal((4, 6, 5), dtype=np.float32)
    w = rng.standard_normal((6, 4, 3, 3), dtype=np.float32)
    b = rng.standard_normal((6,), dtype=np.float32)
    got = conv2d_im2col(x, w, b, stride=1, padding=1)
    ref = _naive_conv2d(x, w, b, stride=1, padding=1)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_cfg_and_vq16_decoder_end_to_end():
    rng = np.random.default_rng(7)
    cond = np.array([1.0, 2.0, 0.5, -1.0], dtype=np.float32)
    uncond = np.array([0.5, 1.0, 0.5, 0.0], dtype=np.float32)
    guided = cfg_logits(cond, uncond, scale=5.0)
    np.testing.assert_allclose(guided, uncond + 5.0 * (cond - uncond))

    # Autoregressive CFG token generation (deterministic greedy + top-k)
    def step_fn(prev, idx):
        c = np.zeros(16, dtype=np.float32)
        u = np.zeros(16, dtype=np.float32)
        c[(idx * 3 + 1) % 16] = 2.0
        return c, u

    toks = generate_image_tokens(step_fn, num_tokens=16, cfg_scale=5.0, temperature=0.0)
    assert len(toks) == 16
    assert toks[0] == 1 and toks[1] == 4

    # VQ-16 decoder: 4x4 tokens -> 2x upsample twice -> 16x16 RGBA image
    codebook = rng.standard_normal((16, 8), dtype=np.float32) * 0.2
    stages = [
        {
            "conv_in": (rng.standard_normal((8, 8, 3, 3), dtype=np.float32) * 0.1, np.zeros(8, dtype=np.float32)),
            "blocks": [{
                "norm1": (np.ones(8, dtype=np.float32), np.zeros(8, dtype=np.float32)),
                "conv1": (rng.standard_normal((8, 8, 3, 3), dtype=np.float32) * 0.1, np.zeros(8, dtype=np.float32)),
                "norm2": (np.ones(8, dtype=np.float32), np.zeros(8, dtype=np.float32)),
                "conv2": (rng.standard_normal((8, 8, 3, 3), dtype=np.float32) * 0.1, np.zeros(8, dtype=np.float32)),
            }],
            "upsample": True,
            "up_conv": (rng.standard_normal((8, 8, 3, 3), dtype=np.float32) * 0.1, np.zeros(8, dtype=np.float32)),
        },
        {
            "upsample": True,
            "up_conv": (rng.standard_normal((8, 8, 3, 3), dtype=np.float32) * 0.1, np.zeros(8, dtype=np.float32)),
        },
    ]
    decoder = VQ16Decoder(
        codebook=codebook,
        stages=stages,
        out_norm=(np.ones(8, dtype=np.float32), np.zeros(8, dtype=np.float32)),
        out_conv=(rng.standard_normal((3, 8, 3, 3), dtype=np.float32) * 0.1, np.zeros(3, dtype=np.float32)),
        num_groups=4,
    )
    rgba = decoder.decode(toks, grid_h=4, grid_w=4)
    assert rgba.shape == (16, 16, 4)
    assert rgba.dtype == np.uint8
    assert np.all(rgba[:, :, 3] == 255)
