"""T699 & T700: verify Llama runtime wiring to engine.speculative, engine.moe, engine.image_gen, and engine.tts."""
from __future__ import annotations

from engine.model import Llama


def test_llama_exposes_speculative_moe_image_and_tts_wiring():
    assert callable(getattr(Llama, "speculative_generate", None))
    assert callable(getattr(Llama, "moe_forward", None))
    assert callable(getattr(Llama, "generate_image", None))
    assert callable(getattr(Llama, "synthesize_speech", None))
    assert callable(getattr(Llama, "decide", None))
