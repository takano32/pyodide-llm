# tests/unit/test_translation_llm_switch.py (T1375)
from __future__ import annotations

import gc
import weakref

from engine.translating import Translation
from test_translation import translator


class _SyntheticLlm:
    """Minimal LLM-shaped model implementing the Answering contract (generate + stats + close)."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.backend = "float32, NumPy"
        self.stats: dict[str, object] = {}
        self.closed = False

    def generate(self, prompt: str, **_settings):
        tokens = [f"{self.tag}:", *prompt.split()]
        self.stats = {
            "tokens": len(tokens),
            "seconds": 0.01,
            "tokens_per_second": 100.0,
            "sampled": len(tokens),
            "prompt_tokens": len(prompt.split()),
            "prompt_seconds": 0.005,
            "prompt_tokens_per_second": 200.0,
            "first_token_seconds": 0.005,
            "thought": "reasoning",
            "thought_cut": False,
        }
        yield from tokens

    def close(self) -> None:
        self.closed = True


def _make_translation(seed: int = 2) -> Translation:
    return Translation(translator(seed=seed), "int8, NumPy", None, " ")


def test_alternating_translation_and_llm_releases_memory_and_isolates_state():
    """T1375: Switching Translation <-> LLM repeatedly collects previous instances and isolates stats."""
    baseline_tr = _make_translation(seed=2)
    expected_tr_output = "".join(baseline_tr.generate("a b"))
    del baseline_tr
    gc.collect()

    refs: list[weakref.ReferenceType[object]] = []
    active: object | None = None

    for cycle in range(3):
        # 1. Switch to Translation
        if active is not None:
            if hasattr(active, "close"):
                active.close()
            refs.append(weakref.ref(active))
            active = None
            gc.collect()

        tr = _make_translation(seed=2)
        active = tr
        tr_out = "".join(tr.generate("a b"))
        assert tr_out == expected_tr_output
        assert tr.stats["thought"] is None
        assert tr.stats["thought_cut"] is False
        assert tr.backend == "int8, NumPy"

        # 2. Abandon a translation stream mid-way, then switch to LLM
        abandoned = tr.generate("b a c")
        next(abandoned, None)
        abandoned.close()
        del abandoned

        refs.append(weakref.ref(tr))
        del tr
        active = None
        gc.collect()

        llm = _SyntheticLlm(tag=f"llm-{cycle}")
        active = llm
        llm_out = "".join(llm.generate("hello world"))
        assert llm_out == f"llm-{cycle}:helloworld"
        assert llm.stats["thought"] == "reasoning"
        assert llm.backend == "float32, NumPy"
        del llm

    # Final teardown
    if active is not None:
        if hasattr(active, "close"):
            active.close()
        refs.append(weakref.ref(active))
        active = None
    gc.collect()

    # Every previous Translation and LLM instance must be garbage-collected (zero leaked cycles)
    alive = [r() for r in refs if r() is not None]
    assert alive == [], f"Leaked model instances after alternating switches: {alive!r}"
