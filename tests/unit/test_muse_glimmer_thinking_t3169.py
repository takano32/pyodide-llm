"""T3169: Meta Muse Glimmer 1.5 recipient/thinking protocol (`to=self<|message|>...<|eom|>`)."""
from __future__ import annotations

from typing import Any

from engine import generation

from tests.unit.test_thinking import Marked, X, Y, stand_in_model


class MuseGlimmerTok(Marked):
    """Minimal Muse Glimmer 1.5 tokenizer with `<|eom|>`, `<|start|>`, `<|message|>`, and BPE space-prefixed ` to`."""

    MARKS = {
        "<|eom|>": 500,
        "<|eot|>": 501,
        "<|start|>": 502,
        "<|message|>": 503,
        " to": 504,
        "to": 505,
        "=self": 506,
        "=user": 507,
    }

    def encode(self, text: str, specials: tuple[str, ...] = (), after: Any = None) -> list[int]:
        tokens: list[int] = []
        while text:
            mark = next(
                (m for m in self.MARKS if (m in specials or not m.startswith("<|")) and text.startswith(m)),
                None,
            )
            tokens.append(self.MARKS[mark] if mark else ord(text[0]))
            text = text[len(mark):] if mark else text[1:]
        return tokens

    def decode(self, previous: int, token: int, bos: int = 1) -> bytes:
        return next((m.encode() for m, n in self.MARKS.items() if n == token), None) or chr(token).encode()


def muse_model(log: list[Any], answers: list[int], **more: Any) -> Any:
    return stand_in_model(
        log,
        answers,
        tokenizer=MuseGlimmerTok(),
        specials=("<|start|>", "<|message|>", "<|eot|>"),
        **more,
    )


def test_t3169_muse_glimmer_thought_marks_detects_self_opened_protocol() -> None:
    model = muse_model([], [0])
    opens, closes, opened = generation.thought_marks(model, "<|start|>assistant")
    assert opens == (505, 506, 503)
    assert closes == 500
    assert opened is False


def test_t3169_muse_glimmer_spaced_opening_tracks_tokens_and_enforces_budget() -> None:
    log: list[Any] = []
    # Right after `<|start|>assistant`, Muse Glimmer emits ` to=self<|message|>` (504, 506, 503),
    # thinks for 3 tokens (x, x, x), then budget injects `<|eom|>` (500), then model answers y and stops.
    answers = [504, 506, 503, X, X, X, 502, Y, 0]
    model = muse_model(log, answers)
    text = "".join(generation.generate(model, "<|start|>assistant", steps=40, echo=False, thinking=3))
    assert text == " to=self<|message|>xxx<|eom|><|start|>y"
    assert (model.stats["thought"], model.stats["thought_cut"]) == (3, True)


def test_t3169_muse_glimmer_unspaced_opening_closes_naturally() -> None:
    answers = [505, 506, 503, X, X, 500, 502, Y, 0]
    model = muse_model([], answers)
    text = "".join(generation.generate(model, "<|start|>assistant", steps=40, echo=False, thinking=5))
    assert text == "to=self<|message|>xx<|eom|><|start|>y"
    assert (model.stats["thought"], model.stats["thought_cut"]) == (2, False)


def test_t3169_muse_glimmer_direct_to_user_answer_has_no_thought() -> None:
    answers = [504, 507, 503, Y, Y, 0]
    model = muse_model([], answers)
    text = "".join(generation.generate(model, "<|start|>assistant", steps=40, echo=False, thinking=3))
    assert text == " to=user<|message|>yy"
    assert (model.stats["thought"], model.stats["thought_cut"]) == (None, False)
