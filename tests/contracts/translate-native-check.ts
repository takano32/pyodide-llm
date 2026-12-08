// tests/contracts/translate-native-check.ts (T889.1.2): 100% Python parity tests for
// src/runtime/translate-native.ts against engine/pfml.py, engine/document.py, and engine/translating.py.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  type DocEvent,
  type NativeDocModel,
  applyDocEvents,
  automaticTarget,
  buildTranslationStretches,
  docBudgets,
  docSentencesOf,
  docSplit,
  isJapaneseText,
  pageTranslationNative,
  pfmlPieces,
  pfmlTokens,
} from "../../src/runtime/translate-native.ts";

const pyScript = `
import json, sys
sys.path.insert(0, "src/python")
from engine.pfml import pfml_pieces, pfml_tokens, LANGUAGES
from engine.document import (
    split, sentences_of, budgets, japanese, automatic_target,
    translate_document, page_translation, applied, Withdrawn, Cut,
    CHUNK, WITHDRAWN, CUT, AUTOMATIC,
)
from engine.translating import PIECES

def char_count(s: str) -> int:
    return len(s)

# 1. Paragraph/sentence/clause/char splitting parity on diverse multilingual + emoji texts
split_texts = [
    "",
    "   \\n\\t  ",
    "First paragraph.\\n\\nSecond paragraph. Third sentence! Fourth?\\n\\nFifth.",
    "  \\n\\n日本語の段落です。次の文！さらに？「閉じ括弧」。\\n  \\n二番目の段落、読点付き、スペース区切り text here.",
    "Line one ends.\\nLine two continues\\nand line three ends!\\nLine four.",
    "Superlongwordwithoutspacesorbreaks🚀🌟✨1234567890abcdefghij",
]
split_cases = []
for txt in split_texts:
    for most in (6, 12, 24):
        lead, ch = split(txt, most, char_count)
        split_cases.append({"text": txt, "most": most, "leading": lead, "chunks": ch})

sent_cases = [
    {"text": txt, "res": [sentences_of(txt)[0], sentences_of(txt)[1]]}
    for txt in split_texts
]

# 2. Budgets + Japanese auto-target detection
budget_cases = [
    {"ctx_len": 4096, "ctx": "Medical report", "glossary": [("GPU", "グラフィックス"), ("API", "エーピーアイ")], "res": list(budgets(char_count, 4096, "Medical report", [("GPU", "グラフィックス"), ("API", "エーピーアイ")]))},
    {"ctx_len": 512, "ctx": "A" * 400, "glossary": [], "res": list(budgets(char_count, 512, "A" * 400, []))},
]

jp_texts = [
    "これは日本語のテストです。",
    "Hello world, this is English.",
    "This English text mentions かな once in a very long sentence of Latin letters.",
    "漢字のみ中国語文章測試",
    "カタカナテスト",
    "日本語とEnglishが混在するテキスト",
]
jp_cases = [{"text": t, "jp": japanese(t), "target": automatic_target(t)} for t in jp_texts]

# 3. PFML3 pieces & tokens parity
pfml_case = pfml_pieces(
    "Hello <|plamo:tag|> world",
    "ja(easy)",
    source="en",
    context="Tech docs",
    glossary=[("CPU", "中央処理装置")],
    history=[("Hi", "こんにちは")],
)

class FakeTok:
    def __init__(self):
        self.index = {
            b"<|plamo:tag|>": 100, b"<|plamo:msg|>": 101,
            b"<|plamo:key|>": 102, b"<|plamo:val|>": 103,
            b"<|plamo:index|>": 104, b"<|plamo:item|>": 105,
        }
    def encode(self, s: str, literal: bool = False):
        return [ord(c) for c in s]

tok_ids = pfml_tokens(FakeTok(), "Hello", "ja", form="polite", source="en")

# 4. Runaway retry / withdraw / DRY penalty / cut recovery parity
class FakeDocModel:
    def __init__(self, fail_on, loop_on=()):
        self.seq_len = 512
        self.tokenizer = FakeTok()
        self.stats = {}
        self.fail_on = set(fail_on)
        self.loop_on = set(loop_on)
        self.calls = []
    def generate(self, req, steps=0, echo=False, loops=False, **kw):
        has_dry = "dry_multiplier" in kw
        self.calls.append((len(req), has_dry))
        # Recover source text from last <|plamo:input|> ... <|plamo:msg|> ... <|plamo:tag|>
        m = self.tokenizer.index[b"<|plamo:msg|>"]
        t = self.tokenizer.index[b"<|plamo:tag|>"]
        # Find last input body
        pos = len(req) - 1
        while pos >= 0 and req[pos] != t:
            pos -= 1
        end_body = pos
        while pos >= 0 and req[pos] != m:
            pos -= 1
        src = "".join(chr(c) for c in req[pos + 1:end_body])
        if src in self.loop_on and not has_dry:
            self.stats = {"tokens": len(req) + 5, "sampled": 5, "prompt_tokens": len(req), "seconds": 0.1, "prompt_seconds": 0.02, "loop": 2}
            yield "ok"
            yield "LOOPLOOP"
            return
        if src in self.fail_on:
            self.stats = {"tokens": len(req) + 4, "sampled": 4, "prompt_tokens": len(req), "seconds": 0.1, "prompt_seconds": 0.02, "loop": 1}
            yield "bad"
            return
        out = f"[{src.upper()}]"
        self.stats = {"tokens": len(req) + len(out), "sampled": len(out) + 1, "prompt_tokens": len(req), "seconds": 0.1, "prompt_seconds": 0.02, "loop": None}
        for ch in out:
            yield ch

m1 = FakeDocModel(fail_on={"Aa. Bb."}, loop_on={"Bb."})
ev1 = list(page_translation(m1, "Aa. Bb.\\n\\nCc.", "en", chunk_tokens=100))
ser1 = [[e] if isinstance(e, str) else list(e) for e in ev1]

m2 = FakeDocModel(fail_on={"Aa. Bb."}, loop_on={"Bb."})
ev2 = list(page_translation(m2, "Aa. Bb.\\n\\nCc.", "en", alone=True, chunk_tokens=100))
ser2 = [[e] if isinstance(e, str) else list(e) for e in ev2]

# 5. Marian stretch split parity
stretches_in = list(range(300))
stretches_py = [[*stretches_in[at:at + PIECES], 2] for at in range(0, len(stretches_in), PIECES)]

print(json.dumps({
    "split_cases": split_cases,
    "sent_cases": sent_cases,
    "budget_cases": budget_cases,
    "jp_cases": jp_cases,
    "pfml_case": [[m, p] for m, p in pfml_case],
    "tok_ids": tok_ids,
    "ev1": ser1,
    "app1": applied([Withdrawn(e[1]) if isinstance(e, tuple) and e[0] == WITHDRAWN else Cut(0, e[1], "") if isinstance(e, tuple) and e[0] == CUT else e for e in ev1 if not (isinstance(e, tuple) and e[0] == CHUNK)], "|"),
    "stats1": m1.stats,
    "ev2": ser2,
    "app2": applied([Withdrawn(e[1]) if isinstance(e, tuple) and e[0] == WITHDRAWN else Cut(0, e[1], "") if isinstance(e, tuple) and e[0] == CUT else e for e in ev2 if not (isinstance(e, tuple) and e[0] == CHUNK)], "|"),
    "stats2": m2.stats,
    "stretches_py": stretches_py,
}))
`;

const ref = JSON.parse(execFileSync("python3", ["-c", pyScript], { encoding: "utf8" }));
const charCount = (s: string) => Array.from(s).length;

// 1. docSplit & docSentencesOf 100% parity
for (const c of ref.split_cases) {
  const [lead, chunks] = docSplit(c.text, c.most, charCount);
  assert.equal(lead, c.leading, `leading mismatch for ${JSON.stringify(c.text)} most=${c.most}`);
  assert.deepEqual(chunks, c.chunks, `chunks mismatch for ${JSON.stringify(c.text)} most=${c.most}`);
}
for (const c of ref.sent_cases) {
  assert.deepEqual(docSentencesOf(c.text), c.res);
}

// 2. Budgets & Japanese auto-target
for (const c of ref.budget_cases) {
  assert.deepEqual(docBudgets(charCount, c.ctx_len, c.ctx, c.glossary), c.res);
}
for (const c of ref.jp_cases) {
  assert.equal(isJapaneseText(c.text), c.jp, `japanese() mismatch for ${c.text}`);
  assert.equal(automaticTarget(c.text), c.target, `automaticTarget() mismatch for ${c.text}`);
}

// 3. PFML3 pieces & tokens parity + validation errors
const tsPfml = pfmlPieces("Hello <|plamo:tag|> world", "ja(easy)", {
  source: "en",
  context: "Tech docs",
  glossary: [["CPU", "中央処理装置"]],
  history: [["Hi", "こんにちは"]],
});
assert.deepEqual(tsPfml, ref.pfml_case);

const fakeTokMap: Record<string, number> = {
  "<|plamo:tag|>": 100,
  "<|plamo:msg|>": 101,
  "<|plamo:key|>": 102,
  "<|plamo:val|>": 103,
  "<|plamo:index|>": 104,
  "<|plamo:item|>": 105,
};
const tsTok = {
  specialTokenId: (m: string) => fakeTokMap[m],
  encodeLiteral: (s: string) => Array.from(s, (ch) => ch.codePointAt(0) ?? 0),
};
assert.deepEqual(pfmlTokens(tsTok, "Hello", "ja", { form: "polite", source: "en" }), ref.tok_ids);
assert.throws(() => pfmlPieces("   ", "ja"), /empty/);
assert.throws(() => pfmlPieces("hi", "xx"), /not one PLaMo 3/);
assert.throws(() => pfmlPieces("hi", "en", { form: "polite" }), /only a translation into ja/);

// 4. Document runaway retry / withdraw / DRY penalty / cut recovery parity
function makeTsModel(failOn: string[], loopOn: string[]): { model: NativeDocModel; stats: () => unknown } {
  const failSet = new Set(failOn);
  const loopSet = new Set(loopOn);
  let lastStats = {};
  const model: NativeDocModel = {
    seqLen: 512,
    tokenizer: tsTok,
    generate(req, opts) {
      const hasDry = "dry_multiplier" in opts;
      let pos = req.length - 1;
      while (pos >= 0 && req[pos] !== 100) pos--;
      const endBody = pos;
      while (pos >= 0 && req[pos] !== 101) pos--;
      const src = req
        .slice(pos + 1, endBody)
        .map((cp) => String.fromCodePoint(cp))
        .join("");
      if (loopSet.has(src) && !hasDry) {
        lastStats = { tokens: req.length + 5, sampled: 5, prompt_tokens: req.length, seconds: 0.1, prompt_seconds: 0.02, loop: 2 };
        return { pieces: ["ok", "LOOPLOOP"], stats: () => lastStats as never };
      }
      if (failSet.has(src)) {
        lastStats = { tokens: req.length + 4, sampled: 4, prompt_tokens: req.length, seconds: 0.1, prompt_seconds: 0.02, loop: 1 };
        return { pieces: ["bad"], stats: () => lastStats as never };
      }
      const out = `[${src.toUpperCase()}]`;
      lastStats = {
        tokens: req.length + out.length,
        sampled: out.length + 1,
        prompt_tokens: req.length,
        seconds: 0.1,
        prompt_seconds: 0.02,
        loop: null,
      };
      return { pieces: Array.from(out), stats: () => lastStats as never };
    },
  };
  return { model, stats: () => lastStats };
}

function normalizeEvents(events: DocEvent[]): unknown[] {
  return events.map((ev) => {
    if (typeof ev === "string") return [ev];
    if (ev.type === "chunk") return ["chunk", ev.index, ev.count];
    if (ev.type === "withdrawn") return ["withdrawn", ev.characters];
    return ["cut", ev.reason];
  });
}

{
  const { model } = makeTsModel(["Aa. Bb."], ["Bb."]);
  const gen = pageTranslationNative(model, "Aa. Bb.\n\nCc.", "en", { chunkTokens: 100 });
  const events: DocEvent[] = [];
  let step = gen.next();
  while (!step.done) {
    events.push(step.value);
    step = gen.next();
  }
  assert.deepEqual(normalizeEvents(events), ref.ev1);
  assert.equal(applyDocEvents(events, "|"), ref.app1);
  assert.equal(step.value.chunks, ref.stats1.chunks);
  assert.equal(step.value.retries, ref.stats1.retries);
  assert.equal(step.value.cut, ref.stats1.cut);
}

{
  const { model } = makeTsModel(["Aa. Bb."], ["Bb."]);
  const gen = pageTranslationNative(model, "Aa. Bb.\n\nCc.", "en", { alone: true, chunkTokens: 100 });
  const events: DocEvent[] = [];
  let step = gen.next();
  while (!step.done) {
    events.push(step.value);
    step = gen.next();
  }
  assert.deepEqual(normalizeEvents(events), ref.ev2);
  assert.equal(applyDocEvents(events, "|"), ref.app2);
  assert.equal(step.value.chunks, ref.stats2.chunks);
  assert.equal(step.value.retries, ref.stats2.retries);
  assert.equal(step.value.cut, ref.stats2.cut);
}

// 5. Marian stretch split parity
const stretchesIn = Array.from({ length: 300 }, (_, i) => i);
assert.deepEqual(buildTranslationStretches(stretchesIn, 2), ref.stretches_py);

console.log(
  `translate-native-check: ok (${ref.split_cases.length} split cases, ${ref.jp_cases.length} ja/en checks, PFML3, DRY/alone retry+cut recovery, stretches: 100% Python parity)`,
);
