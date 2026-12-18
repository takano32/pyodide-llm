// Options, tokenizer, jinja2, blocks, and translation smoke checks split from tests/smoke.ts (T741).
import assert from "node:assert/strict";
import fs from "node:fs";

export async function runOptionsSmoke(pyodide: any, root: string, report: string) {
// T144: a file opened from a folder: the worker hands checkpoint_dtype() the model's options as they are, a JavaScript
// object, and it reads the form out of them (a Qwen3 with heads twice as wide as dim / heads)
{
  const header = [64, 96, 2, 4, 2, 320, 24];
  const form = { qk_norm: true, head_dim: 32, tokenizer_kind: "bpe" };
  const size = pyodide.runPython(`import llama2_convert
llama2_convert.checkpoint_size([64, 96, 2, 4, 2, 320, 24], "int8", {"qk_norm": True, "head_dim": 32})`);
  const engine = pyodide.pyimport("llm");
  if (engine.checkpoint_dtype(header, size, form) !== "int8") throw new Error("checkpoint_dtype() misread the options");
  let refused = false;
  try {
    engine.checkpoint_dtype(header, size, { qk_norm: true });
  } catch {
    refused = true;
  }
  if (!refused) throw new Error("checkpoint_dtype() took the file without its head_dim");
  engine.destroy();
}
// T151: the CPU's sampling in JavaScript (src/runtime/shaders.js's penalizeLikeCpu and sampleLikeCpu: what /benchmark/ holds
// the GPU's SAMPLE to) is the kernel's: the same logits, history and random number, the same penalized logits and the
// same token (or, as above, a neighbour of about the same logit where rounding moves a border: the kernel's exp() is a
// polynomial, JavaScript's is not)
{
  const { penalizeLikeCpu, sampleLikeCpu } = await import("../lib/likecpu.ts");
  // T3148.1.2: deterministic seeded PRNG (mulberry32) so sampling smoke checks are flake-free
  let rngState = 20261218 >>> 0;
  const rand = (): number => {
    rngState = (rngState + 0x6d2b79f5) >>> 0;
    let t = rngState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  pyodide.runPython(`
def kernel_dried(buffer, written, breakers, multiplier, base, allowed, last):
    """T668: the logits after DRY on the kernels"""
    logits = np.frombuffer(buffer.to_bytes(), dtype=np.float32).copy()
    settings = llm.Sampling(dry_multiplier=multiplier, dry_base=base, dry_allowed_length=allowed, dry_penalty_last_n=last)
    on_kernels.drawing(settings, None, frozenset(int(token) for token in breakers))(logits, [1], [int(token) for token in written])
    return logits.tobytes()
def kernel_pick(buffer, temperature, topp, value, history, penalty, top_k=0, min_p=0.0, presence=0.0, written=None):
    logits = np.frombuffer(buffer.to_bytes(), dtype=np.float32).copy()
    if penalty != 1.0 or presence != 0.0:
        tokens = [int(token) for token in history]
        # (T546: the latest written of the history sampled, the presence penalty's: generate()'s written)
        kernel_penalize(logits, tokens, penalty, presence, None if written is None else tokens[len(tokens) - written:])
    return kernel_sample(logits, temperature, topp, Fixed(value), top_k, min_p), logits.tobytes()
`);
  const pick = pyodide.globals.get("kernel_pick"), vocab = pyodide.globals.get("fast").vocab_size;
  let cases = 0, same = 0;
  for (const spread of [0.5, 2, 6, 12]) {
    for (const topp of [0.9, 0.5, 1]) {
      for (const temperature of [0.7, 1.3, 0]) {
        for (const penalty of [1, 1.3]) {
          for (const value of [0, rand(), 1 - 1e-12]) {
            const logits = new Float32Array(vocab).map(() => spread * Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()));
            // the window: 64 of the most likely (a repeated one among them) and older tokens that must not count
            const ranked = [...logits.keys()].sort((a, b) => logits[b] - logits[a]);
            const history = [...ranked.slice(0, 10), ...ranked.slice(10, 70), ranked[12], ranked[ranked.length - 1], ranked[ranked.length - 2]];
            const result = pick(new Uint8Array(logits.buffer), temperature, topp, value, history, penalty);
            const [theirs, penalized] = result.toJs();
            result.destroy();
            const ours = Float32Array.from(logits);
            penalizeLikeCpu(ours, history, penalty);
            if (!ours.every((v, i) => v === new Float32Array(penalized.buffer, penalized.byteOffset, vocab)[i])) {
              throw new Error(`penalizeLikeCpu is not the kernel's penalize (penalty ${penalty})`);
            }
            const token = sampleLikeCpu(ours, temperature, topp, value);
            if (token !== theirs && !(Math.abs(ours[token] - ours[theirs]) < 1e-3)) {
              throw new Error(`sampleLikeCpu picked ${token}, the kernel ${theirs} (spread ${spread}, top-p ${topp}, T ${temperature}, r ${value})`);
            }
            cases++;
            same += Number(token === theirs);
          }
        }
      }
    }
  }
  // T274: with a top-k, a min-p and a presence penalty too
  let narrowedCases = 0, narrowedSame = 0;
  for (const spread of [2, 6]) {
    for (const topk of [0, 20, 64]) {
      for (const topp of [1, 0.5]) {
        // (a min-p of 1 keeps the most probable alone: a comparison that leaves out the equal fails there; a repetition
        // penalty of 1 with a presence penalty is a penalty still)
        for (const minp of [0, 0.05, 1]) {
          // (T546: and the presence penalty's on the latest 10 of the history alone, the sampled ones, which hold the 4th
          // most likely again; the 3rd, 5th and the rest of the 40 before are the prompt's)
          for (const [presence, repetition, written] of [[0, 1.1], [1.5, 1.1], [1.5, 1], [1.5, 1.1, 10], [1.5, 1, 0]]) {
            for (const value of [0, rand(), 1 - 1e-12]) {
              const logits = new Float32Array(vocab).map(() => spread * Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()));
              const ranked = [...logits.keys()].sort((a, b) => logits[b] - logits[a]);
              const history = [...ranked.slice(0, 40), ranked[3], ranked[ranked.length - 1]];
              const result = pick(new Uint8Array(logits.buffer), 0.7, topp, value, history, repetition, topk, minp, presence, written);
              const [theirs, penalized] = result.toJs();
              result.destroy();
              const ours = Float32Array.from(logits);
              penalizeLikeCpu(ours, history, repetition, presence, written);
              if (!ours.every((v, i) => v === new Float32Array(penalized.buffer, penalized.byteOffset, vocab)[i])) {
                throw new Error(`T274: penalizeLikeCpu is not the kernel's penalize (presence ${presence}, written ${written})`);
              }
              const token = sampleLikeCpu(ours, 0.7, topp, value, topk, minp);
              if (token !== theirs && !(Math.abs(ours[token] - ours[theirs]) < 1e-3)) {
                throw new Error(`T274: sampleLikeCpu picked ${token}, the kernel ${theirs} (spread ${spread}, top-k ${topk}, top-p ${topp}, min-p ${minp}, r ${value})`);
              }
              narrowedCases++;
              narrowedSame += Number(token === theirs);
            }
          }
        }
      }
    }
  }
  if (narrowedSame < 0.95 * narrowedCases) throw new Error(`T274: sampleLikeCpu picked the kernel's token in ${narrowedSame} of ${narrowedCases} cases only`);
  // T668: DRY's penalty in JavaScript (shaders/likecpu.ts's dryLikeCpu(), no shader's) is the kernel's, bit for bit
  {
    const { dryLikeCpu } = await import("../lib/likecpu.ts");
    const dried = pyodide.globals.get("kernel_dried");
    let changed = 0;
    for (let round = 0; round < 60; round++) {
      const sorts = 2 + (round % 6), length = Math.floor(rand() * 200);
      const written = Array.from({ length }, () => Math.floor(rand() * sorts)), breakers = round % 3 ? [round % 5] : [];
      for (const [multiplier, base, allowed, last] of [[0.8, 1.75, 2, -1], [1.5, 2, 0, 40], [0.7, 1e30, 1, 64], [0.3, 1, 3, -1]]) {
        const logits = new Float32Array(vocab).map(() => 4 * (rand() - 0.5));
        const theirs = dried(new Uint8Array(logits.buffer), written, breakers, multiplier, base, allowed, last).toJs();
        const ours = Float32Array.from(logits);
        dryLikeCpu(ours, written, new Set(breakers), multiplier, base, allowed, last);
        const kernel = new Float32Array(theirs.buffer, theirs.byteOffset, vocab);
        if (!ours.every((v, i) => v === kernel[i])) throw new Error(`T668: dryLikeCpu is not the kernel's dry() (${[multiplier, base, allowed, last]}, ${written.slice(-30)})`);
        changed += ours.some((v, i) => v !== logits[i]) ? 1 : 0;
      }
    }
    dried.destroy();
    if (changed < 100) throw new Error(`T668: DRY penalized ${changed} of 240 cases only`);
    console.log(`T668: dryLikeCpu is the kernel's dry() in 240 cases (${changed} penalized)`);
  }
  console.log(`T274: sampleLikeCpu picked the kernel's token in ${narrowedSame} of ${narrowedCases} cases with a top-k, a min-p and a presence penalty`);
  // T178: the few tokens above the floor under a low top-p, as the kernel's check above: the most probable one alone
  for (const above of [2, 3, 5]) {
    const logits = new Float32Array(vocab).fill(-100);
    for (let k = 0; k < above; k++) logits[k] = 5 + 0.1 * k;
    for (const topp of [0.05, 0.1, 0.2]) {
      for (const temperature of [0.1, 1]) {
        for (const value of [0, 0.5, 1 - 1e-12]) {
          const result = pick(new Uint8Array(logits.buffer), temperature, topp, value, [], 1);
          const [theirs] = result.toJs();
          result.destroy();
          const token = sampleLikeCpu(logits, temperature, topp, value);
          if (token !== above - 1 || theirs !== above - 1) {
            throw new Error(`T178: sampleLikeCpu picked ${token}, the kernel ${theirs} of ${above} (top-p ${topp}, T ${temperature}, r ${value})`);
          }
        }
      }
    }
  }
  // T195: the logits the kernel and NumPy stop on (a NaN or +inf anywhere, all -inf), sampleLikeCpu stops on too; some
  // -inf among finite logits it draws from as the kernel does
  const spoilt: [string, Float32Array][] = [];
  for (const bad of [NaN, Infinity]) {
    for (const where of [0, 5, vocab - 1]) {
      const logits = new Float32Array(vocab).map(() => 4 * rand());
      logits[where] = bad;
      spoilt.push([`${bad} at ${where}`, logits]);
    }
  }
  spoilt.push(["all -inf", new Float32Array(vocab).fill(-Infinity)]);
  for (const [name, logits] of spoilt) {
    for (const [temperature, topp] of [[0.7, 0.9], [0.7, 1], [0, 0.9]]) {
      let threw = false;
      try {
        sampleLikeCpu(logits, temperature, topp, 0.5);
      } catch {
        threw = true;
      }
      if (!threw) throw new Error(`T195: sampleLikeCpu drew a token from logits with ${name} (T ${temperature}, top-p ${topp})`);
    }
  }
  const masked = new Float32Array(vocab).map((_, i) => (i % 7 === 0 ? -Infinity : 4 * rand()));
  for (const topp of [0.9, 1]) {
    for (const value of [0, 0.5, 1 - 1e-12]) {
      const result = pick(new Uint8Array(masked.buffer), 0.7, topp, value, [], 1);
      const [theirs] = result.toJs();
      result.destroy();
      const token = sampleLikeCpu(masked, 0.7, topp, value);
      if (!Number.isFinite(masked[token]) || (token !== theirs && !(Math.abs(masked[token] - masked[theirs]) < 1e-3))) {
        throw new Error(`T195: sampleLikeCpu picked ${token}, the kernel ${theirs}, among -inf logits (top-p ${topp}, r ${value})`);
      }
    }
  }
  pick.destroy();
  if (same < 0.95 * cases) throw new Error(`sampleLikeCpu picked the kernel's token in ${same} of ${cases} cases only`);
  console.log(`T151: sampleLikeCpu picked the kernel's token in ${same} of ${cases} cases (the rest a neighbour of the same logit)`);
}
// T178: llm-jp-3 150M under a low temperature and top-p, as a visitor may set them (the page takes top-p from 0.05):
// before, all 8 runs of 160 tokens here ended in an IndexError (the kernel drew a word outside the vocabulary; none
// did in 64 tokens: it comes when the penalty has flattened the few likely tokens of a loop)
if (fs.existsSync(root + "llm-jp-3-150m.bin")) {
  const { MODELS } = await import("../../src/models.ts");
  const entry = MODELS.find((m) => m.id === "llm-jp-3-150m") as any;
  assert.ok(entry);
  pyodide.FS.writeFile("llm-jp.bin", fs.readFileSync(root + entry.checkpoint));
  pyodide.FS.writeFile("llm-jp.tokenizer.bin", fs.readFileSync(root + entry.tokenizer));
  pyodide.globals.set("OPTIONS", pyodide.toPy(entry.options));
  console.log(pyodide.runPython(`
import gc
llmjp = kernel_llama(read("llm-jp.bin"), read("llm-jp.tokenizer.bin"), **OPTIONS)
written = []
for temperature, topp in ((0.1, 0.1), (0.1, 0.05)):
    for seed in range(4):
        written.append("".join(llmjp.generate(${JSON.stringify(entry.prompt)}, steps=160, temperature=temperature, topp=topp,
                                              repetition_penalty=${entry.generation.repetition_penalty}, seed=seed)))
llmjp.release(); del llmjp; gc.collect()
f"T178: llm-jp-3 150M wrote {len(written)} texts at a low temperature and top-p, the first: {written[0]!r}"
`));
}
// T257: a sentencepiece BPE model written out as a tokenizer.json (a Gemma's, without the dummy prefix, and a Llama
// tokenizer's, with it), through the converter and the engine inside Pyodide: the ids are the definition's, and the
// ones pytest holds a 64-bit Python and the tokenizers library to (tests/lib/spelled_bpe_cases.py's number)
console.log(pyodide.runPython(`
import json, llama2_convert, llm, spelled_bpe_cases as spelled
import convert.tokenizer
read_ids = []
for dummy in (False, True):
    file = json.loads(json.dumps(spelled.spec(dummy)))
    options, pieces = llama2_convert.tokenizer_json_options(file), list(llama2_convert.tokenizer_json_pieces(file))
    assert options == {"tokenizer_kind": "bpe", "prefixed": "every" if dummy else "never"}, options
    written = llm.Tokenizer(llama2_convert.tokenizer_bin(pieces, len(pieces)), len(pieces), kind="bpe", prefixed=options["prefixed"])
    ids = [written.encode(text, spelled.SPECIALS) for text in spelled.TEXTS]
    assert ids == [spelled.by_the_definition(file, text, spelled.SPECIALS) for text in spelled.TEXTS], "T257: the engine's ids are not the definition's"
    assert spelled.digest(ids) == spelled.IDS[dummy], "T257: Pyodide's ids are not a 64-bit Python's"
    read_ids += ids
    lacking = {**file, "model": {**file["model"], "merges": file["model"]["merges"][1:]}}
    try:
        list(llama2_convert.tokenizer_json_pieces(lacking))
        raise AssertionError("T257: merges the engine would not follow were taken")
    except ValueError as error:
        assert "merges its pieces" in str(error)
f"T257: a sentencepiece BPE written out as a tokenizer.json: {len(read_ids)} texts read as natively, {sum(map(len, read_ids))} tokens"
`));
// T649.3: PLaMo's breaks (T649.1's option of the tokenizer, a dict) as the worker hands them to the engine: a JavaScript
// object among the keyword arguments of Llama.callKwargs(), a proxy in Python, which the tokenizer took for a dict and
// failed on (a TypeError, the first time a page loaded PLaMo 3 Translate)
{
  const llama = pyodide.pyimport("llm").Llama.callKwargs(pyodide.runPython('read("tiny-lm.bin")'), pyodide.runPython('read("tiny-lm.tokenizer.bin")'),
    { dtype: "int8", tokenizer_kind: "unigram", breaks: { spaces: 2, repeats: 4 } });
  pyodide.globals.set("MADE", llama);
  const pattern = pyodide.runPython("MADE.tokenizer.breaks.pattern");
  pyodide.runPython("del MADE");
  llama.destroy();
  if (pattern !== "((.)\\2{3,}| {2,})") throw new Error(`T649.3: the breaks handed from JavaScript make ${pattern}`);
  console.log("T649.3: PLaMo's breaks handed from JavaScript are read");
}
// T684: what an entry of the list sets over its vocabulary's config.json, as the worker hands the model to the conduct
// (conduct.ts's conductOf(): its hf through toPy()): the keys set, an array among them, and a key of no table refused
// by its name before anything else is asked for
{
  const module = pyodide.pyimport("convert.conduct");
  const hf = (overrides: object) => pyodide.toPy(JSON.parse(JSON.stringify({ repo: "a/b", revision: "0", weights: "m.gguf",
    vocabulary: { repo: "c/d", revision: "1", overrides } })));
  const steps = module.conduct(hf({ eos_token_id: [2, 3], max_position_embeddings: 4096 }));
  const first = steps.next().value.toJs();
  const second = steps.next('{"model_type": "llama", "eos_token_id": 1}').value.toJs();
  steps.return();
  const set = JSON.parse(module.overridden('{"eos_token_id": 1}', pyodide.toPy({ eos_token_id: [2, 3] })));
  let refused = "";
  const wrong = module.conduct(hf({ rope_theta: 1 }));
  wrong.next();
  try {
    wrong.next('{"model_type": "llama"}');
  } catch (error) {
    refused = String(error);
  }
  module.destroy();
  if (first.join(" ") !== "text vocabulary config.json" || second[0] !== "range" || second[2] !== "m.gguf"
      || JSON.stringify(set) !== '{"eos_token_id":[2,3]}' || !/rope_theta over config\.json/.test(refused)) {
    throw new Error(`T684: what the list sets over config.json, handed from JavaScript: ${first} / ${second} / ${JSON.stringify(set)} / ${refused}`);
  }
  console.log("T684: what the list sets over the vocabulary's config.json, handed from JavaScript, is read");
}
// T617: an entry's replaced (rinna's "<NL>" for a newline, an array of arrays) as the worker hands it to the engine:
// read in, and what is written turned back, through Pyodide's proxies
{
  const llama = pyodide.pyimport("llm").Llama.callKwargs(pyodide.runPython('read("tiny-lm.bin")'), pyodide.runPython('read("tiny-lm.tokenizer.bin")'),
    { dtype: "int8", tokenizer_kind: "unigram", replaced: [["\n", "<NL>"]] });
  pyodide.globals.set("MADE", llama);
  const read = pyodide.runPython(`
from engine.tokenizer import Unreplaced
out = Unreplaced(MADE.tokenizer.replaced)
(MADE.tokenizer.encode("a\\nb") == MADE.tokenizer.encode("a<NL>b"), [out("a<N"), out("L>b"), out("", final=True)] == ["a", "\\nb", ""])`).toJs();
  pyodide.runPython("del MADE");
  llama.destroy();
  if (!read[0] || !read[1]) throw new Error(`T617: the replaced handed from JavaScript are not read (in ${read[0]}, out ${read[1]})`);
  console.log("T617: an entry's replaced handed from JavaScript are read");
}
// T258: the tokenizer's stripped (a dict of arrays: the specials that take in the whitespace beside them, a Phi-3's
// <|user|> and <|end|>) as the worker hands it to the engine, through Pyodide's proxies
{
  const llama = pyodide.pyimport("llm").Llama.callKwargs(pyodide.runPython('read("tiny-lm.bin")'), pyodide.runPython('read("tiny-lm.tokenizer.bin")'),
    { dtype: "int8", tokenizer_kind: "unigram", stripped: { right: ["</s>"] } });
  pyodide.globals.set("MADE", llama);
  const read = pyodide.runPython(`
specials = ("</s>",)
(MADE.tokenizer.encode("a</s> \\n b", specials) == MADE.tokenizer.encode("a</s>b", specials),
 MADE.tokenizer.encode("a \\n</s>b", specials) != MADE.tokenizer.encode("a</s>b", specials))`).toJs();
  pyodide.runPython("del MADE");
  llama.destroy();
  if (!read[0] || !read[1]) throw new Error(`T258: the stripped handed from JavaScript are not read (right ${read[0]}, left alone ${read[1]})`);
  console.log("T258: the tokenizer's stripped handed from JavaScript are read");
}
// T235: an entry's rope_scaling: {} (src/models/formats.ts's PLAIN_ROPE) as the worker hands it to the engine: a
// JavaScript object among the keyword arguments of Llama.callKwargs(), which Python sees as a proxy. The tables are the
// plain ones to the bit, and yarn's magnitude is off; the same object with yarn in it scales them
{
  const yarn = { rope_type: "yarn", factor: 4.0, original_max_position_embeddings: 8192 };
  const made = (options: Record<string, unknown>) => {
    const llama = pyodide.pyimport("llm").Llama.callKwargs(pyodide.runPython('read("tiny-lm.bin")'), pyodide.runPython('read("tiny-lm.tokenizer.bin")'),
      { dtype: "int8", tokenizer_kind: "unigram", ...options });
    pyodide.globals.set("MADE", llama);
    const said = JSON.parse(pyodide.runPython("import json, hashlib\njson.dumps([MADE.rope_magnitude, hashlib.sha256(MADE.freq_cis_real.tobytes() + MADE.freq_cis_imag.tobytes()).hexdigest()])"));
    pyodide.runPython("del MADE");
    llama.destroy();
    return said;
  };
  // (the worker's merge: a kept conversion's options, which say yarn, under the entry's)
  const kept = { rope_scaling: yarn }, entry = { rope_scaling: {} };
  const [none, plain, scaled] = [made({}), made({ ...kept, ...entry }), made(kept)];
  assert.deepEqual(plain, none, "rope_scaling: {} of an entry is not the plain RoPE in the engine");
  assert.equal(plain[0], 1);
  assert.ok(Math.abs(scaled[0] - (0.1 * Math.log(4) + 1)) < 1e-12 && scaled[1] !== plain[1], "yarn in the options did not scale the tables");
  // T258.2: longrope, its short factors an array (Phi-4 mini's, as its conversion's options say it), through the proxies
  // (a short factor for every pair of tiny-lm's heads, which it turns whole: dim / heads / 2)
  const pairs = pyodide.runPython("import struct\n(lambda header: header[0] // header[3] // 2)(struct.unpack_from('<7i', read('tiny-lm.bin'), 0))");
  const longrope = made({ rope_scaling: { rope_type: "longrope", short_factor: Array.from({ length: pairs }, (_, at) => 1 + at / 8),
    attention_factor: 1.25, original_max_position_embeddings: 4096 } });
  assert.ok(longrope[0] === 1.25 && longrope[1] !== plain[1], "longrope in the options did not scale the tables");
  // T454: and a float32 file (stories260K's), which has tables of its own: the options' yarn makes them, over the file's,
  // the tables engine/tensors.py's rope_tables() makes of an int8 file to the bit; options that say none read the file's
  const tables = (options: Record<string, unknown>) => {
    const llama = pyodide.pyimport("llm").Llama.callKwargs(pyodide.runPython('read("stories260K.bin")'), pyodide.runPython('read("tok512.bin")'),
      { dtype: "float32", ...options });
    pyodide.globals.set("MADE", llama);
    const said = JSON.parse(pyodide.runPython(`import json, hashlib
from engine.tensors import rope_tables
made = rope_tables("llama", MADE.seq_len, MADE.head_size, MADE.head_size, "int8", MADE_THETA, MADE_SCALING)
json.dumps([hashlib.sha256(MADE.freq_cis_real.tobytes() + MADE.freq_cis_imag.tobytes()).hexdigest(),
            hashlib.sha256(made[0].tobytes() + made[1].tobytes()).hexdigest()])`));
    pyodide.runPython("del MADE");
    llama.destroy();
    return said;
  };
  pyodide.globals.set("MADE_THETA", 10000.0);
  pyodide.globals.set("MADE_SCALING", pyodide.toPy(yarn));
  const [file, made32] = [tables({}), tables({ rope_scaling: yarn })];
  pyodide.runPython("del MADE_THETA, MADE_SCALING");
  assert.ok(made32[0] === made32[1] && made32[0] !== file[0], "a float32 file's engine did not make its tables of the options' yarn");
  console.log("T235, T454: the options' RoPE scaling handed from JavaScript makes the tables (of a float32 file too)");
}
// T397: the converter reads a chat template with jinja2, which Pyodide has once the package is loaded, as the worker
// loads it before a conversion (worker/pyodide.ts's templatePackage()). T640.14: without it, a template read raises
// (the conversion fails as one without NumPy does); with it, a template that calls a macro (Qwen3.5's, LFM2's) is read
{
  const check = (loaded: boolean) => pyodide.runPython(`
import sys, time
import llama2_convert
macro = "{% macro text(m) %}{{ m.content }}{% endmacro %}<|im_start|>user\\n{{ text(messages[0]) }}<|im_end|>\\n{{ strftime_now('%d %b %Y') }}"
began = time.perf_counter()
try:
    llama2_convert.jinja_environment()
    there = True
except ImportError:
    there = False
assert there == ${loaded ? "True" : "False"}, "jinja2 is ${loaded ? "not " : ""}there"
seconds = time.perf_counter() - began
try:
    turn = llama2_convert.one_turn(macro, {})
except ImportError:
    turn = ImportError
assert turn == ${loaded ? '"<|im_start|>user\\n{prompt}<|im_end|>\\n{date:%d %b %Y}"' : "ImportError"}, turn
if there:
    chatml = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}{{ '<|im_start|>assistant\\n' }}"
    assert llama2_convert.one_turn(chatml, {}) == "<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n"
llama2_convert.jinja_environment.cache_clear()  # (asked once: the next check asks again)
seconds
`);
  check(false);
  await pyodide.loadPackage("jinja2", { messageCallback: () => {} });
  report += `, jinja2's environment in ${(check(true) * 1000).toFixed(0)} ms`;
}
// T363.5: a model kept as llama.cpp's blocks, built as the worker builds one: its options a JavaScript object (the
// form's kinds with a list for a stack, tiled), the plan Python's dict made an object of on the way to forward.ts, the
// blocks' kernels beside the others. Its logits are the engine in NumPy's (which reads the blocks by the converter's
// readers) but for the 8 bits the kernels round the activations to (tests/kernels/blocks-forward-check.ts has the lines)
{
  pyodide.FS.writeFile("made_up.py", fs.readFileSync(new URL("../make/made_up.py", import.meta.url)));
  pyodide.FS.writeFile("made_up_blocks.py", fs.readFileSync(new URL("../make/made_up_blocks.py", import.meta.url)));
  pyodide.FS.writeFile("made_up_pack.py", fs.readFileSync(new URL("../make/made_up_pack.py", import.meta.url)));
  const types = ["Q2_K", "Q4_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS"];
  const stacks = { wq: 2, wg: 2, wk: 2, wv: 2, wo: 2, wqkv: 6, wz: 6, wout: 6, w1: 8, w2: 8, w3: 8 };
  const options = { arch: "qwen35", head_dim: 64, rotary: 16, tiled: true, linear: { every: 4, key_heads: 2, value_heads: 6, key_dim: 64, value_dim: 128, conv: 4 },
    kinds: { ...Object.fromEntries(Object.entries(stacks).map(([name, layers], at) => [name, Array.from({ length: layers }, (_, l) => types[(at + 3 * l) % 10])])), token_embedding_table: "IQ1_M", wcls: "IQ3_S" } };
  pyodide.globals.set("blocks_options", pyodide.toPy(options));
  pyodide.runPython(`
import importlib
importlib.invalidate_caches()
import made_up
blocks_form = {key: value for key, value in blocks_options.items() if key != "rotary"}
blocks_file = made_up.checkpoint([256, 512, 8, 4, 2, -320, 24], blocks_form, "int8", tensor=made_up.uniform(11), blocks=made_up.drawn_blocks(3))
blocks_vocabulary = made_up.pack_tokenizer(made_up.tiny_vocab(320))
`);
  const quick = pyodide.globals.get("kernel_llama").callKwargs(pyodide.globals.get("blocks_file"), pyodide.globals.get("blocks_vocabulary"), { dtype: "int8", ...options });
  pyodide.globals.set("blocks_quick", quick);
  const far = pyodide.runPython(`
import numpy as np
slow = llm.Llama(blocks_file, blocks_vocabulary, dtype="int8", **blocks_options)
assert blocks_quick.backend == "SIMD kernels, llama.cpp's blocks, relaxed SIMD", blocks_quick.backend
worst, largest = 0.0, 0.0
for pos, token in enumerate([5, 17, 3, 250, 9, 9]):
    want, got = slow.forward(token, pos), blocks_quick.forward(token, pos)
    worst, largest = max(worst, float(np.abs(want - got).max())), max(largest, float(np.abs(want).max()))
assert np.isfinite(worst) and worst <= 0.05 * largest, f"the page's engine on llama.cpp's blocks is {worst} from NumPy's, whose largest logit is {largest}"
blocks_quick.external_forward.release()
worst / largest
`);
  report += `, a model of llama.cpp's blocks within ${far.toExponential(1)} of NumPy's`;
}
// T669: a translation as the worker asks for one (worker/translate.ts's translating(): engine/document.py's
// page_translation() called with a JavaScript object of what the page said, its generator read as worker.ts's
// generate() reads it: a text, or a tuple of what goes on besides). The model is a stand-in of a PLaMo 3 Translate (its
// tokenizer's marks and a character a token; a generate() that answers the next of its answers, the first a loop): the
// request is the automatic target's, the form said reaches it, what ran away is taken back in code points (𠮷 is one)
// and, on the GPU alone, cut without DRY's try
{
  pyodide.runPython(`
from engine.pfml import mark
class StandInTokenizer:
    index = {mark(name).encode(): 1000 + at for at, name in enumerate(("tag", "msg", "key", "val", "index", "item"))}
    def encode(self, text, literal=False):
        return [ord(char) for char in text]
class StandInTranslator:
    def __init__(self, answers):
        self.tokenizer, self.seq_len, self.answers, self.asked, self.stats = StandInTokenizer(), 4096, list(answers), [], {}
    def generate(self, request, steps=256, echo=True, loops=False, **settings):
        self.asked.append((list(request), settings))
        pieces, loop = self.answers.pop(0)
        written = sum(map(len, pieces))
        self.stats = {"tokens": len(request) + written, "sampled": written + 1, "prompt_tokens": len(request), "seconds": 1.0,
                      "prompt_seconds": 0.5, "loop": loop}
        yield from pieces
`);
  const read = (alone: boolean) => {
    const model = pyodide.runPython('StandInTranslator([(["𠮷x"], 1), (["Y"], None)])');
    const pieces = pyodide.pyimport("engine.document").page_translation.callKwargs(model, "Aa.", { temperature: 0, target: "auto", form: "polite", alone });
    const said: unknown[] = [];
    for (let next = pieces.next(); !next.done; next = pieces.next()) {
      const value = next.value;
      if (typeof value === "string") said.push(value);
      else {
        said.push(value.toJs());
        value.destroy();
      }
    }
    pieces.destroy();
    pyodide.globals.set("MADE", model);
    const asked = JSON.parse(pyodide.runPython(`import json
from engine.pfml import pfml_tokens
json.dumps([MADE.asked[0][0] == pfml_tokens(MADE.tokenizer, "Aa.", "ja", form="polite"), [settings for _, settings in MADE.asked],
            MADE.stats["chunks"], MADE.stats["cut"]])`));
    pyodide.runPython("del MADE");
    model.destroy();
    return { said, asked };
  };
  const [cpu, gpu] = [read(false), read(true)];
  const want = { cpu: [["chunk", 0, 1], "𠮷x", ["withdrawn", 2], "Y"], gpu: [["chunk", 0, 1], "𠮷x", ["withdrawn", 1], ["cut", "loop"]] };
  if (JSON.stringify(cpu.said) !== JSON.stringify(want.cpu) || JSON.stringify(gpu.said) !== JSON.stringify(want.gpu)
      || !cpu.asked[0] || cpu.asked[1].length !== 2 || cpu.asked[1][1].dry_multiplier !== 0.8 || cpu.asked[3] !== 0
      || JSON.stringify(gpu.asked.slice(1)) !== JSON.stringify([[{ temperature: 0 }], 1, 1])) {
    throw new Error(`T669: a translation handed from JavaScript: ${JSON.stringify(cpu)} / ${JSON.stringify(gpu)}`);
  }
  console.log("T669: a translation asked from JavaScript tells its chunk, what it takes back (in code points) and its cut");
  // T670: the page's context (a text) and glossary (an array of [term, translation] arrays: JsProxies in Python, which
  // page_translation() unwraps) reach the request as pfml_tokens() puts them
  const model = pyodide.runPython('StandInTranslator([(["X"], None)])');
  const pieces = pyodide.pyimport("engine.document").page_translation.callKwargs(model, "Aa.",
    { target: "ja", context: "a manual", glossary: [["PLaMo", "プラモ"], ["cat", "猫"]] });
  for (let next = pieces.next(); !next.done; next = pieces.next()) next.value?.destroy?.();
  pieces.destroy();
  pyodide.globals.set("MADE", model);
  const glossed = pyodide.runPython(`MADE.asked[0][0] == pfml_tokens(MADE.tokenizer, "Aa.", "ja", context="a manual",
                                                                    glossary=[("PLaMo", "プラモ"), ("cat", "猫")])`);
  pyodide.runPython("del MADE");
  model.destroy();
  if (glossed !== true) throw new Error("T670: the context and the glossary handed from JavaScript are not the request's");
  console.log("T670: a translation asked from JavaScript with a context and a glossary asks with them");
}
  return report;
}
