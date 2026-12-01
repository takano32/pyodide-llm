// plans.ts
// What createForward() is handed for a made-up header, without Pyodide and without built kernels: the plan Python
// makes (by the native Python: where every tensor is, llm's external_tensors(), and the plan itself,
// engine/plan.py's forward_plan()) and kernels that do nothing. For the checks that run forward.js on its own:
// tests/runtime/memory-check.ts (T130), tests/unchanged/unchanged-calls.ts (T346) and tests/gpu/gpu-alone-check.ts (T450).
//   const { plansOf, planOf, FORM, empty, nothing } = plans(<the repository's root, a URL or a path>)
// T375.2: planOf() writes no plan by hand any more. The engine reads the facts of a model's layers from the plan, and
// a second writer of them here would be the copy T375 takes away: the plan is Python's own, with the few things a
// check sets for itself laid over it (planOf() says which).
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { treeOf } from "../tree.ts";

// the plan Python hands createForward (llm's external_tensors()), for a header, a form and a dtype:
// where every tensor is, and the bytes of the RoPE tables Python computes (the checkpoint's size is where the places end)
const python = `
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import llama2_convert, llm as L

def keeps_int8(header, form, dtype):
    # the engine's own condition for keeping int8: the int8 kernels work on groups of 32 only (T229: and the rows of a
    # linear-attention layer's output matrix, its value heads together)
    dim, hidden, _, heads, kv_heads = header[:5]
    head = form["head_dim"] or dim // heads
    linear = L.linear_form(form["linear"])
    return dtype in ("int8", *L.PACKED) and all(n % 32 == 0 for n in (dim, heads * head, kv_heads * head, hidden)) \
        and (linear is None or L.linear_widths(linear)[2] % 32 == 0)

def plan_of(header, form, dtype, scaling=None):
    # where every tensor is: external_tensors(), the rows of engine/layout.py placed (T359)
    tensors = L.external_tensors(header, dtype, form)
    head_size = form["head_dim"] or header[0] // header[3]
    # (T331.2: the model's tables are of its widest heads: a Gemma 4's full-attention layers')
    wide = form.get("wide") or {}
    table = header[6] * (max(head_size, wide.get("head_dim", 0)) // 2) * 4
    # (T454: a float32 file's too where the options say a scaling: engine/tensors.py's rope_tables())
    made = form["arch"] == "gpt2" or dtype != "float32" or scaling is not None
    derived = {"freq_cis_real": table, "freq_cis_imag": table} if made else {}
    if local_of(header, form):
        # (T261: the tables of the local layers, which no file has)
        local = header[6] * (head_size // 2) * 4
        derived.update({"local_cis_real": local, "local_cis_imag": local})
    # (the tensors by name: the order of a dict is not what the plan says, and tests/unchanged/unchanged-calls.ts hashes this whole)
    return {"header": header, "form": form, "dtype": dtype, **({"scaling": scaling} if scaling is not None else {}), "size": llama2_convert.checkpoint_size(header, dtype, form),
            "tensors": dict(sorted(tensors.items())), "derived": derived, "keep_int8": bool(keeps_int8(header, form, dtype)), "head_size": head_size}

def local_of(header, form):
    # T261: a made-up model's local layers, where its architecture may have such (a tree before T261 has none that may):
    # all but every third layer, a window of 8 positions
    if not getattr(L.layout_of(form["arch"]), "local", False):
        return None
    return {"layers": [layer for layer in range(header[2]) if (layer + 1) % 3], "window": 8, "rope_theta": 100.0}

def engines_plan(header, form, dtype):
    # T375.2: the plan the engine is handed, as Python makes it for a model (engine/plan.py's forward_plan(), from the
    # header, the form and the dtype alone): a made-up model's options are a Qwen3.5's RoPE over a quarter of a head and a
    # GPT-NeoX's parallel residual. Its rotated basis and its RoPE tables are planOf()'s (the bytes of neither matter
    # to a kernel that does nothing), and its final norm has no outlier channels (planOf() says how many there are)
    dims = L.Dims(header, form)
    flat = lambda offset, length: np.ones(length // 4, dtype=np.float32).tobytes()
    local = local_of(header, form)
    # (T510: a plan of local layers is refused without their tables; planOf() puts its own zeros in their place)
    tables = (np.zeros(1, dtype=np.float32),) * 2 if local else None
    plan = L.forward_plan(dims, dtype, flat, int8=bool(keeps_int8(header, form, dtype)), kv_start=header[6],
                          rotary=dims.head_size // 4 if form["linear"] else 0, parallel_residual=form["arch"] == "neox",
                          local_tables=tables, **({"local": local} if local else {}))
    return {**plan, "derived": {}}

def both(header, form, dtype, scaling=None):
    # (T510.1: and the local layers among the options footprint() is asked with, as a model's options carry them)
    local = local_of(header, form)
    return {**plan_of(header, form, dtype, scaling), "plan": engines_plan(header, form, dtype),
            **({"form": {**form, "local": {"layers": local["layers"], "window": local["window"]}}} if local else {})}

print(json.dumps([both(**s) for s in json.loads(sys.stdin.read())]))
`;
// (the tree's Python sources are where tests/tree.ts finds them: the script is given the folder)
const plansIn = (root: string | URL) => (shapes: unknown[]) => {
  const folder = typeof root === "string" ? root : fileURLToPath(root);
  return JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c", python, treeOf(folder).python()], { cwd: folder, input: JSON.stringify(shapes), maxBuffer: 1 << 28 }).toString());
};
export const FORM = { bias: false, arch: "llama", qk_norm: false, head_dim: 0, linear: null, rotated: null, convolution: null };

// what createForward is handed: Python's plan of the model (p.plan), and over it what a check sets for itself: whether the
// kernels are the relaxed ones, kv_start where the cache starts, the outlier channels of the final norm there are
// (footprint() counts the most there can be for every int8 model: the second part asks for them), the block of a rotated
// basis (the form's) and the bytes Python computes, as many zeros: the RoPE tables (p.derived) and, T237's review, of a
// rotated basis a float32 for every value of every width a matrix reads (the plan's widths say which)
export const empty = new WebAssembly.Module(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
export type PlannedModel = {
  header: number[];
  form: { rotated?: { block: number } | null; [k: string]: unknown };
  plan: { widths: { rotated: number[] }; [k: string]: unknown };
  derived: Record<string, number>;
  keep_int8: boolean;
  [k: string]: unknown;
};
export function planOf(p: PlannedModel, { relaxed = true, kvStart = p.header[6], outliers = 0 } = {}) {
  const rotated = p.form.rotated ? p.form.rotated.block : 0;
  return {
    ...p.plan, relaxed, kv_start: kvStart, rotated,
    derived: Object.fromEntries([...Object.entries(p.derived).map(([name, bytes]) => [name, new Uint8Array(bytes)]),
      ...(rotated ? p.plan.widths.rotated : []).map((width) => [`signs.${width}`, new Uint8Array(width * 4)])]),
    outliers: p.keep_int8 ? Array.from({ length: Math.min(outliers, p.header[0]) }, (_, c) => c) : [],
  };
}
// (the kernels do nothing unless a part says what one does: wrap is how the profiler swaps them, tests/bench/profile.ts)
export const nothing = () => new Proxy({}, { get: () => () => 0 });

export const plans = (root: string | URL) => ({ plansOf: plansIn(root), planOf, FORM, empty, nothing });
