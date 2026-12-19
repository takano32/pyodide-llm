# scripts/python_facts.py (T628.1)
# The facts of the site's Python that its TypeScript reads before any Python runs (forward/memory.ts's footprint(), the
# worker as a conversion begins, /benchmark/), written once from Python's own tables into src/runtime/built/facts/, a
# module a section (<section>.ts, of one constant PYTHON_<SECTION>, which the runtime imports as it imports a neighbour:
# T628.3, a module of its own each, since one that the worker's entry and the forward chunk both read is bundled
# twice, AGENTS.md's 「木と束」): the copy that was written by hand twice, and held to Python by a check, is Python's now
# (the owner, 2026-10-31: Python first, then TypeScript). Made by `make kernels` (before any check runs: the deploy's
# light suite runs before the build), and by scripts/python_archive.py (a build's and the development server's start).
# The same Python gives the same bytes. It reads the engine's and the converter's modules, which import NumPy: the
# python3 that runs it has NumPy (as `make models` needs it anyway).
#
#   python3 scripts/python_facts.py [the folder: src/runtime/built]
#
#   architectures  (forward/architectures.ts) of each of engine/layout.py's LAYOUTS: what sizes a model before it is
#                  loaded: a learned table of positions, a gate of the attention's output (the rows wg or head_gate;
#                  T344: whether it is head_gate's),
#                  RoPE, a gated FFN, LayerNorms, the FFN's activation, local layers
#   tokenizers     (src/page/folder.ts, T628.2) convert/conduct.py's TOKENIZERS: the tokenizers a conversion tries, in
#                  its order, which the page looks for in a folder before Pyodide is there
#   blocks         (jobs.ts's BLOCK_TYPES, T628.3) of convert/superblocks.py's SUPERBLOCKS, in its order: llama.cpp's
#                  number of each type of block the kernels multiply, and a block's bytes (engine/dtypes.py's BLOCKS)
#   converter      (kept.ts's CONVERTER, T628.4) convert/version.py's CONVERTER: the version of what the converter makes
#   madeup         (benchmark/madeup.ts, T628.5) the plan engine/plan.py's forward_plan() makes for /benchmark/'s
#                  made-up model, an int8 Llama of MADEUP's header (the CPU section runs it without Pyodide): its
#                  header, its file's bytes and the plan, the bytes of its RoPE tables in base64, the classifier under
#                  the embedding's name alone (the engine reads that one of a shared classifier)
#   quantized      (kept.ts, T628.3) engine/dtypes.py's QUANTIZED: the dtypes a kept conversion may be of
#   bytes          (src/models/memory.ts's ratios, T628.3) the bytes of each of those of a row of WEIGHTS weights,
#                  its values and its scales: a ratio of two is a ratio of whole numbers
#   weights        (src/models/memory.ts, T525) WEIGHTS, the weights of that row: bytes over it are bytes of a weight
#   families       (src/page/repository.ts, T309) the titles of convert/families' FAMILIES, each once, in its order: the
#                  families a repository nobody listed may be of, which the page names in the model list's last entry
#                  (and tests/checks/docs-check.ts finds in README's ?hf=)
#   overrides      (contracts/messages.ts's ConfigOverrides, T684) convert/conduct.py's OVERRIDES: the keys of the
#                  vocabulary's config.json an entry of the list may set over it, and the kind of each (a type alone:
#                  nothing of it is bundled)
#   translation    (src/page/targets.ts, T669) engine/pfml.py's LANGUAGES (code, English name, own name) in the card's
#                  order with easy Japanese last, the forms of a translation into Japanese and the language that has
#                  them, and engine/document.py's AUTOMATIC: what the page offers PLaMo 3 Translate to translate into
import argparse
import base64
import json
import re
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src" / "python"))
sys.path.insert(0, str(HERE / "schema" / "generated"))
import llama2_convert
import packings as SSOT_PACKINGS
from convert import conduct
from convert import superblocks as _superblocks_mod
from convert.families import FAMILIES, titles
from convert.version import CONVERTER
from engine import dtypes as D
from engine import layout as L
from engine import pfml
from engine import plan as _plan_mod
from engine import tensors as _tensors_mod
from engine.document import AUTOMATIC
from engine.model import KV_START, OWN

_sb_any: Any = _superblocks_mod
_plan_any: Any = _plan_mod
_tensors_any: Any = _tensors_mod
_layout_any: Any = L
SUPERBLOCKS: dict[str, tuple[int, int, Any]] = _sb_any.SUPERBLOCKS
forward_plan: Callable[..., dict[str, Any]] = _plan_any.forward_plan
rope_tables: Callable[..., Any] = _tensors_any.rope_tables

# (a small model of each kind of the layers that keep a state, whose rows the facts are read from: an architecture of
# such layers has no rows without them; a new kind of them is a line here too, or this fails by its name)
KINDS = {"linear": {"every": 2, "key_heads": 1, "value_heads": 1, "key_dim": 32, "value_dim": 32, "conv": 4},
         "convolution": {"layers": "ca", "taps": 3}}


def architectures() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    base_form: dict[str, Any] = _layout_any.FORM
    for arch, layout in L.LAYOUTS.items():
        form: dict[str, Any] = {**base_form, "arch": arch}
        if layout.stateful is not None:
            form[layout.stateful.name] = KINDS[layout.stateful.name]
        layout_any: Any = layout
        layout_rows: Callable[[Any], Any] = layout_any.rows
        rows = {row[0] for row in layout_rows(L.Dims([64, 128, 2, 4, 4, 100, 32], form))}
        out[arch] = {"positions": "positions" in rows, "gate": "wg" in rows or "head_gate" in rows, "headGate": "head_gate" in rows,
                     "rope": layout.rope is not None,
                     "gatedFfn": layout.gated_ffn, "layerNorm": layout.layer_norm, "activation": layout.activation, "local": layout.local}
    return out


def _verify_ssot():
    assert set(SUPERBLOCKS.keys()) == set(SSOT_PACKINGS.SUPERBLOCK_PACKINGS), "SUPERBLOCKS drifted from schema/generated/packings.py"
    for name, (ggml, size, _) in SUPERBLOCKS.items():
        spec = SSOT_PACKINGS.PACKINGS[name]
        assert ggml == spec.ggml_type and size == spec.bytes_per_block, f"SSOT mismatch for {name}"


def tokenforms():
    """T1072: Canonical GPU token-layer form table and gated-FFN activation mapping synchronized from Python."""
    glu_map = {"silu": "swiglu", "gelu": "geglu", "gelu_erf": "geglu_erf"}
    known_gated = {layout.activation for layout in L.LAYOUTS.values() if layout.gated_ffn}
    for act in glu_map:
        assert act in known_gated, f"GPU GLU activation {act!r} not present in engine/layout.py LAYOUTS"
    return {
        "forms": [
            {"name": "llama.cpp, fused (T150)", "dp4a": False, "subgroups": False, "normApart": False},
            {"name": "llama.cpp, fused (T150), subgroups", "dp4a": False, "subgroups": True, "normApart": False},
            {"name": "DP4A, fused (T175)", "dp4a": True, "subgroups": False, "normApart": False},
            {"name": "DP4A, fused (T175), the norms apart", "dp4a": True, "subgroups": False, "normApart": True},
        ],
        "glus": glu_map,
    }


def facts() -> dict[str, Any]:
    _verify_ssot()
    return {"architectures": architectures(), "tokenizers": list(conduct.TOKENIZERS),
            "blocks": {name: [ggml, size] for name, (ggml, size, _) in SUPERBLOCKS.items()},
            "converter": CONVERTER, "madeup": madeup(), "quantized": list(D.QUANTIZED), "bytes": {name: bytes_of(name) for name in D.QUANTIZED},
            "weights": WEIGHTS, "families": titles(FAMILIES.values()), "overrides": conduct.OVERRIDES,
            "translation": translation(), "tokenforms": tokenforms()}


# (easy Japanese, which the card does not list, by the names tanakh/plamo-translate-desktop gives it)
EASY_NAMES = ("Easy Japanese", "やさしい日本語")


def translation():
    return {"languages": [[code, *names] for code, names in pfml.LANGUAGES.items()] + [[pfml.EASY_JAPANESE, *EASY_NAMES]],
            "forms": list(pfml.FORMS), "formed": pfml.FORMED, "automatic": AUTOMATIC}


# /benchmark/'s made-up model: Llama 3.2 1B's width (dim 2048, FFN 8192, 32 heads of 64, 8 of them for keys and
# values) with two layers, a vocabulary of 32000 and a context of 64
MADEUP = [2048, 8192, 2, 32, 8, 32000, 64]


def madeup() -> dict[str, Any]:
    """The plan of MADEUP as Llama(external=) makes it of an int8 file (T640.9: engine/plan.py's forward_plan(), called
    as it is): the matrices stay int8, room for KV_START positions, RoPE over the whole head by the default theta (an
    int8 file has no tables), and a final norm of ones (read(), which forward_plan() looks at for outlier channels:
    none)."""
    form: dict[str, Any] = dict(_layout_any.FORM)
    dims: Any = L.Dims(MADEUP, form)
    tables = rope_tables(dims.arch, dims.seq_len, dims.head_size, dims.head_size, "int8", OWN["rope_theta"], OWN["rope_scaling"])

    def ones(offset: int, length: int) -> bytes:
        del offset
        return struct.pack(f"<{length // 4}f", *[1.0] * (length // 4))

    plan = forward_plan(dims, "int8", ones, int8=True, kv_start=KV_START, rotary=dims.head_size, tables=tables)
    plan["tensors"] = {name: tensor for name, tensor in plan["tensors"].items() if name != "wcls"}
    plan["derived"] = {name: base64.b64encode(bytes(value)).decode() for name, value in plan["derived"].items()}
    return {"header": MADEUP, "size": llama2_convert.checkpoint_size(MADEUP, "int8", form), "plan": plan}


# (a row that is whole groups of every dtype's)
WEIGHTS = 1152


def bytes_of(name: str) -> int:
    dtype: Any = D.DTYPES[name]
    group = int(dtype.group(WEIGHTS)) if dtype.group is not None else 0
    return int(sum(dtype.stored_bytes(WEIGHTS, group)))


HEAD = """// src/runtime/built/facts/{name}.ts: written by scripts/python_facts.py from the site's Python (T628). Not to be edited, and
// not committed (src/runtime/built/ is made): facts the TypeScript reads before any Python runs. One file of the runtime
// imports it: a second one, of another bundle's graph, has the bundler write the chunk twice (scripts/python_facts.py's head).
"""


def render_fact_files() -> dict[str, bytes]:
    """Render deterministic UTF-8 LF-normalized TypeScript modules for every fact section."""
    generated = facts()
    rendered: dict[str, bytes] = {}
    for name, value in generated.items():
        text = HEAD.format(name=name) + f"export const PYTHON_{name.upper()} = " + json.dumps(value, indent=1) + " as const;\n"
        rendered[f"{name}.ts"] = text.replace("\r\n", "\n").encode("utf-8")
    return rendered


def write(folder: Path | str = HERE / "src" / "runtime" / "built") -> Path:
    base = Path(folder)
    if base.exists() and not base.is_dir():
        raise NotADirectoryError(f"target path is not a directory: {base}")
    facts_dir = base / "facts"
    if facts_dir.exists() and not facts_dir.is_dir():
        raise NotADirectoryError(f"facts path is not a directory: {facts_dir}")
    facts_dir.mkdir(parents=True, exist_ok=True)
    # (the one module of before T628.3, gone)
    (facts_dir.parent / "facts.ts").unlink(missing_ok=True)
    rendered = render_fact_files()
    expected_files = set(rendered)
    # T1222: prune stale fact modules left behind when a section is removed
    for existing in facts_dir.glob("*.ts"):
        if existing.name not in expected_files:
            existing.unlink()
    for fname, raw in rendered.items():
        target = facts_dir / fname
        # (written only where it changes: a file its build reads is not made new for nothing)
        if not target.exists() or target.read_bytes() != raw:
            target.write_bytes(raw)
    return facts_dir


def check(folder: Path | str = HERE / "src" / "runtime" / "built") -> list[str]:
    """Verify `folder/facts/*.ts` matches rendered Python facts with zero drift."""
    facts_dir = Path(folder) / "facts"
    if not facts_dir.is_dir():
        return [f"facts directory not found: {facts_dir}"]
    rendered = render_fact_files()
    expected_files = set(rendered)
    actual_files = {p.name for p in facts_dir.glob("*.ts") if p.is_file()}
    issues = [f"stale fact file: {stale}" for stale in sorted(actual_files - expected_files)]
    for fname in sorted(expected_files):
        target = facts_dir / fname
        if not target.is_file():
            issues.append(f"missing fact file: {fname}")
        elif target.read_bytes() != rendered[fname]:
            issues.append(f"out-of-sync fact file: {fname}")
    return issues


def audit_unused_exports(
    facts_dir: Path = HERE / "src" / "runtime" / "built" / "facts",
    search_roots: tuple[Path, ...] = (HERE / "src",),
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Audit all exported symbols in `facts_dir/*.ts` and return (usage_counts, unused_pairs) (T1222)."""
    if not facts_dir.is_dir():
        raise FileNotFoundError(f"facts directory not found: {facts_dir}")
    exports: list[tuple[str, str]] = []
    for f in sorted(facts_dir.glob("*.ts")):
        content = f.read_text(encoding="utf-8")
        exports.extend(
            (f.name, m.group(1))
            for m in re.finditer(r"^export\s+(?:const|type|interface|function)\s+(\w+)", content, re.M)
        )

    corpus: list[str] = []
    for root in search_roots:
        if not root.exists():
            continue
        corpus.extend(
            src.read_text(encoding="utf-8", errors="ignore")
            for src in root.rglob("*")
            if src.is_file() and src.suffix in {".ts", ".tsx", ".js", ".mjs"} and facts_dir not in src.parents
        )

    counts: dict[str, int] = {}
    unused: list[tuple[str, str]] = []
    for fname, sym in exports:
        pat = re.compile(rf"\b{re.escape(sym)}\b")
        hits = sum(1 for txt in corpus if pat.search(txt))
        counts[sym] = hits
        if hits == 0:
            unused.append((fname, sym))
    return counts, unused


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate, check, or audit TypeScript fact modules from Python SSOT tables."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--audit",
        action="store_true",
        help="Audit generated fact modules for unused exported symbols.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify generated fact modules match Python tables without modifying files.",
    )
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=HERE / "src" / "runtime" / "built",
        help="Output base directory containing the `facts/` subdirectory (default: src/runtime/built).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.audit:
        try:
            counts, unused = audit_unused_exports(facts_dir=args.folder / "facts")
        except (FileNotFoundError, NotADirectoryError, OSError) as exc:
            print(f"python_facts audit error: {exc}", file=sys.stderr)
            return 1
        if unused:
            for fname, sym in unused:
                print(f"UNUSED fact export: {fname}: {sym}", file=sys.stderr)
            return 1
        print(f"python_facts audit: ok ({len(counts)} exports, 0 unused)")
        return 0
    if args.check:
        issues = check(args.folder)
        if issues:
            for issue in issues:
                print(f"python_facts check failed: {issue}", file=sys.stderr)
            return 1
        print(f"python_facts check: ok ({len(render_fact_files())} files, 0 drift)")
        return 0
    try:
        print(write(args.folder))
    except (NotADirectoryError, IsADirectoryError, OSError) as exc:
        print(f"python_facts write error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
