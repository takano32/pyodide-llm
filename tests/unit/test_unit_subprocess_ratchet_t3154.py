"""T3154.2.1: Ratchet test locking the reduced ceiling on `subprocess.` usage in `tests/unit/*.py`."""
from __future__ import annotations

import re
from pathlib import Path

UNIT_DIR = Path(__file__).resolve().parent
SELF_NAME = Path(__file__).name
SUBPROCESS_ATTR_RE = re.compile(r"\bsubprocess\.")

# Reduced from 114 baseline -> 74 -> 51 occurrences by converting Python CLI
# unit test files to direct in-process calls.
MAX_SUBPROCESS_OCCURRENCES = 51

CONVERTED_IN_PROCESS_FILES: tuple[str, ...] = (
    "test_python_archive_t2618.py",
    "test_python_facts_t2619.py",
    "test_family_constraints_t1191.py",
    "test_build_ui_static_t2605.py",
    "test_imatrix.py",
    "test_workflow_health_summary_t2699.py",
    "test_coverage_report_t2613.py",
    "test_calc_imatrix_t2608.py",
    "test_verify_catalog_t2625.py",
    "test_efficiency_score_t2700.py",
    "test_build_wgsl_t2606.py",
    "test_build_benchmark_tables_t2601.py",
    "test_check_hf_links_t2609.py",
    "test_preflight_check_t3154.py",
    "test_preflight_check.py",
    "test_build_models_facts_t2604.py",
    "test_check_workflows_t2611.py",
    "test_ci_summary_table.py",
    "test_cli.py",
    "test_convert_hf_t2612.py",
    "test_gen_schema_determinism_t1221.py",
    "test_pyodide_llm_main_resilience.py",
    "test_python_facts_audit_t1222.py",
    "test_t973_benchmark_python.py",
    "test_t974_ui_python.py",
    "test_workflow_quant_quality_t2638.py",
    "test_checkpoint_dtype.py",
    "test_convert.py",
    "test_quantize.py",
)


def _count_subprocess_occurrences(path: Path) -> int:
    return len(SUBPROCESS_ATTR_RE.findall(path.read_text(encoding="utf-8")))


def test_unit_subprocess_occurrences_within_ratchet_ceiling() -> None:
    per_file: dict[str, int] = {}
    for path in sorted(UNIT_DIR.glob("*.py")):
        if path.name == SELF_NAME:
            continue
        count = _count_subprocess_occurrences(path)
        if count > 0:
            per_file[path.name] = count

    total = sum(per_file.values())
    assert total <= MAX_SUBPROCESS_OCCURRENCES, (
        f"tests/unit/*.py has {total} `subprocess.` occurrences, exceeding T3154.2.1 "
        f"ceiling of {MAX_SUBPROCESS_OCCURRENCES}. Prefer direct in-process calls over "
        f"spawning Python subprocesses. Top offenders: "
        f"{sorted(per_file.items(), key=lambda item: (-item[1], item[0]))[:10]}"
    )


def test_converted_unit_test_files_remain_subprocess_free() -> None:
    regressions = {
        name: _count_subprocess_occurrences(UNIT_DIR / name)
        for name in CONVERTED_IN_PROCESS_FILES
        if _count_subprocess_occurrences(UNIT_DIR / name) > 0
    }
    assert regressions == {}, (
        f"Converted in-process unit tests reintroduced `subprocess.` calls: {regressions}"
    )
