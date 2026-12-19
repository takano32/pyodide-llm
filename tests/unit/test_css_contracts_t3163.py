"""Regression tests for T3163.1.2: unifying CSS contract tests onto production CSS entrypoints."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = ROOT / "tests" / "contracts"
READ_CSS_HELPER = ROOT / "tests" / "lib" / "read-css.ts"
MAIN_TS = ROOT / "src" / "page" / "main.ts"

CSS_CONTRACT_TESTS: tuple[str, ...] = (
    "tests/contracts/cancel-load-check.ts",
    "tests/contracts/ui-a11y-check.ts",
    "tests/contracts/styles-responsive-check.ts",
    "tests/contracts/mobile-ui-check.ts",
    "tests/contracts/mobile-resilience-check.ts",
    "tests/contracts/rag-panel-check.ts",
    "tests/contracts/opfs-thermal-check.ts",
    "tests/contracts/diagnostics-check.ts",
    "tests/contracts/context-meter-check.ts",
    "tests/contracts/checkpoint-transfer-check.ts",
    "tests/contracts/audio-input-check.ts",
    "tests/contracts/local-mirror-check.ts",
    "tests/contracts/compare-check.ts",
    "tests/contracts/multimodal-ux-check.ts",
    "tests/contracts/support-report-check.ts",
    "tests/contracts/picker-ui-check.ts",
)


def _node_binary() -> str:
    local_node = ROOT / ".tmp" / "node26" / "bin" / "node"
    if local_node.is_file():
        return str(local_node)
    found = shutil.which("node")
    assert found is not None, "Expected node binary in .tmp/node26/bin or PATH"
    return found


def test_contract_tests_do_not_reference_legacy_chat_css() -> None:
    offenders: list[str] = []
    for path in sorted(CONTRACTS_DIR.glob("*.ts")):
        text = path.read_text(encoding="utf-8")
        if "src/styles/chat.css" in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, (
        f"Contract tests must use production CSS entrypoints via readProductionChatCssBundle(), "
        f"not legacy src/styles/chat.css: {offenders}"
    )


def test_production_css_helper_matches_main_ts_entries() -> None:
    main_src = MAIN_TS.read_text(encoding="utf-8")
    helper_src = READ_CSS_HELPER.read_text(encoding="utf-8")

    assert 'import "../styles/chat-critical.css";' in main_src
    assert 'import("../styles/chat/panels.css")' in main_src

    assert "export const PRODUCTION_CHAT_CSS_ENTRIES" in helper_src
    assert "export function readProductionChatCssBundle()" in helper_src
    assert '"src/styles/chat-critical.css"' in helper_src
    assert '"src/styles/chat/panels.css"' in helper_src


def test_picker_ui_check_uses_shared_css_bundle_loader() -> None:
    picker_check = (CONTRACTS_DIR / "picker-ui-check.ts").read_text(encoding="utf-8")
    assert 'readCssBundle("src/styles/picker.css")' in picker_check
    assert "../../src/styles/picker/modal.css" not in picker_check


@pytest.mark.parametrize("contract_rel", CSS_CONTRACT_TESTS)
def test_css_contract_tests_pass(contract_rel: str) -> None:
    proc = subprocess.run(
        [_node_binary(), str(ROOT / contract_rel)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{contract_rel} failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}"
    )
