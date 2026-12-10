"""Module entry point for `python -m pyodide_llm` (T935)."""
from __future__ import annotations

import sys

from pyodide_llm.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
