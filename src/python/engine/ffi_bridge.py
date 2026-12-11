"""Zero-copy JS<->Python buffer bridge & PyProxy leak detector (T967.2).

Provides:
- `as_zero_copy_array(buf, dtype)`: creates a NumPy view directly over a
  `memoryview` / `bytearray` / Pyodide `JsBuffer` without copying.
- `ProxyScope`: context manager that deterministically calls `.destroy()` on
  every tracked Pyodide `PyProxy` (even on exceptions) and reports leaks.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def as_zero_copy_array(buf: Any, dtype: np.dtype[Any] | type[Any] = np.float32) -> np.ndarray:
    """Wrap a buffer protocol object (`memoryview`, `bytearray`, Pyodide `JsBuffer`) as a zero-copy NumPy view."""
    mv = buf if isinstance(buf, memoryview) else memoryview(buf)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    dt = np.dtype(dtype)
    if mv.nbytes % dt.itemsize != 0:
        raise ValueError(f"Buffer size {mv.nbytes} is not a multiple of itemsize {dt.itemsize}")
    return np.frombuffer(mv, dtype=dt)


@dataclass
class ProxyLeakReport:
    """Summary of tracked vs released PyProxy objects in a scope."""

    acquired: int = 0
    released: int = 0
    leaked_labels: list[str] = field(default_factory=list)

    @property
    def leaked_count(self) -> int:
        return len(self.leaked_labels)


class ProxyScope:
    """Deterministic lifecycle tracker for Pyodide `PyProxy` handles (T967.2)."""

    def __init__(self, *, strict: bool = True) -> None:
        self._strict = strict
        self._tracked: list[tuple[str, Any]] = []
        self._released: set[int] = set()

    def track(self, proxy: Any, label: str = "proxy") -> Any:
        """Register a `PyProxy`-like object (with `.destroy()`) for automatic release."""
        self._tracked.append((label, proxy))
        return proxy

    def release(self, proxy: Any) -> None:
        """Manually release a tracked proxy early."""
        pid = id(proxy)
        if pid in self._released:
            return
        destroy = getattr(proxy, "destroy", None)
        if callable(destroy):
            destroy()
        self._released.add(pid)

    def release_all(self) -> ProxyLeakReport:
        """Release all remaining tracked proxies (even if one destroy raises) and return a release report."""
        first_err: Exception | None = None
        for _, proxy in reversed(self._tracked):
            try:
                self.release(proxy)
            except Exception as exc:
                self._released.add(id(proxy))
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
        return self.report()

    def report(self) -> ProxyLeakReport:
        leaked = [label for label, proxy in self._tracked if id(proxy) not in self._released]
        return ProxyLeakReport(
            acquired=len(self._tracked),
            released=len(self._released),
            leaked_labels=leaked,
        )

    def __enter__(self) -> ProxyScope:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release_all()
        if self._strict:
            rep = self.report()
            if rep.leaked_count > 0:
                raise RuntimeError(f"Leaked PyProxy handles: {rep.leaked_labels}")


@contextmanager
def proxy_scope(*, strict: bool = True) -> Iterator[ProxyScope]:
    """Convenience context manager wrapping `ProxyScope`."""
    scope = ProxyScope(strict=strict)
    with scope:
        yield scope
