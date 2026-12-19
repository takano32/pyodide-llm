"""Zero-copy JS<->Python buffer bridge & PyProxy leak detector (T967.2, hardened in T1622).

Provides:
- `as_zero_copy_array(buf, dtype)`: creates a NumPy view directly over a
  `memoryview` / `bytearray` / Pyodide `JsBuffer` without copying.
- `ProxyScope`: context manager that deterministically calls `.destroy()` on
  every tracked Pyodide `PyProxy` (even on exceptions) and reports leaks.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

import numpy as np
from numpy.typing import DTypeLike, NDArray

_T = TypeVar("_T")


def as_zero_copy_array(buf: Any, dtype: DTypeLike = np.float32) -> NDArray[Any]:
    """Wrap a buffer protocol object (`memoryview`, `bytearray`, Pyodide `JsBuffer`) as a zero-copy NumPy view."""
    if buf is None:
        raise TypeError("Buffer must support the buffer protocol, got None")
    mv = cast("memoryview[Any]", buf if isinstance(buf, memoryview) else memoryview(buf))
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    dt = np.dtype(dtype)
    if dt.hasobject:
        raise ValueError(f"Object dtype {dt!r} is not supported for zero-copy buffer views")
    if dt.itemsize <= 0:
        raise ValueError(f"Zero-copy dtype must have positive itemsize, got {dt!r} (itemsize={dt.itemsize})")
    if mv.nbytes % dt.itemsize != 0:
        raise ValueError(f"Buffer size {mv.nbytes} is not a multiple of itemsize {dt.itemsize}")
    return np.frombuffer(mv, dtype=dt)


@dataclass
class ProxyLeakReport:
    """Summary of tracked vs released PyProxy objects in a scope."""

    acquired: int = 0
    released: int = 0
    leaked_labels: list[str] = field(default_factory=list[str])

    @property
    def leaked_count(self) -> int:
        return len(self.leaked_labels)


class ProxyScope:
    """Deterministic lifecycle tracker for Pyodide `PyProxy` handles (T967.2)."""

    def __init__(self, *, strict: bool = True, max_tracked: int | None = None) -> None:
        raw_strict = cast(object, strict)
        if not isinstance(raw_strict, bool):
            raise ValueError(f"strict must be a bool, got {strict!r}")
        raw_max_tracked = cast(object, max_tracked)
        if raw_max_tracked is not None:
            if isinstance(raw_max_tracked, bool) or not isinstance(raw_max_tracked, int) or raw_max_tracked <= 0:
                raise ValueError(f"max_tracked must be a positive integer or None, got {max_tracked!r}")
        self._strict = strict
        self._max_tracked = max_tracked
        self._tracked: list[tuple[str, Any]] = []
        self._tracked_ids: set[int] = set()
        self._released: set[int] = set()

    def track(self, proxy: _T, label: str = "proxy") -> _T:
        """Register a `PyProxy`-like object (with `.destroy()`) for automatic release."""
        if proxy is None:
            raise ValueError("Cannot track None as a PyProxy handle")
        pid = id(proxy)
        if pid in self._tracked_ids:
            if pid in self._released:
                raise ValueError(f"Cannot re-track an already released PyProxy handle ({label!r})")
            return proxy
        if self._max_tracked is not None and len(self._tracked) >= self._max_tracked:
            raise RuntimeError(f"ProxyScope tracking limit ({self._max_tracked}) exceeded")
        raw_label = cast(object, label)
        normalized_label = raw_label if isinstance(raw_label, str) and raw_label.strip() else "proxy"
        self._tracked.append((normalized_label, proxy))
        self._tracked_ids.add(pid)
        return proxy

    def release(self, proxy: Any) -> None:
        """Manually release a tracked proxy early."""
        if proxy is None:
            return
        pid = id(proxy)
        if pid in self._released:
            return
        try:
            destroy = getattr(proxy, "destroy", None)
            if callable(destroy):
                destroy()
        finally:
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
        released_tracked = sum(1 for _, proxy in self._tracked if id(proxy) in self._released)
        return ProxyLeakReport(
            acquired=len(self._tracked),
            released=released_tracked,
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
def proxy_scope(*, strict: bool = True, max_tracked: int | None = None) -> Generator[ProxyScope, None, None]:
    """Convenience context manager wrapping `ProxyScope`."""
    scope = ProxyScope(strict=strict, max_tracked=max_tracked)
    with scope:
        yield scope


__all__ = [
    "ProxyLeakReport",
    "ProxyScope",
    "as_zero_copy_array",
    "proxy_scope",
]
