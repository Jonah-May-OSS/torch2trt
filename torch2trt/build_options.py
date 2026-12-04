"""Optional IBuilderConfig settings that trade build time for engine speed.

All of them default to "leave TensorRT's default alone", so a conversion that
does not ask for them builds exactly as before.

- ``builder_optimization_level`` (0-5, TensorRT's default is 3): higher levels
  try more tactics. The build is slower; the engine can be faster.
- ``tiling_optimization_level`` (``NONE``/``FAST``/``MODERATE``/``FULL``,
  TensorRT >= 10.8): searches tilings that keep intermediates in L2. It helps
  most on small-batch, memory-bound graphs such as an autoregressive decoder.
- ``timing_cache_path``: a file that keeps the tactic timings across builds.
  A rebuild of the same graph on the same GPU then skips most of the timing
  work. The file is read when present and written back after a successful
  build. A cache from a different TensorRT or device is ignored rather than
  trusted.

Kept apart from ``torch2trt()`` so the rules can be tested without a GPU,
against a stand-in config.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

import tensorrt as trt

__all__ = [
    "apply_build_options",
    "save_timing_cache",
    "tiling_level",
]


def tiling_level(value: Any) -> Any:
    """Resolve ``value`` to a ``trt.TilingOptimizationLevel``.

    Accepts the enum itself or its name in any case. Raises if this TensorRT
    has no tiling optimisation, so the caller does not think it is on.
    """
    enum = getattr(trt, "TilingOptimizationLevel", None)
    if enum is None:
        raise ValueError(
            f"tiling_optimization_level needs TensorRT >= 10.8; this is "
            f"{trt.__version__}."
        )
    if isinstance(value, str):
        try:
            return getattr(enum, value.upper())
        except AttributeError:
            names = ", ".join(n for n in dir(enum) if n.isupper())
            raise ValueError(
                f"Unknown tiling_optimization_level {value!r}; expected one of {names}."
            ) from None
    return value


def apply_build_options(
    config: Any,
    *,
    builder_optimization_level: int | None = None,
    tiling_optimization_level: Any = None,
    timing_cache_path: str | os.PathLike[str] | None = None,
) -> Any:
    """Set the requested options on ``config``; return the timing cache, if any.

    Return the ``ITimingCache`` attached to the config so the caller can write
    it back with :func:`save_timing_cache` once the build has succeeded. When
    no cache was asked for, return None.
    """
    if builder_optimization_level is not None:
        level = int(builder_optimization_level)
        if not 0 <= level <= 5:
            raise ValueError(f"builder_optimization_level must be 0-5, got {level}.")
        config.builder_optimization_level = level

    if tiling_optimization_level is not None:
        config.tiling_optimization_level = tiling_level(tiling_optimization_level)

    if timing_cache_path is None:
        return None

    data = b""
    try:
        with open(timing_cache_path, "rb") as f:
            data = f.read()
    except OSError:
        # Missing or unreadable: time from scratch. A cache only saves time.
        data = b""
    cache = config.create_timing_cache(data)
    # ignore_mismatch=False: a cache from another device or TensorRT version
    # is rejected (returns False) instead of feeding stale timings into tactic
    # selection; the build then times from scratch with an empty one.
    if not config.set_timing_cache(cache, False):
        cache = config.create_timing_cache(b"")
        config.set_timing_cache(cache, False)
    return cache


def save_timing_cache(
    config: Any, timing_cache_path: str | os.PathLike[str] | None
) -> None:
    """Write the config's timing cache to ``timing_cache_path`` atomically.

    Written to a temporary file and renamed, so a process killed mid-write
    leaves the previous cache rather than a truncated one. Failing to save
    only costs the next build time, so an OSError is swallowed.
    """
    if timing_cache_path is None:
        return
    cache = config.get_timing_cache()
    if cache is None:
        return
    path = os.fspath(timing_cache_path)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(tmp, "wb") as f:
            f.write(memoryview(cache.serialize()))
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(tmp)
