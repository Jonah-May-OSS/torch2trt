"""Optional builder settings: off unless asked, validated, and cached safely.

No GPU: a stand-in config records what would be set on IBuilderConfig.
"""

from pathlib import Path
from typing import Any

import pytest

from torch2trt import trt
from torch2trt.build_options import apply_build_options, save_timing_cache


class _Cache:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def serialize(self) -> bytes:
        return self.data or b"timings"


class _Config:
    def __init__(self, accept: bool = True) -> None:
        self.accept = accept
        self.created: list[bytes] = []
        self.attached: _Cache | None = None

    def create_timing_cache(self, data: bytes) -> _Cache:
        self.created.append(bytes(data))
        return _Cache(bytes(data))

    def set_timing_cache(self, cache: _Cache, ignore_mismatch: bool) -> bool:
        assert ignore_mismatch is False
        if cache.data and not self.accept:
            return False
        self.attached = cache
        return True

    def get_timing_cache(self) -> _Cache | None:
        return self.attached


def test_nothing_is_set_by_default() -> None:
    config: Any = _Config()
    assert apply_build_options(config) is None
    assert not hasattr(config, "builder_optimization_level")
    assert not hasattr(config, "tiling_optimization_level")
    assert config.created == []


@pytest.mark.parametrize("level", [0, 3, 5])
def test_optimization_level_is_set(level: int) -> None:
    config: Any = _Config()
    apply_build_options(config, builder_optimization_level=level)
    assert config.builder_optimization_level == level


@pytest.mark.parametrize("level", [-1, 6])
def test_optimization_level_out_of_range_raises(level: int) -> None:
    with pytest.raises(ValueError, match="0-5"):
        apply_build_options(_Config(), builder_optimization_level=level)


@pytest.mark.skipif(
    not hasattr(trt, "TilingOptimizationLevel"), reason="TensorRT < 10.8"
)
class TestTiling:
    def test_name_resolves_to_the_enum(self) -> None:
        config: Any = _Config()
        apply_build_options(config, tiling_optimization_level="moderate")
        assert config.tiling_optimization_level == (
            trt.TilingOptimizationLevel.MODERATE
        )

    def test_enum_is_passed_through(self) -> None:
        config: Any = _Config()
        level = trt.TilingOptimizationLevel.FAST
        apply_build_options(config, tiling_optimization_level=level)
        assert config.tiling_optimization_level == level

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown tiling"):
            apply_build_options(_Config(), tiling_optimization_level="turbo")


class TestTimingCache:
    def test_missing_file_starts_empty_and_is_saved(self, tmp_path: Path) -> None:
        path = tmp_path / "sub" / "t.cache"
        config = _Config()
        assert apply_build_options(config, timing_cache_path=path) is not None
        assert config.created == [b""]
        save_timing_cache(config, path)
        assert path.read_bytes() == b"timings"
        assert list(path.parent.iterdir()) == [path]  # no temp file left

    def test_existing_file_is_loaded(self, tmp_path: Path) -> None:
        path = tmp_path / "t.cache"
        path.write_bytes(b"old")
        config = _Config()
        apply_build_options(config, timing_cache_path=path)
        assert config.attached is not None and config.attached.data == b"old"

    def test_mismatched_cache_is_replaced_with_an_empty_one(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "t.cache"
        path.write_bytes(b"other-gpu")
        config = _Config(accept=False)
        apply_build_options(config, timing_cache_path=path)
        assert config.created == [b"other-gpu", b""]
        assert config.attached is not None and config.attached.data == b""

    def test_no_path_saves_nothing(self, tmp_path: Path) -> None:
        save_timing_cache(_Config(), None)
        assert list(tmp_path.iterdir()) == []

    def test_unwritable_path_is_not_fatal(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file"
        blocker.write_bytes(b"")
        config = _Config()
        apply_build_options(config, timing_cache_path=blocker / "t.cache")
        save_timing_cache(config, blocker / "t.cache")  # parent is a file
