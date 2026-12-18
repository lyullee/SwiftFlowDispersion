"""Reusable, grid-aligned face winds for repeated stationary-weather calculations."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .transport import face_exchange_rates
from .wind import FaceWind, divergence, rasterize_boxes


def _key(case):
    weather = case["wind"]
    if weather.get("periods") is not None:
        raise ValueError("Prepared winds require one stationary weather condition")
    return json.dumps(
        [case["cells"], case["spacing_m"], case.get("boxes", []),
         weather, case.get("neutral_mixing", False)],
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


@dataclass(frozen=True)
class PreparedWind:
    """Stationary face wind and optional cell diffusivities for one facility and weather state."""

    key: str
    field: FaceWind
    mixing: tuple | None

    @classmethod
    def build(cls, case):
        """Prepare SwiftFlow's native face fluxes once for later case reuse."""
        from .scenario import _weather_periods
        from .transport import CartesianGrid

        _key(case)
        grid = CartesianGrid(tuple(case["cells"]), tuple(case["spacing_m"]))
        boxes = case.get("boxes", [])
        solid = rasterize_boxes(grid, boxes)
        _, field, mixing = _weather_periods(grid, solid, boxes, case["wind"], case["duration_s"],
                                            case.get("neutral_mixing", False))[0]
        return cls.from_case(case, field, mixing)

    @classmethod
    def from_case(cls, case, field, mixing=None):
        from .transport import CartesianGrid

        key = _key(case)
        grid = CartesianGrid(tuple(case["cells"]), tuple(case["spacing_m"]))
        solid = rasterize_boxes(grid, case.get("boxes", []))
        if field.geometry is not None:
            raise ValueError("Prepared winds do not store cut-cell geometry")
        wind = FaceWind(*(np.array(getattr(field, axis), dtype=float, copy=True) for axis in "uvw"))
        copied = None if mixing is None else tuple(np.array(value, dtype=float, copy=True) for value in mixing)
        for array in (wind.u, wind.v, wind.w, *(copied or ())):
            if not np.isfinite(array).all():
                raise ValueError("Prepared wind and diffusivity must be finite")
            array.flags.writeable = False
        if copied is not None and any(np.any(value < 0.) for value in copied):
            raise ValueError("Prepared diffusivity must be nonnegative")
        face_exchange_rates(grid, wind, solid, copied)
        if np.max(np.abs(divergence(wind, grid.spacing_m))) >= .005:
            raise ValueError("Prepared wind face fluxes must close within 0.005 s^-1 per cell")
        return cls(key, wind, copied)

    def for_case(self, case):
        if self.key != _key(case):
            raise ValueError("Prepared wind does not match case geometry, grid, or meteorology")
        return self.field, self.mixing

    def save(self, output):
        items = {} if self.mixing is None else {
            "diff_" + axis: value for axis, value in zip("xyz", self.mixing, strict=True)
        }
        output = Path(output)
        stream = NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                np.savez_compressed(stream, schema=1, key=self.key, u=self.field.u, v=self.field.v,
                                    w=self.field.w, **items)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, case):
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() != 1 or data["key"].item() != _key(case):
                raise ValueError("Prepared wind archive is incompatible with this case")
            mixing = tuple(data["diff_" + axis] for axis in "xyz") if "diff_x" in data else None
            return cls.from_case(case, FaceWind(data["u"], data["v"], data["w"]), mixing)
