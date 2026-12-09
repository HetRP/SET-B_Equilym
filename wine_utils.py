from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "model.joblib"
METADATA_PATH = ROOT / "model" / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

FEATURE_NAMES: list[str] = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
]
N_FEATURES = len(FEATURE_NAMES)
CLASS_NAMES: list[str] = ["class_0", "class_1", "class_2"]


class InputValidationError(ValueError):
    pass


def _to_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise InputValidationError(f"{label}: boolean is not a valid measurement")
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise InputValidationError(f"{label}: '{value}' is not a number") from None
    else:
        raise InputValidationError(
            f"{label}: expected a number, got {type(value).__name__}"
        )
    if not math.isfinite(number):
        raise InputValidationError(f"{label}: value must be finite, got {number}")
    return number


def validate_features(
    values: Sequence[Any] | Mapping[str, Any],
) -> np.ndarray:
    if isinstance(values, Mapping):
        missing = [f for f in FEATURE_NAMES if f not in values]
        extra = [k for k in values if k not in FEATURE_NAMES]
        if missing or extra:
            raise InputValidationError(
                f"feature names do not match. missing={missing} unexpected={extra}"
            )
        ordered = [values[f] for f in FEATURE_NAMES]
    elif isinstance(values, (list, tuple, np.ndarray)):
        arr = np.asarray(values, dtype=object)
        if arr.ndim != 1:
            raise InputValidationError(
                f"expected a flat list of {N_FEATURES} values, got shape {arr.shape}"
            )
        ordered = list(arr)
    else:
        raise InputValidationError(
            f"expected a list of {N_FEATURES} numbers or a name->value mapping"
        )

    if len(ordered) != N_FEATURES:
        raise InputValidationError(
            f"expected exactly {N_FEATURES} values, got {len(ordered)}"
        )

    numbers = [_to_float(v, f"{FEATURE_NAMES[i]} (position {i + 1})")
               for i, v in enumerate(ordered)]
    return np.asarray(numbers, dtype=float).reshape(1, N_FEATURES)


def range_warnings(x: np.ndarray, metadata: Mapping[str, Any]) -> list[str]:
    ranges = metadata.get("training_feature_ranges", {})
    out: list[str] = []
    for name, value in zip(FEATURE_NAMES, x.ravel()):
        r = ranges.get(name)
        if r is None:
            continue
        lo, hi = r["min"], r["max"]
        if value < lo or value > hi:
            out.append(
                f"{name}={value:g} is outside the training range "
                f"[{lo:g}, {hi:g}]; check units/scale"
            )
    return out


def load_metadata(path: Path = METADATA_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
