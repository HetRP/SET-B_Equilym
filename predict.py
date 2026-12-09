from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import pandas as pd

from wine_utils import (
    CLASS_NAMES,
    FEATURE_NAMES,
    MODEL_PATH,
    N_FEATURES,
    InputValidationError,
    load_metadata,
    range_warnings,
    validate_features,
)

_MODEL_CACHE: dict[Path, Any] = {}


def load_model(path: Path = MODEL_PATH):
    path = Path(path)
    if path not in _MODEL_CACHE:
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. Run `python train.py` first.")
        _MODEL_CACHE[path] = joblib.load(path)
    return _MODEL_CACHE[path]


def predict(values: Sequence[Any] | Mapping[str, Any],
            model_path: Path = MODEL_PATH) -> dict[str, Any]:
    x = validate_features(values)
    model = load_model(model_path)
    frame = pd.DataFrame(x, columns=FEATURE_NAMES)

    proba = model.predict_proba(frame)[0]
    classes = [int(c) for c in model.classes_]
    cultivar_id = int(model.predict(frame)[0])
    return {
        "cultivar_id": cultivar_id,
        "cultivar_name": CLASS_NAMES[cultivar_id],
        "probabilities": {CLASS_NAMES[c]: round(float(p), 4)
                          for c, p in zip(classes, proba)},
        "warnings": range_warnings(x, load_metadata()),
    }


def _read_json(path: str) -> Any:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "features" in data:
        data = data["features"]
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict wine cultivar (0, 1, 2) from 13 chemical measurements.")
    parser.add_argument("values", nargs="*",
                        help=f"{N_FEATURES} numbers in feature order "
                             "(see --show-features)")
    parser.add_argument("--json", dest="json_path",
                        help="JSON file: list of 13 numbers or name->value object")
    parser.add_argument("--model", default=str(MODEL_PATH),
                        help="path to model.joblib (default: model/model.joblib)")
    parser.add_argument("--show-features", action="store_true",
                        help="print the expected feature order and exit")
    args = parser.parse_args(argv)

    if args.show_features:
        for i, f in enumerate(FEATURE_NAMES, 1):
            print(f"{i:2d}. {f}")
        return 0

    if args.json_path and args.values:
        parser.error("give either positional values or --json, not both")
    if not args.json_path and not args.values:
        parser.error(f"provide {N_FEATURES} values or --json FILE")

    try:
        raw = _read_json(args.json_path) if args.json_path else args.values
        result = predict(raw, Path(args.model))
    except InputValidationError as exc:
        print(json.dumps({"error": "invalid input", "detail": str(exc)}, indent=2),
              file=sys.stderr)
        return 2
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, indent=2),
              file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
