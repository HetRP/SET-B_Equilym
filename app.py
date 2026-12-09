from __future__ import annotations

from typing import Any, Dict, List, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predict import load_model, predict
from wine_utils import CLASS_NAMES, FEATURE_NAMES, MODEL_PATH, InputValidationError, load_metadata

app = FastAPI(
    title="Wine Cultivar Classifier",
    description="Predicts one of three wine cultivars from 13 chemical measurements.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    features: Union[List[Any], Dict[str, Any]] = Field(
        ...,
        description=f"13 values in this order: {FEATURE_NAMES}, "
                    "or an object keyed by those names.",
        examples=[[13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38,
                   1.05, 3.40, 1050]],
    )


class PredictResponse(BaseModel):
    cultivar_id: int
    cultivar_name: str
    probabilities: Dict[str, float]
    warnings: List[str]


@app.get("/health")
def health() -> dict:
    load_model(MODEL_PATH)
    meta = load_metadata()
    return {"status": "ok", "model": meta.get("selected_model"),
            "classes": CLASS_NAMES, "feature_order": FEATURE_NAMES}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest) -> PredictResponse:
    try:
        return PredictResponse(**predict(req.features))
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
