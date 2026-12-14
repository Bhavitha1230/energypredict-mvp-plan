from __future__ import annotations

from datetime import datetime, timedelta
import hmac
import os

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

app = FastAPI(title="EnergyPredict model service", docs_url=None, redoc_url=None)
MAX_ROWS = 15_000


class EnergyRow(BaseModel):
    timestamp: datetime
    energy: float = Field(ge=0, le=1_000_000)
    temperature: float | None = Field(default=None, ge=-100, le=100)
    wifi: float | None = Field(default=None, ge=0, le=10_000_000)


class ForecastRequest(BaseModel):
    rows: list[EnergyRow] = Field(min_length=24, max_length=MAX_ROWS)


def feature_matrix(rows: list[EnergyRow], max_wifi: float, average_temp: float, offset: int) -> np.ndarray:
    matrix = []
    for index, row in enumerate(rows):
        timestamp = row.timestamp
        hour = timestamp.hour
        weekday = timestamp.weekday()
        if row.wifi is None:
            occupancy = 0.62 if 8 <= hour < 18 and weekday < 5 else 0.18
        else:
            occupancy = min(1.0, max(0.0, row.wifi / max_wifi))
        temperature = row.temperature if row.temperature is not None else average_temp
        matrix.append([
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7),
            (temperature - average_temp) / 15,
            occupancy,
            (offset + index) / 1000,
        ])
    return np.asarray(matrix, dtype=np.float32)


def build_models(seed: int) -> dict[str, object]:
    return {
        "XGBoost": XGBRegressor(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.04,
            num_leaves=15,
            subsample=0.9,
            colsample_bytree=0.9,
            verbosity=-1,
            random_state=seed,
            n_jobs=1,
        ),
    }


def model_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    errors = actual - predicted
    actual_total = float(np.sum(np.abs(actual)))
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "wape": float(np.sum(np.abs(errors)) / actual_total * 100) if actual_total > 0 else None,
    }


def predict_nonnegative(model: object, features: np.ndarray) -> np.ndarray:
    return np.maximum(0, model.predict(features))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/forecast")
def forecast(
    payload: ForecastRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    expected_token = os.environ.get("ENERGY_ML_SERVICE_TOKEN")
    client_host = request.client.host if request.client else ""
    if expected_token:
        if not authorization or not hmac.compare_digest(authorization, f"Bearer {expected_token}"):
            raise HTTPException(status_code=401, detail="Unauthorized model-service request.")
    elif client_host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(status_code=503, detail="Configure ENERGY_ML_SERVICE_TOKEN before exposing the model service.")
    rows = sorted(payload.rows, key=lambda row: row.timestamp)
    if any(not np.isfinite(row.energy) for row in rows):
        raise HTTPException(status_code=422, detail="Energy values must be finite.")
    timestamps = [row.timestamp for row in rows]
    if len(set(timestamps)) != len(timestamps):
        raise HTTPException(status_code=422, detail="Timestamps must be unique.")

    split = max(12, min(len(rows) - 1, int(len(rows) * 0.8)))
    training, holdout = rows[:split], rows[split:]
    train_wifi_values = [row.wifi for row in training if row.wifi is not None]
    train_max_wifi = max([1.0, *train_wifi_values])
    train_temperatures = [row.temperature for row in training if row.temperature is not None]
    train_average_temp = float(np.mean(train_temperatures)) if train_temperatures else 18.0
    train_x = feature_matrix(training, train_max_wifi, train_average_temp, 0)
    holdout_x = feature_matrix(holdout, train_max_wifi, train_average_temp, split)
    actual = np.asarray([row.energy for row in holdout], dtype=np.float64)

    evaluations: list[dict[str, object]] = []
    for name, model in build_models(42).items():
        model.fit(train_x, np.asarray([row.energy for row in training], dtype=np.float64))
        predictions = predict_nonnegative(model, holdout_x)
        evaluations.append({"name": name, **model_metrics(actual, predictions)})
    evaluations.sort(key=lambda item: float(item["mae"]))
    selected_name = str(evaluations[0]["name"])

    wifi_values = [row.wifi for row in rows if row.wifi is not None]
    max_wifi = max([1.0, *wifi_values])
    temperatures = [row.temperature for row in rows if row.temperature is not None]
    average_temp = float(np.mean(temperatures)) if temperatures else 18.0
    full_x = feature_matrix(rows, max_wifi, average_temp, 0)
    future_rows = [
        EnergyRow(timestamp=rows[-1].timestamp + timedelta(hours=step), energy=0, temperature=average_temp, wifi=None)
        for step in range(1, 25)
    ]
    future_x = feature_matrix(future_rows, max_wifi, average_temp, len(rows))
    selected_model = build_models(42)[selected_name]
    selected_model.fit(full_x, np.asarray([row.energy for row in rows], dtype=np.float64))
    future_predictions = predict_nonnegative(selected_model, future_x)

    history_rows = rows[-48:]
    history_x = feature_matrix(history_rows, max_wifi, average_temp, len(rows) - len(history_rows))
    history_predictions = predict_nonnegative(selected_model, history_x)
    return {
        "metrics": evaluations,
        "selectedModel": selected_name,
        "forecast": [
            {"timestamp": row.timestamp.isoformat(), "predicted": float(value), "occupancy": (62.0 if 8 <= row.timestamp.hour < 18 and row.timestamp.weekday() < 5 else 18.0)}
            for row, value in zip(future_rows, future_predictions)
        ],
        "history": [
            {"timestamp": row.timestamp.isoformat(), "actual": row.energy, "predicted": float(value), "occupancy": (min(1.0, max(0.0, row.wifi / max_wifi)) if row.wifi is not None else (0.62 if 8 <= row.timestamp.hour < 18 and row.timestamp.weekday() < 5 else 0.18)) * 100}
            for row, value in zip(history_rows, history_predictions)
        ],
    }
