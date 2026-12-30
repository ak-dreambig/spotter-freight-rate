"""Train the freight rate model and write both prediction files.

Validation approach: the provided training loads run Jan-Oct 2025 and
the loads to predict run Nov-Dec 2025, so I validate the same way the
model will be used. Train on Jan-Aug, measure on Sep-Oct, then retrain
on all of Jan-Oct for the final predictions.

Model: XGBoost predicting rate per mile with an absolute-error
objective. Distance explains most of the price, and a small share of
posted rates are extreme outliers (rate per mile around 8-9 against a
typical 2.15). Absolute error keeps those rows from dragging the model,
while still learning from them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).parent))
from features import add_features

ROOT = Path(__file__).resolve().parent.parent


def make_model() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:absoluteerror",
        n_jobs=4,
        random_state=42,
    )


def main() -> None:
    train_all = pd.read_csv(ROOT / "data/train-test.csv", parse_dates=["date"])
    validation = pd.read_csv(ROOT / "data/validation.csv", parse_dates=["date"])
    december = pd.read_csv(ROOT / "data/december_chart_inputs.csv")

    # Time-based holdout: Jan-Aug train, Sep-Oct measure.
    cut = pd.Timestamp("2025-09-01")
    fit_part = train_all[train_all["date"] < cut]
    holdout = train_all[train_all["date"] >= cut]

    model = make_model()
    model.fit(
        add_features(fit_part),
        fit_part["posted_rate"] / fit_part["distance"],
    )
    holdout_pred = model.predict(add_features(holdout)) * holdout["distance"]
    mae = mean_absolute_error(holdout["posted_rate"], holdout_pred)
    rmse = mean_squared_error(holdout["posted_rate"], holdout_pred) ** 0.5
    mape = np.mean(np.abs(holdout["posted_rate"] - holdout_pred) / holdout["posted_rate"]) * 100
    baseline_rpm = (fit_part["posted_rate"] / fit_part["distance"]).median()
    baseline_pred = holdout["distance"] * baseline_rpm
    baseline_mae = mean_absolute_error(holdout["posted_rate"], baseline_pred)
    print(f"Holdout Sep-Oct 2025 ({len(holdout)} loads)")
    print(f"  baseline median rate-per-mile MAE: {baseline_mae:.2f}")
    print(f"  model MAE: {mae:.2f}  RMSE: {rmse:.2f}  MAPE: {mape:.2f}%")

    # Final model on all Jan-Oct data.
    final = make_model()
    final.fit(
        add_features(train_all),
        train_all["posted_rate"] / train_all["distance"],
    )

    validation_pred = final.predict(add_features(validation)) * validation["distance"]
    out = pd.DataFrame(
        {"load_id": validation["load_id"], "predicted_rate": np.round(validation_pred, 2)}
    )
    assert len(out) == 12000 and out["load_id"].is_unique
    assert out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(out)} rows)")

    # December fixed lane: only the date changes, so build the same
    # feature row the model saw in training. Lexington and Fort Wayne
    # coordinates come from the training data itself.
    coords = {}
    for city in ["Lexington", "Fort Wayne"]:
        rows = train_all[train_all["pickup"] == city]
        if rows.empty:
            rows = train_all[train_all["delivery"] == city]
            coords[city] = (rows["delivery_lat"].iloc[0], rows["delivery_lon"].iloc[0])
        else:
            coords[city] = (rows["pickup_lat"].iloc[0], rows["pickup_lon"].iloc[0])

    dec = december.copy()
    dec["pickup_lat"], dec["pickup_lon"] = coords["Lexington"]
    dec["delivery_lat"], dec["delivery_lon"] = coords["Fort Wayne"]
    # Market index and quote signal are not given for December. Use the
    # training medians so the chart isolates the calendar effect.
    dec["market_index"] = train_all["market_index"].median()
    dec["quote_signal"] = train_all["quote_signal"].median()
    dec_pred = final.predict(add_features(dec)) * dec["distance"]
    december["predicted_rate"] = np.round(dec_pred, 2)
    december.to_csv(ROOT / "data/december_chart_inputs.csv", index=False)
    print("Wrote December predictions:")
    print(december.to_string(index=False))


if __name__ == "__main__":
    main()
