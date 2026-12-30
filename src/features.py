import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw loads into model features.

    Design choices, from exploration:
    - Negative weights are impossible, so they become missing and the
      model handles missing values natively. Same for validation.
    - City names are not used. Validation contains cities that never
      appear in training, so coordinates and distance carry location.
    - Calendar features let the model learn seasonality, which the
      December fixed-lane chart checks directly.
    """
    out = pd.DataFrame(index=df.index)
    date = pd.to_datetime(df["date"])

    out["distance"] = df["distance"]
    out["log_distance"] = np.log1p(df["distance"])
    weight = df["weight"].where(df["weight"] > 0)
    out["weight"] = weight
    out["weight_missing"] = weight.isna().astype(int)
    out["market_index"] = df["market_index"]
    out["market_missing"] = df["market_index"].isna().astype(int)
    out["quote_signal"] = df["quote_signal"]

    out["pickup_lat"] = df["pickup_lat"]
    out["pickup_lon"] = df["pickup_lon"]
    out["delivery_lat"] = df["delivery_lat"]
    out["delivery_lon"] = df["delivery_lon"]
    out["lat_diff"] = df["delivery_lat"] - df["pickup_lat"]
    out["lon_diff"] = df["delivery_lon"] - df["pickup_lon"]

    out["month"] = date.dt.month
    out["day_of_year"] = date.dt.dayofyear
    out["day_of_week"] = date.dt.dayofweek
    out["sin_doy"] = np.sin(2 * np.pi * date.dt.dayofyear / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * date.dt.dayofyear / 365.25)

    for eq in EQUIPMENT:
        out[f"equipment_{eq}"] = (df["equipment"] == eq).astype(int)

    return out
