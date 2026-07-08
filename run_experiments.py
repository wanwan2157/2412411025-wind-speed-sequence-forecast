from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import load_dataset
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(
    style="whitegrid",
    rc={
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun"],
        "axes.unicode_minus": False,
    },
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_ROOT / "figures"
METRIC_DIR = OUTPUT_ROOT / "metrics"
MODEL_DIR = OUTPUT_ROOT / "models"


DATASET_REPOS = {
    "10m": "Antajitters/WindSpeed_10m",
    "50m": "Antajitters/WindSpeed_50m",
    "100m": "Antajitters/WindSpeed_100m",
}


BASE_COLUMNS_10M = {
    "Date & Time Stamp": "timestamp",
    "SpeedAvg": "speed_avg_10m",
    "SpeedMax": "speed_max_10m",
    "DirectionAvg": "direction_avg",
    "TemperatureAvg": "temperature_avg",
    "TemperatureMax": "temperature_max",
    "PressureAvg": "pressure_avg",
    "PressureMax": "pressure_max",
    "HumidtyAvg": "humidity_avg",
    "HumityMax": "humidity_max",
}


DERIVED_HEIGHT_COLUMNS = {
    "Date & Time Stamp": "timestamp",
    "SpeedAvg": "speed_avg",
    "Speed Avg 10m": "speed_avg_10m_reference",
}


TARGET_COLUMN = "speed_avg_100m"
LOOKBACK_STEPS = 48
SEED = 42


@dataclass(frozen=True)
class TaskConfig:
    name: str
    display_name: str
    lookback: int
    horizon: int
    max_epochs: int
    patience: int


TASKS = [
    TaskConfig(
        name="single_step",
        display_name="单步预测（未来 10 分钟）",
        lookback=LOOKBACK_STEPS,
        horizon=1,
        max_epochs=20,
        patience=5,
    ),
    TaskConfig(
        name="multi_step_1h",
        display_name="多步预测 A（未来 1 小时）",
        lookback=LOOKBACK_STEPS,
        horizon=6,
        max_epochs=24,
        patience=6,
    ),
    TaskConfig(
        name="multi_step_16h",
        display_name="多步预测 B（未来 16 小时）",
        lookback=LOOKBACK_STEPS,
        horizon=96,
        max_epochs=30,
        patience=7,
    ),
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_directories() -> None:
    for directory in [DATA_RAW_DIR, DATA_PROCESSED_DIR, OUTPUT_ROOT, FIGURE_DIR, METRIC_DIR, MODEL_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def load_height_dataframe(height: str) -> pd.DataFrame:
    dataset = load_dataset(DATASET_REPOS[height])
    frame = pd.concat(
        [dataset["train"].to_pandas(), dataset["val"].to_pandas(), dataset["test"].to_pandas()],
        ignore_index=True,
    )
    frame["Date & Time Stamp"] = pd.to_datetime(frame["Date & Time Stamp"], format="%m/%d/%Y %H:%M")
    frame = frame.sort_values("Date & Time Stamp").reset_index(drop=True)
    frame.to_csv(DATA_RAW_DIR / f"wind_{height}_raw.csv", index=False, encoding="utf-8-sig")
    return frame


def build_merged_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    df10 = load_height_dataframe("10m").rename(columns=BASE_COLUMNS_10M)
    df50 = load_height_dataframe("50m").rename(columns=DERIVED_HEIGHT_COLUMNS)
    df100 = load_height_dataframe("100m").rename(columns=DERIVED_HEIGHT_COLUMNS)

    merged = df10.copy()
    merged = merged.merge(
        df50[["timestamp", "speed_avg"]],
        on="timestamp",
        how="inner",
        suffixes=("", "_50m_tmp"),
    )
    merged = merged.rename(columns={"speed_avg": "speed_avg_50m"})
    merged = merged.merge(
        df100[["timestamp", "speed_avg"]],
        on="timestamp",
        how="inner",
        suffixes=("", "_100m_tmp"),
    )
    merged = merged.rename(columns={"speed_avg": "speed_avg_100m"})
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    summary = {
        "row_count": int(len(merged)),
        "column_count": int(merged.shape[1]),
        "start_time": merged["timestamp"].min().isoformat(),
        "end_time": merged["timestamp"].max().isoformat(),
        "sampling_interval_minutes": int(
            merged["timestamp"].diff().dropna().dt.total_seconds().mode().iat[0] // 60
        ),
        "duplicate_timestamps": int(merged["timestamp"].duplicated().sum()),
    }
    return merged, summary


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = frame.copy()
    missing_before = df.isna().sum().to_dict()

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    if df[numeric_columns].isna().any().any():
        df[numeric_columns] = df[numeric_columns].interpolate(method="linear", limit_direction="both")
        df[numeric_columns] = df[numeric_columns].ffill().bfill()

    anomaly_counts = {
        "humidity_avg_above_100": int((df["humidity_avg"] > 100).sum()),
        "humidity_max_above_100": int((df["humidity_max"] > 100).sum()),
        "negative_speed_values": int(
            (df[["speed_avg_10m", "speed_max_10m", "speed_avg_50m", "speed_avg_100m"]] < 0).sum().sum()
        ),
    }

    df["humidity_avg"] = df["humidity_avg"].clip(lower=0, upper=100)
    df["humidity_max"] = df["humidity_max"].clip(lower=0, upper=100)
    df["direction_avg"] = np.mod(df["direction_avg"], 360)
    speed_columns = ["speed_avg_10m", "speed_max_10m", "speed_avg_50m", "speed_avg_100m"]
    df[speed_columns] = df[speed_columns].clip(lower=0)

    cleaning_summary = {
        "missing_values_before": {key: int(value) for key, value in missing_before.items()},
        "missing_values_after": {key: int(value) for key, value in df.isna().sum().to_dict().items()},
        "anomaly_counts": anomaly_counts,
        "strategy": {
            "missing_values": "若存在缺失值则进行线性插值，并使用前向/后向填充兜底；本数据集中实际缺失值为 0。",
            "anomalies": "将湿度裁剪到 [0, 100]，将风向按 360 度取模，并将风速类变量限制为非负值。",
        },
    }
    return df, cleaning_summary


def engineer_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    radians = np.deg2rad(df["direction_avg"])
    df["direction_sin"] = np.sin(radians)
    df["direction_cos"] = np.cos(radians)

    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    day_of_week = df["timestamp"].dt.dayofweek
    df["weekday_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
    df["weekday_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)

    day_of_year = df["timestamp"].dt.dayofyear
    df["yearday_sin"] = np.sin(2 * np.pi * day_of_year / 365.0)
    df["yearday_cos"] = np.cos(2 * np.pi * day_of_year / 365.0)

    df["speed_shear_50_10"] = df["speed_avg_50m"] - df["speed_avg_10m"]
    df["speed_shear_100_50"] = df["speed_avg_100m"] - df["speed_avg_50m"]
    df["speed_ratio_50_10"] = df["speed_avg_50m"] / (df["speed_avg_10m"] + 1e-3)
    df["speed_ratio_100_50"] = df["speed_avg_100m"] / (df["speed_avg_50m"] + 1e-3)

    df["gust_gap_10m"] = df["speed_max_10m"] - df["speed_avg_10m"]
    df["temperature_gap"] = df["temperature_max"] - df["temperature_avg"]
    df["pressure_gap"] = df["pressure_max"] - df["pressure_avg"]
    df["humidity_gap"] = df["humidity_max"] - df["humidity_avg"]

    df["speed_avg_100m_roll_mean_1h"] = df["speed_avg_100m"].rolling(window=6, min_periods=1).mean()
    df["speed_avg_100m_roll_std_1h"] = df["speed_avg_100m"].rolling(window=6, min_periods=1).std().fillna(0)
    df["pressure_change_1h"] = df["pressure_avg"].diff(periods=6).fillna(0)
    df["humidity_change_1h"] = df["humidity_avg"].diff(periods=6).fillna(0)

    feature_columns = [
        "speed_avg_10m",
        "speed_max_10m",
        "speed_avg_50m",
        "speed_avg_100m",
        "direction_sin",
        "direction_cos",
        "temperature_avg",
        "temperature_max",
        "pressure_avg",
        "pressure_max",
        "humidity_avg",
        "humidity_max",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "yearday_sin",
        "yearday_cos",
        "speed_shear_50_10",
        "speed_shear_100_50",
        "speed_ratio_50_10",
        "speed_ratio_100_50",
        "gust_gap_10m",
        "temperature_gap",
        "pressure_gap",
        "humidity_gap",
        "speed_avg_100m_roll_mean_1h",
        "speed_avg_100m_roll_std_1h",
        "pressure_change_1h",
        "humidity_change_1h",
    ]
    return df, feature_columns


def split_time_series(frame: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    total = len(frame)
    train_end = int(total * 0.7)
    val_end = int(total * 0.9)

    split_frames = {
        "train": frame.iloc[:train_end].reset_index(drop=True),
        "val": frame.iloc[train_end:val_end].reset_index(drop=True),
        "test": frame.iloc[val_end:].reset_index(drop=True),
    }

    split_summary = {
        "train_rows": int(len(split_frames["train"])),
        "val_rows": int(len(split_frames["val"])),
        "test_rows": int(len(split_frames["test"])),
        "train_ratio": round(len(split_frames["train"]) / total, 4),
        "val_ratio": round(len(split_frames["val"]) / total, 4),
        "test_ratio": round(len(split_frames["test"]) / total, 4),
        "train_end_timestamp": split_frames["train"]["timestamp"].iloc[-1].isoformat(),
        "val_end_timestamp": split_frames["val"]["timestamp"].iloc[-1].isoformat(),
        "test_end_timestamp": split_frames["test"]["timestamp"].iloc[-1].isoformat(),
    }
    return split_frames, split_summary


def create_sequences(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = frame[feature_columns].to_numpy(dtype=np.float32)
    target = frame[target_column].to_numpy(dtype=np.float32)
    timestamps = frame["timestamp"].to_numpy()

    sequence_count = len(frame) - lookback - horizon + 1
    if sequence_count <= 0:
        raise ValueError(f"样本数量不足，无法创建 lookback={lookback}, horizon={horizon} 的序列。")

    x_array = np.zeros((sequence_count, lookback, len(feature_columns)), dtype=np.float32)
    y_array = np.zeros((sequence_count, horizon), dtype=np.float32)
    timestamp_array = np.empty((sequence_count, horizon), dtype="datetime64[ns]")

    for index in range(sequence_count):
        history_end = index + lookback
        future_end = history_end + horizon
        x_array[index] = values[index:history_end]
        y_array[index] = target[history_end:future_end]
        timestamp_array[index] = timestamps[history_end:future_end]
    return x_array, y_array, timestamp_array


def build_all_task_arrays(
    split_frames: dict[str, pd.DataFrame],
    feature_columns: list[str],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    all_arrays: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for task in TASKS:
        split_arrays: dict[str, dict[str, np.ndarray]] = {}
        for split_name, split_frame in split_frames.items():
            x_array, y_array, ts_array = create_sequences(
                split_frame,
                feature_columns,
                TARGET_COLUMN,
                task.lookback,
                task.horizon,
            )
            split_arrays[split_name] = {"x": x_array, "y": y_array, "timestamps": ts_array}
        all_arrays[task.name] = split_arrays
    return all_arrays


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    flattened_true = y_true.reshape(-1)
    flattened_pred = y_pred.reshape(-1)
    mse = mean_squared_error(flattened_true, flattened_pred)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(flattened_true, flattened_pred)
    r2 = r2_score(flattened_true, flattened_pred)
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
    }


def inverse_scale_targets(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return values * std + mean


class SequenceDataset(Dataset):
    def __init__(self, x_array: np.ndarray, y_array: np.ndarray) -> None:
        self.x = torch.from_numpy(x_array.astype(np.float32))
        self.y = torch.from_numpy(y_array.astype(np.float32))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x_tensor: torch.Tensor) -> torch.Tensor:
        return x_tensor + self.pe[:, : x_tensor.size(1)]


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_size),
        )

    def forward(self, x_tensor: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x_tensor)
        return self.head(output[:, -1, :])


class TransformerRegressor(nn.Module):
    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        d_model = 64
        self.input_projection = nn.Linear(input_size, d_model)
        self.position = PositionalEncoding(d_model=d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, output_size),
        )

    def forward(self, x_tensor: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(x_tensor)
        encoded = self.encoder(self.position(projected))
        return self.head(encoded[:, -1, :])


def make_dataloaders(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    batch_size: int = 128,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(SequenceDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(val_x, val_y), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def scale_feature_arrays(
    task_arrays: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    train_shape = task_arrays["train"]["x"].shape
    feature_scaler = StandardScaler()
    feature_scaler.fit(task_arrays["train"]["x"].reshape(-1, train_shape[-1]))

    target_mean = float(task_arrays["train"]["y"].mean())
    target_std = float(task_arrays["train"]["y"].std())
    if target_std == 0:
        target_std = 1.0

    scaled_arrays: dict[str, dict[str, np.ndarray]] = {}
    for split_name, split_data in task_arrays.items():
        x_shape = split_data["x"].shape
        scaled_x = feature_scaler.transform(split_data["x"].reshape(-1, x_shape[-1])).reshape(x_shape).astype(np.float32)
        scaled_y = ((split_data["y"] - target_mean) / target_std).astype(np.float32)
        scaled_arrays[split_name] = {"x": scaled_x, "y": scaled_y}

    scaler_state = {
        "feature_mean": feature_scaler.mean_.tolist(),
        "feature_scale": feature_scaler.scale_.tolist(),
        "target_mean": target_mean,
        "target_std": target_std,
    }
    return scaled_arrays, scaler_state


def run_linear_regression(
    task: TaskConfig,
    task_arrays: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model = LinearRegression()

    train_x = task_arrays["train"]["x"].reshape(task_arrays["train"]["x"].shape[0], -1)
    val_x = task_arrays["val"]["x"].reshape(task_arrays["val"]["x"].shape[0], -1)
    test_x = task_arrays["test"]["x"].reshape(task_arrays["test"]["x"].shape[0], -1)
    train_y = task_arrays["train"]["y"]

    x_scaler = StandardScaler()
    train_x_scaled = x_scaler.fit_transform(train_x)
    val_x_scaled = x_scaler.transform(val_x)
    test_x_scaled = x_scaler.transform(test_x)

    started_at = time.time()
    model.fit(train_x_scaled, train_y)
    train_seconds = time.time() - started_at

    val_pred = model.predict(val_x_scaled)
    test_pred = model.predict(test_x_scaled)

    torch.save(
        {
            "model_type": "LinearRegression",
            "task": asdict(task),
            "feature_scaler_mean": x_scaler.mean_,
            "feature_scaler_scale": x_scaler.scale_,
            "model": model,
        },
        MODEL_DIR / f"{task.name}_linear_regression.pth",
    )

    metrics = {
        "model": "LinearRegression",
        "task": task.name,
        "task_display_name": task.display_name,
        "train_time_seconds": round(train_seconds, 4),
        "val_metrics": compute_metrics(task_arrays["val"]["y"], val_pred),
        "test_metrics": compute_metrics(task_arrays["test"]["y"], test_pred),
    }

    predictions = {
        "val": val_pred.astype(np.float32),
        "test": test_pred.astype(np.float32),
    }
    return metrics, predictions


def evaluate_torch_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            prediction = model(batch_x).cpu().numpy()
            predictions.append(prediction)
            targets.append(batch_y.numpy())
    return np.concatenate(targets, axis=0), np.concatenate(predictions, axis=0)


def train_torch_model(
    model: nn.Module,
    task: TaskConfig,
    model_name: str,
    scaled_arrays: dict[str, dict[str, np.ndarray]],
    original_arrays: dict[str, dict[str, np.ndarray]],
    scaler_state: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    train_loader, val_loader = make_dataloaders(
        scaled_arrays["train"]["x"],
        scaled_arrays["train"]["y"],
        scaled_arrays["val"]["x"],
        scaled_arrays["val"]["y"],
    )
    test_loader = DataLoader(
        SequenceDataset(scaled_arrays["test"]["x"], scaled_arrays["test"]["y"]),
        batch_size=128,
        shuffle=False,
    )

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_state: dict[str, torch.Tensor] | None = None
    best_val_rmse = float("inf")
    wait = 0
    started_at = time.time()
    history: list[dict[str, float]] = []

    for epoch in range(1, task.max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_sample_count = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = criterion(prediction, batch_y)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item()) * batch_x.size(0)
            train_sample_count += batch_x.size(0)

        val_true_scaled, val_pred_scaled = evaluate_torch_model(model, val_loader, device)
        val_true = inverse_scale_targets(val_true_scaled, scaler_state["target_mean"], scaler_state["target_std"])
        val_pred = inverse_scale_targets(val_pred_scaled, scaler_state["target_mean"], scaler_state["target_std"])
        val_rmse = compute_metrics(val_true, val_pred)["rmse"]
        train_loss = train_loss_total / max(train_sample_count, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_rmse": val_rmse})

        print(
            f"[{task.name}][{model_name}] epoch {epoch:02d}/{task.max_epochs} "
            f"train_loss={train_loss:.4f} val_rmse={val_rmse:.4f}"
        )

        if val_rmse < best_val_rmse - 1e-4:
            best_val_rmse = val_rmse
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= task.patience:
                print(f"[{task.name}][{model_name}] early stopping at epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError(f"{model_name} 在任务 {task.name} 上未保存到有效参数。")

    model.load_state_dict(best_state)
    train_seconds = time.time() - started_at

    val_true_scaled, val_pred_scaled = evaluate_torch_model(model, val_loader, device)
    test_true_scaled, test_pred_scaled = evaluate_torch_model(model, test_loader, device)
    val_pred = inverse_scale_targets(val_pred_scaled, scaler_state["target_mean"], scaler_state["target_std"])
    test_pred = inverse_scale_targets(test_pred_scaled, scaler_state["target_mean"], scaler_state["target_std"])

    val_true = original_arrays["val"]["y"]
    test_true = original_arrays["test"]["y"]

    torch.save(
        {
            "model_type": model_name,
            "task": asdict(task),
            "state_dict": best_state,
            "scaler_state": scaler_state,
            "history": history,
        },
        MODEL_DIR / f"{task.name}_{model_name.lower()}.pth",
    )

    metrics = {
        "model": model_name,
        "task": task.name,
        "task_display_name": task.display_name,
        "train_time_seconds": round(train_seconds, 4),
        "val_metrics": compute_metrics(val_true, val_pred),
        "test_metrics": compute_metrics(test_true, test_pred),
    }
    predictions = {
        "val": val_pred.astype(np.float32),
        "test": test_pred.astype(np.float32),
    }
    return metrics, predictions


def save_prediction_csv(
    task: TaskConfig,
    model_name: str,
    timestamps: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    rows: list[dict[str, Any]] = []
    for sample_index in range(y_true.shape[0]):
        for horizon_index in range(y_true.shape[1]):
            rows.append(
                {
                    "sample_index": sample_index,
                    "horizon_step": horizon_index + 1,
                    "timestamp": pd.Timestamp(timestamps[sample_index, horizon_index]),
                    "actual": float(y_true[sample_index, horizon_index]),
                    "predicted": float(y_pred[sample_index, horizon_index]),
                }
            )
    pd.DataFrame(rows).to_csv(
        METRIC_DIR / f"{task.name}_{model_name.lower()}_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )


def plot_dataset_distribution(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, column, title in zip(
        axes,
        ["speed_avg_10m", "speed_avg_50m", "speed_avg_100m"],
        ["10m 平均风速分布", "50m 平均风速分布", "100m 平均风速分布"],
    ):
        sns.histplot(frame[column], bins=35, kde=True, ax=axis, color="#2C7FB8")
        axis.set_title(title)
        axis.set_xlabel("风速")
        axis.set_ylabel("频数")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "wind_speed_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_correlation(frame: pd.DataFrame) -> None:
    columns = [
        "speed_avg_10m",
        "speed_avg_50m",
        "speed_avg_100m",
        "speed_max_10m",
        "temperature_avg",
        "pressure_avg",
        "humidity_avg",
        "direction_sin",
        "direction_cos",
        "speed_shear_50_10",
        "speed_shear_100_50",
        "speed_avg_100m_roll_mean_1h",
    ]
    corr = frame[columns].corr()
    fig, axis = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", square=True, ax=axis)
    axis.set_title("关键特征相关性热力图")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_correlation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(metric_frame: pd.DataFrame) -> None:
    for task_name, task_frame in metric_frame.groupby("task"):
        melted = task_frame.melt(
            id_vars=["model"],
            value_vars=["rmse", "mae", "r2"],
            var_name="metric",
            value_name="value",
        )
        fig, axis = plt.subplots(figsize=(10, 5))
        sns.barplot(data=melted, x="metric", y="value", hue="model", ax=axis)
        display_name = task_frame["task_display_name"].iloc[0]
        axis.set_title(f"{display_name} 测试集指标对比")
        axis.set_xlabel("指标")
        axis.set_ylabel("数值")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"{task_name}_metric_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_prediction_comparison(
    task: TaskConfig,
    predictions: dict[str, np.ndarray],
    task_arrays: dict[str, dict[str, np.ndarray]],
) -> None:
    true_values = task_arrays["test"]["y"]
    timestamps = task_arrays["test"]["timestamps"]
    display_name = task.display_name

    if task.horizon == 1:
        sample_count = min(220, true_values.shape[0])
        plot_timestamps = pd.to_datetime(timestamps[:sample_count, 0])
        fig, axis = plt.subplots(figsize=(12, 5))
        axis.plot(plot_timestamps, true_values[:sample_count, 0], label="真实值", linewidth=2.2, color="#1B4332")
        palette = {"LinearRegression": "#2C7FB8", "LSTM": "#D94801", "Transformer": "#7B3294"}
        for model_name, pred_values in predictions.items():
            axis.plot(plot_timestamps, pred_values[:sample_count, 0], label=model_name, linewidth=1.5, color=palette[model_name])
        axis.set_title(f"{display_name} 测试集预测对比")
        axis.set_xlabel("时间")
        axis.set_ylabel("100m 风速")
        axis.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"{task.name}_prediction_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    example_index = min(20, true_values.shape[0] - 1)
    plot_timestamps = pd.to_datetime(timestamps[example_index])
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(plot_timestamps, true_values[example_index], label="真实值", linewidth=2.2, color="#1B4332")
    palette = {"LinearRegression": "#2C7FB8", "LSTM": "#D94801", "Transformer": "#7B3294"}
    for model_name, pred_values in predictions.items():
        axis.plot(plot_timestamps, pred_values[example_index], label=model_name, linewidth=1.5, color=palette[model_name])
    axis.set_title(f"{display_name} 示例预测轨迹")
    axis.set_xlabel("未来时间点")
    axis.set_ylabel("100m 风速")
    axis.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{task.name}_prediction_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(skip_training: bool = False) -> None:
    ensure_directories()
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    merged_df, dataset_summary = build_merged_dataset()
    cleaned_df, cleaning_summary = clean_dataset(merged_df)
    featured_df, feature_columns = engineer_features(cleaned_df)
    split_frames, split_summary = split_time_series(featured_df)
    all_task_arrays = build_all_task_arrays(split_frames, feature_columns)

    featured_df.to_csv(DATA_PROCESSED_DIR / "merged_wind_dataset.csv", index=False, encoding="utf-8-sig")

    plot_dataset_distribution(featured_df)
    plot_feature_correlation(featured_df)

    metric_rows: list[dict[str, Any]] = []
    task_report: dict[str, Any] = {}

    for task in TASKS:
        task_arrays = all_task_arrays[task.name]
        task_report[task.name] = {
            "display_name": task.display_name,
            "lookback_steps": task.lookback,
            "horizon_steps": task.horizon,
            "train_samples": int(task_arrays["train"]["x"].shape[0]),
            "val_samples": int(task_arrays["val"]["x"].shape[0]),
            "test_samples": int(task_arrays["test"]["x"].shape[0]),
        }

        if skip_training:
            continue

        print(f"\n===== 开始任务：{task.display_name} =====")
        scaled_arrays, scaler_state = scale_feature_arrays(task_arrays)

        linear_metrics, linear_predictions = run_linear_regression(task, task_arrays)
        metric_rows.append(
            {
                "task": task.name,
                "task_display_name": task.display_name,
                "model": "LinearRegression",
                **linear_metrics["test_metrics"],
                "val_rmse": linear_metrics["val_metrics"]["rmse"],
                "train_time_seconds": linear_metrics["train_time_seconds"],
            }
        )
        save_prediction_csv(task, "LinearRegression", task_arrays["test"]["timestamps"], task_arrays["test"]["y"], linear_predictions["test"])

        lstm_metrics, lstm_predictions = train_torch_model(
            model=LSTMRegressor(input_size=len(feature_columns), output_size=task.horizon),
            task=task,
            model_name="LSTM",
            scaled_arrays=scaled_arrays,
            original_arrays=task_arrays,
            scaler_state=scaler_state,
            device=device,
        )
        metric_rows.append(
            {
                "task": task.name,
                "task_display_name": task.display_name,
                "model": "LSTM",
                **lstm_metrics["test_metrics"],
                "val_rmse": lstm_metrics["val_metrics"]["rmse"],
                "train_time_seconds": lstm_metrics["train_time_seconds"],
            }
        )
        save_prediction_csv(task, "LSTM", task_arrays["test"]["timestamps"], task_arrays["test"]["y"], lstm_predictions["test"])

        transformer_metrics, transformer_predictions = train_torch_model(
            model=TransformerRegressor(input_size=len(feature_columns), output_size=task.horizon),
            task=task,
            model_name="Transformer",
            scaled_arrays=scaled_arrays,
            original_arrays=task_arrays,
            scaler_state=scaler_state,
            device=device,
        )
        metric_rows.append(
            {
                "task": task.name,
                "task_display_name": task.display_name,
                "model": "Transformer",
                **transformer_metrics["test_metrics"],
                "val_rmse": transformer_metrics["val_metrics"]["rmse"],
                "train_time_seconds": transformer_metrics["train_time_seconds"],
            }
        )
        save_prediction_csv(
            task,
            "Transformer",
            task_arrays["test"]["timestamps"],
            task_arrays["test"]["y"],
            transformer_predictions["test"],
        )

        plot_prediction_comparison(
            task,
            predictions={
                "LinearRegression": linear_predictions["test"],
                "LSTM": lstm_predictions["test"],
                "Transformer": transformer_predictions["test"],
            },
            task_arrays=task_arrays,
        )

    with (METRIC_DIR / "dataset_summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(dataset_summary, file_obj, ensure_ascii=False, indent=2)
    with (METRIC_DIR / "cleaning_summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(cleaning_summary, file_obj, ensure_ascii=False, indent=2)
    with (METRIC_DIR / "split_summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(split_summary, file_obj, ensure_ascii=False, indent=2)
    with (METRIC_DIR / "task_summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(task_report, file_obj, ensure_ascii=False, indent=2)
    with (METRIC_DIR / "feature_columns.json").open("w", encoding="utf-8") as file_obj:
        json.dump(feature_columns, file_obj, ensure_ascii=False, indent=2)

    if metric_rows:
        metric_frame = pd.DataFrame(metric_rows).sort_values(["task", "rmse"]).reset_index(drop=True)
        metric_frame.to_csv(METRIC_DIR / "metrics_summary.csv", index=False, encoding="utf-8-sig")
        plot_metric_bars(metric_frame)

        best_rows = metric_frame.loc[metric_frame.groupby("task")["rmse"].idxmin()].reset_index(drop=True)
        best_rows.to_csv(METRIC_DIR / "best_models.csv", index=False, encoding="utf-8-sig")

    print("实验流程完成。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="风速序列预测课程项目实验脚本")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="仅下载与处理数据，不执行模型训练。",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_pipeline(skip_training=arguments.skip_training)
