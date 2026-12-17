"""Inspection history logging and dashboard analytics for FreshVision AI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from utils.helpers import INSPECTION_LOG_PATH

HISTORY_COLUMNS: list[str] = [
    "inspection_id",
    "timestamp",
    "image_name",
    "food_category",
    "freshness",
    "confidence_pct",
    "inspection_status",
    "focus_region",
    "inspected_by",
]


def load_inspection_history(log_path: Path = INSPECTION_LOG_PATH) -> pd.DataFrame:
    """Load the inspection history CSV into a DataFrame, or return an empty schema."""
    if not Path(log_path).is_file():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    try:
        df = pd.read_csv(log_path)
        for col in HISTORY_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[HISTORY_COLUMNS]
    except Exception:
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def record_inspection(
    inspection_id: str,
    image_name: str,
    food_category: str,
    freshness: str,
    confidence_pct: float,
    inspection_status: str,
    focus_region: str = "N/A",
    timestamp: str | None = None,
    log_path: Path = INSPECTION_LOG_PATH,
    inspected_by: str = "anonymous",
) -> pd.DataFrame:
    """Append a real inspection record to the CSV log and return updated history."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_row = pd.DataFrame(
        [
            {
                "inspection_id": inspection_id,
                "timestamp": ts,
                "image_name": image_name,
                "food_category": food_category,
                "freshness": freshness,
                "confidence_pct": round(float(confidence_pct), 2),
                "inspection_status": inspection_status,
                "focus_region": focus_region,
                "inspected_by": inspected_by,
            }
        ]
    )

    existing = load_inspection_history(log_path)
    updated = (
        new_row.copy()
        if existing.empty
        else pd.concat([existing, new_row], ignore_index=True)
    )
    updated.to_csv(log_path, index=False)
    return updated


def clear_inspection_history(log_path: Path = INSPECTION_LOG_PATH) -> None:
    """Delete the saved inspection log file if it exists."""
    log_path = Path(log_path)
    if log_path.is_file():
        log_path.unlink()


def compute_dashboard_metrics(history_df: pd.DataFrame) -> dict[str, Any]:
    """Compute real KPIs and chart breakdowns from inspection history."""
    if history_df.empty:
        return {
            "total_inspected": 0,
            "fresh_count": 0,
            "rotten_count": 0,
            "uncertain_count": 0,
            "freshness_pct": 0.0,
            "avg_confidence": 0.0,
            "category_counts": pd.DataFrame(columns=["food_category", "count"]),
            "freshness_by_category": pd.DataFrame(
                columns=["food_category", "freshness", "count"]
            ),
            "recent_history": history_df,
        }

    total_inspected = int(len(history_df))
    fresh_count = int((history_df["freshness"] == "FRESH").sum())
    rotten_count = int((history_df["freshness"] == "ROTTEN").sum())
    uncertain_count = int((history_df["freshness"] == "UNCERTAIN").sum())

    decided_count = fresh_count + rotten_count
    freshness_pct = (fresh_count / decided_count * 100.0) if decided_count > 0 else 0.0
    avg_confidence = float(pd.to_numeric(history_df["confidence_pct"], errors="coerce").mean() or 0.0)

    category_counts = (
        history_df.groupby("food_category", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
    )

    freshness_by_category = (
        history_df.groupby(["food_category", "freshness"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )

    recent_history = history_df.iloc[::-1].reset_index(drop=True)

    return {
        "total_inspected": total_inspected,
        "fresh_count": fresh_count,
        "rotten_count": rotten_count,
        "uncertain_count": uncertain_count,
        "freshness_pct": freshness_pct,
        "avg_confidence": avg_confidence,
        "category_counts": category_counts,
        "freshness_by_category": freshness_by_category,
        "recent_history": recent_history,
    }
