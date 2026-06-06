"""Small persistence helpers: tables (csv + markdown), metrics (json),
predictions (npz)."""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

from . import config as C


def save_table(df: pd.DataFrame, name: str, float_format: str = "%.4f",
               index: bool = False) -> str:
    """Write a DataFrame to results/tables/<name>.csv and .md."""
    csv_path = os.path.join(C.TABLES, f"{name}.csv")
    md_path = os.path.join(C.TABLES, f"{name}.md")
    df.to_csv(csv_path, index=index, float_format=float_format)
    try:
        md = df.to_markdown(index=index, floatfmt=".4f")
    except Exception:
        md = df.to_string(index=index)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(f"# {name}\n\n{md}\n")
    return csv_path


def save_metrics(key: str, payload: dict) -> str:
    path = os.path.join(C.METRICS_DIR, f"{key}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    return path


def load_metrics(key: str) -> dict:
    with open(os.path.join(C.METRICS_DIR, f"{key}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def all_metric_keys() -> list[str]:
    out = []
    for fn in os.listdir(C.METRICS_DIR):
        if fn.endswith(".json"):
            out.append(fn[:-5])
    return sorted(out)


def save_predictions(key: str, val_proba, test_proba) -> str:
    path = os.path.join(C.PREDS, f"{key}.npz")
    np.savez_compressed(path,
                        val_proba=np.asarray(val_proba, dtype=float),
                        test_proba=np.asarray(test_proba, dtype=float))
    return path


def load_predictions(key: str):
    d = np.load(os.path.join(C.PREDS, f"{key}.npz"))
    return d["val_proba"], d["test_proba"]


def save_targets(y_train, y_val, y_test) -> str:
    path = os.path.join(C.PREDS, "_targets.npz")
    np.savez_compressed(path,
                        y_train=np.asarray(y_train, dtype=int),
                        y_val=np.asarray(y_val, dtype=int),
                        y_test=np.asarray(y_test, dtype=int))
    return path


def load_targets():
    d = np.load(os.path.join(C.PREDS, "_targets.npz"))
    return d["y_train"], d["y_val"], d["y_test"]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")
