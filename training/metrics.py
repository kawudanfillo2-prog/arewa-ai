"""Append-only CSV metrics for AREWA AI training runs."""
import csv
import math
from pathlib import Path


class TrainingMetrics:
    """Write one row per optimizer step; safe to resume by appending."""

    FIELDS = ("epoch", "step", "loss", "learning_rate")

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDS).writeheader()

    def log(self, *, epoch, step, loss, learning_rate):
        values = {
            "epoch": int(epoch),
            "step": int(step),
            "loss": float(loss),
            "learning_rate": float(learning_rate),
        }
        if not all(math.isfinite(x) for x in (values["loss"], values["learning_rate"])):
            raise ValueError("Metrics must be finite numbers")
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=self.FIELDS).writerow(values)
