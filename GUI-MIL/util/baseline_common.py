from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Sampler


POSITIVE_LABEL = 1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    if y.size == 0:
        raise ValueError("empty targets")
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "bacc": float((recall + specificity) / 2),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


class BalancedPatientBatchSampler(Sampler[List[int]]):
    """Yield 4 positive and 12 negative patients per training batch by default."""

    def __init__(
        self,
        labels: Sequence[int],
        positive_per_batch: int = 4,
        negative_per_batch: int = 12,
        seed: int = 777,
    ) -> None:
        self.labels = [int(v) for v in labels]
        self.pos = [i for i, y in enumerate(self.labels) if y == 1]
        self.neg = [i for i, y in enumerate(self.labels) if y == 0]
        if not self.pos or not self.neg:
            raise ValueError("training split must contain both classes")
        self.n_pos = int(positive_per_batch)
        self.n_neg = int(negative_per_batch)
        if self.n_pos <= 0 or self.n_neg <= 0:
            raise ValueError("per-class batch sizes must be positive")
        self.seed = int(seed)
        self.epoch = 0
        self.num_batches = max(1, math.ceil(len(self.neg) / self.n_neg))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    @staticmethod
    def _draw(pool: Sequence[int], count: int, rng: random.Random) -> List[int]:
        if len(pool) >= count:
            return rng.sample(list(pool), count)
        return [rng.choice(pool) for _ in range(count)]

    def __iter__(self) -> Iterable[List[int]]:
        rng = random.Random(self.seed + 1009 * self.epoch)
        for _ in range(self.num_batches):
            batch = self._draw(self.pos, self.n_pos, rng) + self._draw(self.neg, self.n_neg, rng)
            rng.shuffle(batch)
            yield batch


@dataclass
class EarlyStopState:
    best_score: float = -float("inf")
    best_epoch: int = -1
    bad_epochs: int = 0

    def update(self, score: float, epoch: int) -> bool:
        improved = score > self.best_score + 1e-12
        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved


def amp_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def aggregate_seed_results(output_root: Path, models: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    metric_names = ["bacc", "precision", "recall", "specificity", "f1"]
    rows: List[Dict[str, Any]] = []
    for model in models:
        records = []
        for seed in seeds:
            path = output_root / model / f"seed_{seed}" / "result.json"
            if path.exists():
                records.append(json.loads(path.read_text(encoding="utf-8")))
        row: Dict[str, Any] = {"model": model, "completed_seeds": len(records)}
        for metric in metric_names:
            vals = np.asarray([r["test"][metric] for r in records], dtype=np.float64)
            row[f"{metric}_mean"] = float(vals.mean()) if vals.size else ""
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else (0.0 if vals.size else "")
        rows.append(row)
    write_csv(output_root / "summary_5seeds.csv", rows)
    atomic_json(output_root / "summary_5seeds.json", rows)
    return rows
