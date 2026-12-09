from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


ENCODERS = [
    "usfm_vit_b",
    "resnet50_imagenet",
    "vit_b16_imagenet",
    "mae_vit_b16_imagenet",
    "dinov2_vit_b14",
    "usf_mae_vit_b16",
    "openus_vmamba_s",
    "ultrafedfm",
    "echocare",
    "sam_vit_b",
    "medsam_vit_b",
    "ultrasam_vit_b",
]

REQUIRED_CACHE_FILES = [
    "features.npy",
    "labels.npy",
    "splits.npy",
    "patients.npy",
    "class_names.npy",
    "image_names.npy",
    "image_paths.npy",
]

METADATA_FILES = [
    "labels.npy",
    "splits.npy",
    "patients.npy",
    "class_names.npy",
    "image_names.npy",
    "image_paths.npy",
]

RUN_FIELDS = [
    "encoder",
    "seed",
    "status",
    "feature_dim",
    "num_images",
    "num_patients",
    "elapsed_sec",
    "return_code",
    "best_epoch",
    "best_val_bacc",
    "test_bacc",
    "test_precision_ulcer",
    "test_recall_ulcer",
    "test_specificity",
    "test_f1_ulcer",
    "output_dir",
    "log_path",
    "message",
]

AGGREGATE_METRICS = [
    "best_val_bacc",
    "test_bacc",
    "test_precision_ulcer",
    "test_recall_ulcer",
    "test_specificity",
    "test_f1_ulcer",
]

AGGREGATE_FIELDS = [
    "encoder",
    "status",
    "num_seeds_expected",
    "num_seeds_completed",
    "num_seeds_failed",
    "feature_dim",
    "num_images",
    "num_patients",
]
for metric_name in AGGREGATE_METRICS:
    AGGREGATE_FIELDS.extend([f"{metric_name}_mean", f"{metric_name}_std"])


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Optional[Dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="使用统一图分类配置依次运行全部encoder消融。"
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=script_dir,
        help="run_graph_ablation.py所在目录。",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=script_dir.parent / "encoder_feature_outputs_full",
        help="完整encoder特征缓存根目录。",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=script_dir.parent / "encoder_ablation_outputs",
        help="encoder消融统一输出根目录。",
    )
    parser.add_argument(
        "--train-script",
        type=str,
        default="run_graph_ablation.py",
        help="单个encoder图分类训练脚本文件名。",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ENCODERS,
        default=ENCODERS,
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[777, 778, 779, 780, 781],
        help="每个encoder依次使用的training seeds。",
    )
    parser.add_argument(
        "--env-name",
        type=str,
        default="env_generic",
        help="运行图分类的Conda环境。",
    )
    parser.add_argument("--conda", type=str, default="conda")
    parser.add_argument(
        "--use-current-env",
        action="store_true",
        help="使用当前Python，不通过conda run启动。",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path, base: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def load_metadata(cache_dir: Path, filename: str) -> np.ndarray:
    value = np.load(cache_dir / filename, allow_pickle=True)
    if filename == "labels.npy":
        return np.asarray(value, dtype=np.int64)
    return np.asarray(value).astype(str)


def validate_patient_metadata(
    labels: np.ndarray,
    splits: np.ndarray,
    patients: np.ndarray,
) -> Dict[str, int]:
    patient_state: Dict[str, tuple] = {}
    for label, split, patient in zip(
        labels.tolist(), splits.tolist(), patients.tolist()
    ):
        state = (int(label), str(split))
        old_state = patient_state.setdefault(str(patient), state)
        if old_state != state:
            raise ValueError(
                f"patient {patient!r} has inconsistent label/split: "
                f"{old_state} versus {state}"
            )

    split_counts = Counter(split for _, split in patient_state.values())
    for split in ("train", "val", "test"):
        if split_counts.get(split, 0) == 0:
            raise ValueError(f"no patients found in split={split}")

    train_labels = [
        label for label, split in patient_state.values() if split == "train"
    ]
    if len(set(train_labels)) != 2:
        raise ValueError("train split must contain both labels 0 and 1")

    return {
        "num_patients": len(patient_state),
        "train_patients": split_counts.get("train", 0),
        "val_patients": split_counts.get("val", 0),
        "test_patients": split_counts.get("test", 0),
    }


def validate_caches(feature_root: Path, models: Sequence[str]) -> Dict[str, Dict]:
    reference_metadata: Optional[Dict[str, np.ndarray]] = None
    reference_encoder: Optional[str] = None
    cache_info: Dict[str, Dict] = {}

    for encoder in models:
        cache_dir = feature_root / encoder
        missing = [
            filename
            for filename in REQUIRED_CACHE_FILES
            if not (cache_dir / filename).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{encoder} cache is incomplete; missing: {missing}; "
                f"cache_dir={cache_dir}"
            )

        features = np.load(cache_dir / "features.npy", mmap_mode="r")
        if features.ndim != 2:
            raise ValueError(
                f"{encoder}/features.npy must be 2D, got {features.shape}"
            )
        if features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError(
                f"{encoder}/features.npy has invalid shape={features.shape}"
            )
        if not np.isfinite(features).all():
            raise ValueError(f"{encoder}/features.npy contains NaN or Inf")

        metadata = {
            filename: load_metadata(cache_dir, filename)
            for filename in METADATA_FILES
        }
        for filename, values in metadata.items():
            if len(values) != features.shape[0]:
                raise ValueError(
                    f"{encoder}/{filename} length={len(values)} does not match "
                    f"features rows={features.shape[0]}"
                )

        patient_stats = validate_patient_metadata(
            labels=metadata["labels.npy"],
            splits=metadata["splits.npy"],
            patients=metadata["patients.npy"],
        )

        if reference_metadata is None:
            reference_metadata = metadata
            reference_encoder = encoder
        else:
            for filename in METADATA_FILES:
                if not np.array_equal(metadata[filename], reference_metadata[filename]):
                    raise ValueError(
                        f"cache ordering/content mismatch: {encoder}/{filename} "
                        f"differs from {reference_encoder}/{filename}"
                    )

        cache_info[encoder] = {
            "cache_dir": str(cache_dir),
            "feature_dim": int(features.shape[1]),
            "num_images": int(features.shape[0]),
            **patient_stats,
        }

    return cache_info


def fixed_config(args: argparse.Namespace, seed: int) -> Dict:
    return {
        "epochs": int(args.epochs),
        "batch_size": 16,
        "minority_per_batch": 4,
        "num_workers": int(args.num_workers),
        "hidden_dim": 256,
        "out_dim": 128,
        "proj_dim": 128,
        "dropout": 0.1,
        "gnn_type": "graphsage",
        "num_layers": 3,
        "graph_type": "knn",
        "edge_weight_mode": "binary",
        "knn_k": 5,
        "readout": "attention",
        "classifier": "mlp",
        "loss_type": "supcon_ce",
        "ce_weight": 10.0,
        "supcon_weight": 1.0,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "temperature": 0.07,
        "device": args.device,
        "amp": not args.no_amp,
        "seed": int(seed),
        "save_every": int(args.save_every),
    }


def values_match(actual, expected) -> bool:
    if isinstance(expected, float):
        try:
            return math.isclose(
                float(actual), expected, rel_tol=1e-9, abs_tol=1e-12
            )
        except (TypeError, ValueError):
            return False
    return actual == expected


def completed_run_matches(output_dir: Path, expected: Dict) -> bool:
    config = load_json(output_dir / "config.json")
    metrics = load_json(output_dir / "best_metrics.json")
    history_path = output_dir / "history.csv"
    best_path = output_dir / "checkpoint" / "best.pt"
    if config is None or metrics is None:
        return False
    if not history_path.is_file() or not best_path.is_file():
        return False
    for key, expected_value in expected.items():
        if key not in config or not values_match(config[key], expected_value):
            return False
    try:
        with history_path.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        return bool(rows) and int(rows[-1]["epoch"]) >= int(expected["epochs"])
    except (OSError, ValueError, KeyError):
        return False


def build_command(
    args: argparse.Namespace,
    train_script: Path,
    cache_dir: Path,
    output_dir: Path,
    seed: int,
) -> List[str]:
    if args.use_current_env:
        prefix = [sys.executable]
    else:
        prefix = [
            args.conda,
            "run",
            "--no-capture-output",
            "-n",
            args.env_name,
            "python",
        ]

    command = [
        *prefix,
        str(train_script),
        "--cache-root",
        str(cache_dir),
        "--out-root",
        str(output_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        "16",
        "--minority-per-batch",
        "4",
        "--num-workers",
        str(args.num_workers),
        "--hidden-dim",
        "256",
        "--out-dim",
        "128",
        "--proj-dim",
        "128",
        "--dropout",
        "0.1",
        "--gnn-type",
        "graphsage",
        "--num-layers",
        "3",
        "--graph-type",
        "knn",
        "--edge-weight-mode",
        "binary",
        "--knn-k",
        "5",
        "--readout",
        "attention",
        "--classifier",
        "mlp",
        "--loss-type",
        "supcon_ce",
        "--ce-weight",
        "10",
        "--supcon-weight",
        "1",
        "--lr",
        "0.001",
        "--weight-decay",
        "0.0001",
        "--temperature",
        "0.07",
        "--device",
        args.device,
        "--seed",
        str(seed),
        "--save-every",
        str(args.save_every),
    ]
    if not args.no_amp:
        command.append("--amp")
    return command


def stream_process(command: Sequence[str], cwd: Path, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"

    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"started_at_utc: {utc_now()}\n")
        log_file.write(f"cwd: {cwd}\n")
        log_file.write(f"command: {shlex.join(command)}\n\n")
        log_file.flush()

        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()
            return_code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise

        elapsed = time.perf_counter() - started
        log_file.write(f"\nreturn_code: {return_code}\n")
        log_file.write(f"elapsed_seconds: {elapsed:.6f}\n")
        log_file.write(f"finished_at_utc: {utc_now()}\n")
        return return_code, elapsed


def extract_metrics(output_dir: Path) -> Dict:
    payload = load_json(output_dir / "best_metrics.json") or {}
    test_eval = payload.get("test_eval")
    if not isinstance(test_eval, dict):
        test_eval = {}
    return {
        "best_epoch": payload.get("best_epoch", ""),
        "best_val_bacc": payload.get("best_val_bacc", ""),
        "test_bacc": test_eval.get("bacc", ""),
        "test_precision_ulcer": test_eval.get("precision_ulcer", ""),
        "test_recall_ulcer": test_eval.get("recall_ulcer", ""),
        "test_specificity": test_eval.get("specificity", ""),
        "test_f1_ulcer": test_eval.get("f1_ulcer", ""),
    }


def aggregate_runs(
    models: Sequence[str],
    seeds: Sequence[int],
    rows: List[Dict],
    cache_info: Dict[str, Dict],
) -> List[Dict]:
    aggregate_rows: List[Dict] = []
    completed_statuses = {"passed", "skipped"}

    for encoder in models:
        encoder_rows = [row for row in rows if row.get("encoder") == encoder]
        completed_rows = [
            row for row in encoder_rows if row.get("status") in completed_statuses
        ]
        failed_rows = [
            row
            for row in encoder_rows
            if row.get("status") in {"failed", "interrupted"}
        ]
        aggregate_row = {
            "encoder": encoder,
            "status": (
                "complete"
                if len(completed_rows) == len(seeds)
                else "incomplete"
            ),
            "num_seeds_expected": len(seeds),
            "num_seeds_completed": len(completed_rows),
            "num_seeds_failed": len(failed_rows),
            "feature_dim": cache_info[encoder]["feature_dim"],
            "num_images": cache_info[encoder]["num_images"],
            "num_patients": cache_info[encoder]["num_patients"],
        }

        for metric_name in AGGREGATE_METRICS:
            values = []
            for row in completed_rows:
                value = row.get(metric_name, "")
                if value in ("", None):
                    continue
                try:
                    values.append(float(value))
                except (TypeError, ValueError):
                    continue

            if values:
                aggregate_row[f"{metric_name}_mean"] = float(np.mean(values))
                aggregate_row[f"{metric_name}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) >= 2 else 0.0
                )
            else:
                aggregate_row[f"{metric_name}_mean"] = ""
                aggregate_row[f"{metric_name}_std"] = ""

        aggregate_rows.append(aggregate_row)

    return aggregate_rows


def write_results(
    output_root: Path,
    rows: List[Dict],
    settings: Dict,
    models: Sequence[str],
    seeds: Sequence[int],
    cache_info: Dict[str, Dict],
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    runs_csv_path = output_root / "encoder_ablation_runs.csv"
    with runs_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in RUN_FIELDS})

    with (output_root / "encoder_ablation_runs.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "updated_at_utc": utc_now(),
                "settings": settings,
                "runs": rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    aggregate_rows = aggregate_runs(
        models=models,
        seeds=seeds,
        rows=rows,
        cache_info=cache_info,
    )
    summary_csv_path = output_root / "encoder_ablation_summary.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=AGGREGATE_FIELDS)
        writer.writeheader()
        for row in aggregate_rows:
            writer.writerow(
                {key: row.get(key, "") for key in AGGREGATE_FIELDS}
            )

    with (output_root / "encoder_ablation_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "updated_at_utc": utc_now(),
                "settings": settings,
                "encoders": aggregate_rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def make_row(
    encoder: str,
    seed: int,
    status: str,
    cache_info: Dict,
    output_dir: Path,
    log_path: Path,
    elapsed: float = 0.0,
    return_code="",
    message: str = "",
) -> Dict:
    return {
        "encoder": encoder,
        "seed": int(seed),
        "status": status,
        "feature_dim": cache_info["feature_dim"],
        "num_images": cache_info["num_images"],
        "num_patients": cache_info["num_patients"],
        "elapsed_sec": round(float(elapsed), 3),
        "return_code": return_code,
        **extract_metrics(output_dir),
        "output_dir": str(output_dir),
        "log_path": str(log_path),
        "message": message,
    }


def main() -> None:
    args = parse_args()
    project_root = resolve_path(args.project_root, Path.cwd())
    feature_root = resolve_path(args.feature_root, project_root)
    output_root = resolve_path(args.output_root, project_root)
    train_script = resolve_path(Path(args.train_script), project_root)

    if not train_script.is_file():
        raise FileNotFoundError(f"training script not found: {train_script}")

    models = list(dict.fromkeys(args.models))
    seeds = list(dict.fromkeys(int(seed) for seed in args.seeds))
    if len(seeds) < 1:
        raise ValueError("at least one training seed is required")
    cache_info = validate_caches(feature_root, models)
    training_config = fixed_config(args, seeds[0])
    training_config.pop("seed")
    settings = {
        "project_root": str(project_root),
        "feature_root": str(feature_root),
        "output_root": str(output_root),
        "train_script": str(train_script),
        "models": models,
        "seeds": seeds,
        "num_runs": len(models) * len(seeds),
        "env_name": None if args.use_current_env else args.env_name,
        "fixed_training_config": training_config,
        "split_policy": "reuse fixed split stored in encoder caches",
    }

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "encoder_ablation_config.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)

    print(f"feature_root: {feature_root}")
    print(f"output_root: {output_root}")
    print(f"models: {len(models)}")
    print(f"training_seeds: {seeds}")
    print(f"total_runs: {len(models) * len(seeds)}")
    for encoder in models:
        info = cache_info[encoder]
        print(
            f"  {encoder}: images={info['num_images']}, "
            f"patients={info['num_patients']}, dim={info['feature_dim']}"
        )

    rows: List[Dict] = []
    failed = 0
    skipped = 0
    passed = 0

    jobs = [
        (encoder, seed)
        for encoder in models
        for seed in seeds
    ]

    for index, (encoder, seed) in enumerate(jobs, start=1):
        cache_dir = feature_root / encoder
        output_dir = output_root / encoder / f"seed_{seed}"
        log_path = output_root / "_logs" / encoder / f"seed_{seed}.log"
        expected_config = fixed_config(args, seed)

        print(f"\n[{index}/{len(jobs)}] {encoder} | seed={seed}")

        if not args.force and completed_run_matches(output_dir, expected_config):
            row = make_row(
                encoder=encoder,
                seed=seed,
                status="skipped",
                cache_info=cache_info[encoder],
                output_dir=output_dir,
                log_path=log_path,
                message="matching completed run already exists",
            )
            rows.append(row)
            skipped += 1
            write_results(
                output_root, rows, settings, models, seeds, cache_info
            )
            print("status: skipped")
            continue

        command = build_command(
            args=args,
            train_script=train_script,
            cache_dir=cache_dir,
            output_dir=output_dir,
            seed=seed,
        )
        print(shlex.join(command))

        if args.dry_run:
            rows.append(
                make_row(
                    encoder=encoder,
                    seed=seed,
                    status="dry_run",
                    cache_info=cache_info[encoder],
                    output_dir=output_dir,
                    log_path=log_path,
                    message="command not executed",
                )
            )
            write_results(
                output_root, rows, settings, models, seeds, cache_info
            )
            continue

        try:
            return_code, elapsed = stream_process(
                command=command,
                cwd=project_root,
                log_path=log_path,
            )
        except KeyboardInterrupt:
            rows.append(
                make_row(
                    encoder=encoder,
                    seed=seed,
                    status="interrupted",
                    cache_info=cache_info[encoder],
                    output_dir=output_dir,
                    log_path=log_path,
                    message="interrupted by user",
                )
            )
            write_results(
                output_root, rows, settings, models, seeds, cache_info
            )
            raise

        if return_code == 0 and completed_run_matches(output_dir, expected_config):
            status = "passed"
            message = ""
            passed += 1
        else:
            status = "failed"
            message = (
                f"training exited with return_code={return_code}; "
                f"see {log_path}"
            )
            failed += 1

        rows.append(
            make_row(
                encoder=encoder,
                seed=seed,
                status=status,
                cache_info=cache_info[encoder],
                output_dir=output_dir,
                log_path=log_path,
                elapsed=elapsed,
                return_code=return_code,
                message=message,
            )
        )
        write_results(
            output_root, rows, settings, models, seeds, cache_info
        )
        print(f"status: {status}; elapsed: {elapsed:.1f}s")

        if status == "failed" and args.stop_on_error:
            break

    print(
        f"\nfinished: passed={passed}, skipped={skipped}, failed={failed}, "
        f"total_recorded={len(rows)}/{len(jobs)}"
    )
    print(f"summary: {output_root / 'encoder_ablation_summary.csv'}")

    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()