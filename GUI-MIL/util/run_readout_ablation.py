from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence


READOUTS = [
    ("R01", "mean"),
    ("R02", "max"),
    ("R03", "max_l2"),
    ("R04", "attention"),
    ("R05", "gated_attention"),
]

METRICS = (
    "bacc",
    "precision_ulcer",
    "recall_ulcer",
    "specificity",
    "f1_ulcer",
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(
        description="Run five patient-graph readout ablations with fixed settings."
    )
    parser.add_argument(
        "--train-script",
        type=Path,
        default=script_dir / "run_graph_ablation.py",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=(
            repo_root
            / "data"
            / "usfm_datasets"
            / "Cls"
            / "gastric_ulcer_graph_cache"
            / "usfm"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "readout_ablation_outputs",
    )
    parser.add_argument(
        "--readouts",
        nargs="+",
        choices=[name for _, name in READOUTS],
        default=[name for _, name in READOUTS],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[777, 778, 779, 780, 781],
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--minority-per-batch", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    temporary.replace(path)


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def flatten_result(code: str, readout: str, seed: int, run_dir: Path) -> Dict:
    payload = read_json(run_dir / "best_metrics.json")
    row: Dict[str, object] = {
        "code": code,
        "readout": readout,
        "seed": seed,
        "best_epoch": payload.get("best_epoch"),
        "best_val_bacc": payload.get("best_val_bacc"),
        "run_dir": str(run_dir),
    }
    for split in ("train", "val", "test"):
        values = payload.get(f"{split}_eval", {})
        for metric in METRICS:
            row[f"{split}_{metric}"] = values.get(metric)
    return row


def finite_values(rows: Sequence[Dict], key: str) -> List[float]:
    output = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number):
            output.append(number)
    return output


def summarize(rows: Sequence[Dict]) -> List[Dict]:
    summaries = []
    for code, readout in READOUTS:
        selected = [row for row in rows if row["readout"] == readout]
        if not selected:
            continue
        summary: Dict[str, object] = {
            "code": code,
            "readout": readout,
            "num_seeds": len(selected),
            "seeds": ",".join(str(row["seed"]) for row in selected),
        }
        metric_keys = ["best_val_bacc"] + [
            f"{split}_{metric}"
            for split in ("train", "val", "test")
            for metric in METRICS
        ]
        for key in metric_keys:
            values = finite_values(selected, key)
            summary[f"{key}_mean"] = statistics.fmean(values) if values else None
            summary[f"{key}_std"] = (
                statistics.stdev(values) if len(values) >= 2 else 0.0 if values else None
            )
        summaries.append(summary)
    return summaries


def main() -> None:
    args = parse_args()
    train_script = args.train_script.expanduser().resolve()
    cache_root = args.cache_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    python = args.python.expanduser().resolve()

    if not train_script.is_file():
        raise FileNotFoundError(f"Training script not found: {train_script}")
    if not args.dry_run:
        if not python.is_file():
            raise FileNotFoundError(f"Python executable not found: {python}")
        for filename in (
            "features.npy",
            "labels.npy",
            "splits.npy",
            "patients.npy",
            "class_names.npy",
            "image_names.npy",
            "image_paths.npy",
        ):
            if not (cache_root / filename).is_file():
                raise FileNotFoundError(f"Cache file not found: {cache_root / filename}")

    selected_readouts = set(args.readouts)
    experiments = [item for item in READOUTS if item[1] in selected_readouts]
    output_root.mkdir(parents=True, exist_ok=True)
    failures = []

    for code, readout in experiments:
        for seed in args.seeds:
            run_dir = output_root / f"{code}__readout-{readout}" / f"seed_{seed}"
            completed = run_dir / "best_metrics.json"
            if args.skip_completed and completed.is_file():
                print(f"[skip] {readout} seed={seed}: {completed}", flush=True)
                continue
            command = [
                str(python),
                "-u",
                str(train_script),
                "--cache-root",
                str(cache_root),
                "--out-root",
                str(run_dir),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--minority-per-batch",
                str(args.minority_per_batch),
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
                readout,
                "--classifier",
                "mlp",
                "--loss-type",
                "supcon_ce",
                "--ce-weight",
                "10.0",
                "--supcon-weight",
                "1.0",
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
                "--no-save-checkpoints",
            ]
            if not args.no_amp:
                command.append("--amp")

            print(" ".join(command), flush=True)
            if args.dry_run:
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            try:
                with (run_dir / "train.log").open("w", encoding="utf-8") as log_file:
                    subprocess.run(
                        command,
                        check=True,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                    )
            except subprocess.CalledProcessError as error:
                failure = {
                    "code": code,
                    "readout": readout,
                    "seed": seed,
                    "returncode": error.returncode,
                    "run_dir": str(run_dir),
                }
                failures.append(failure)
                write_json(output_root / "failures.json", failures)
                if not args.continue_on_error:
                    raise

    if args.dry_run:
        return

    rows = []
    for code, readout in experiments:
        for seed in args.seeds:
            run_dir = output_root / f"{code}__readout-{readout}" / f"seed_{seed}"
            if (run_dir / "best_metrics.json").is_file():
                rows.append(flatten_result(code, readout, seed, run_dir))
    summaries = summarize(rows)
    write_csv(output_root / "summary_all_runs.csv", rows)
    write_csv(output_root / "summary_5seeds.csv", summaries)
    write_json(
        output_root / "summary_5seeds.json",
        {
            "status": "passed" if not failures else "completed_with_failures",
            "fixed_configuration": {
                "gnn_type": "graphsage",
                "num_layers": 3,
                "graph_type": "knn",
                "edge_weight_mode": "binary",
                "knn_k": 5,
                "classifier": "mlp",
                "loss_type": "supcon_ce",
                "hidden_dim": 256,
                "out_dim": 128,
                "proj_dim": 128,
                "dropout": 0.1,
                "ce_weight": 10.0,
                "supcon_weight": 1.0,
                "lr": 1e-3,
                "weight_decay": 1e-4,
                "temperature": 0.07,
            },
            "runs": rows,
            "summary": summaries,
            "failures": failures,
        },
    )
    print(f"[done] {len(rows)} completed runs; outputs: {output_root}", flush=True)


if __name__ == "__main__":
    main()