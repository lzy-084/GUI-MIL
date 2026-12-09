from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

IMAGE_MODELS = ("resnet50", "densenet121", "convnext_tiny", "mae_vit_b16", "vit_b16")
MIL_MODELS = ("abmil", "gated_abmil", "acmil", "dsmil", "mad_mil")
ALL_MODELS = IMAGE_MODELS + MIL_MODELS


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def aggregate_seed_results(output_root: Path, models, seeds, run_name: str):
    metrics = ("bacc", "precision", "recall", "specificity", "f1")
    rows = []
    for model in models:
        records = []
        for seed in seeds:
            path = output_root / model / f"seed_{seed}" / "result.json"
            if path.exists():
                records.append(json.loads(path.read_text(encoding="utf-8")))
        row = {"model": model, "completed_seeds": len(records)}
        for metric in metrics:
            vals = [float(r["test"][metric]) for r in records]
            row[f"{metric}_mean"] = statistics.fmean(vals) if vals else ""
            row[f"{metric}_std"] = statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else "")
        rows.append(row)
    summary_stem = f"{run_name}_summary_5seeds"
    with (output_root / f"{summary_stem}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    atomic_json(output_root / f"{summary_stem}.json", rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 10 patient-classification baselines over five seeds")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--run-name",
        default="baseline",
        help="Prefix for run-plan, failure and summary files in a shared output root.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help="Local root containing one subdirectory per image-model checkpoint.",
    )
    parser.add_argument("--mae-checkpoint", type=Path)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        required=True,
        help="Models to run. Required to prevent accidentally launching all image and MIL baselines together.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[777, 778, 779, 780, 781])
    parser.add_argument("--env-name", default="env_generic")
    parser.add_argument("--conda", default="conda")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Persist best.pt for each run. Disabled by default.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_under(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    util_dir = project_root / "util" if (project_root / "util").is_dir() else project_root
    train_script = util_dir / "train_patient_baseline.py"
    if not train_script.is_file():
        raise FileNotFoundError(f"trainer not found: {train_script}")
    manifest = resolve_under(project_root, args.manifest)
    feature_cache = resolve_under(project_root, args.feature_cache) if args.feature_cache else None
    output_root = resolve_under(project_root, args.output_root)
    checkpoint_root = resolve_under(project_root, args.checkpoint_root) if args.checkpoint_root else None
    mae_checkpoint = resolve_under(project_root, args.mae_checkpoint) if args.mae_checkpoint else None
    output_root.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name.strip()
    if not run_name or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in run_name):
        raise ValueError("--run-name may contain only letters, digits, underscores and hyphens")
    if any(model in MIL_MODELS for model in args.models) and feature_cache is None:
        raise ValueError("--feature-cache is required when MIL models are selected")
    plan = {"run_name": run_name, "models": args.models, "seeds": args.seeds, "manifest": str(manifest),
            "feature_cache": str(feature_cache) if feature_cache else None, "output_root": str(output_root),
            "checkpoint_root": str(checkpoint_root) if checkpoint_root else None,
            "mae_checkpoint": str(mae_checkpoint) if mae_checkpoint else None, "env_name": args.env_name,
            "save_checkpoints": bool(args.save_checkpoints)}
    atomic_json(output_root / f"{run_name}_run_plan.json", plan)
    failures = []
    total = len(args.models) * len(args.seeds)
    run_index = 0
    for model in args.models:
        for seed in args.seeds:
            run_index += 1
            run_dir = output_root / model / f"seed_{seed}"
            completed = run_dir / "COMPLETED"
            if completed.exists() and not args.force:
                print(f"[{run_index}/{total}] {model} seed={seed}: skipped (completed)", flush=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            command = [args.conda, "run", "--no-capture-output", "-n", args.env_name,
                       "python", str(train_script), "--model", model, "--output-dir", str(run_dir),
                       "--device", args.device, "--seed", str(seed), "--epochs", str(args.epochs),
                       "--patience", str(args.patience), "--num-workers", str(args.num_workers)]
            if model in IMAGE_MODELS:
                command += ["--manifest", str(manifest)]
                if checkpoint_root is not None:
                    command += ["--checkpoint-root", str(checkpoint_root)]
                if model == "mae_vit_b16" and mae_checkpoint is not None:
                    command += ["--mae-checkpoint", str(mae_checkpoint)]
            else:
                command += ["--feature-cache", str(feature_cache)]
            if args.no_amp:
                command.append("--no-amp")
            if args.no_pretrained:
                command.append("--no-pretrained")
            if args.save_checkpoints:
                command.append("--save-checkpoint")
            print(f"[{run_index}/{total}] {model} seed={seed}\n{shlex.join(command)}", flush=True)
            if args.dry_run:
                continue
            started = time.time()
            log_path = run_dir / "train.log"
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.run(command, cwd=util_dir, stdout=log, stderr=subprocess.STDOUT,
                                      text=True, env=os.environ.copy())
            elapsed = time.time() - started
            if proc.returncode:
                failures.append({"model": model, "seed": seed, "returncode": proc.returncode,
                                 "log": str(log_path), "elapsed_sec": elapsed})
                print(f"status=failed returncode={proc.returncode} log={log_path}", flush=True)
                if args.stop_on_error:
                    break
            else:
                print(f"status=passed elapsed={elapsed:.1f}s", flush=True)
            aggregate_seed_results(output_root, args.models, args.seeds, run_name)
        if failures and args.stop_on_error:
            break
    aggregate_seed_results(output_root, args.models, args.seeds, run_name)
    atomic_json(output_root / f"{run_name}_failures.json", failures)
    summary_path = output_root / f"{run_name}_summary_5seeds.csv"
    print(f"finished: total={total}, failed={len(failures)}; summary={summary_path}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
