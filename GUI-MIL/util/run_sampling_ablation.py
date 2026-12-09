import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys


NEGATIVE_PER_BATCH = 12
POSITIVE_COUNTS = (3, 5, 6)
SEEDS = range(777, 797)


def run_ratio(train_script, common_args, out_root, positive):
    negative = NEGATIVE_PER_BATCH
    batch_size = positive + negative
    for seed in SEEDS:
        run_dir = out_root / f"pos{positive}_neg{negative}" / f"seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train.log"
        command = [
            sys.executable, "-u", str(train_script),
            *common_args,
            "--batch-size", str(batch_size),
            "--minority-per-batch", str(positive),
            "--seed", str(seed),
            "--out-root", str(run_dir),
        ]
        print(f"[start] {positive}:{negative} seed={seed}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(
                f"{positive}:{negative} seed={seed} failed "
                f"(exit {result.returncode}). See {log_path}"
            )
        print(f"[done]  {positive}:{negative} seed={seed}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-script", type=Path,
        default=Path(__file__).with_name("train_patient_graph_sampling.py"),
    )
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args()

    train_script = args.train_script.expanduser().resolve()
    if not train_script.is_file():
        parser.error(f"Training script not found: {train_script}")

    with args.base_config.expanduser().open(encoding="utf-8") as file:
        baseline = json.load(file)

    cache_root = args.cache_root
    if cache_root is None:
        cache_root = Path(baseline["cache_root"])
    cache_root = cache_root.expanduser().resolve()
    if not (cache_root / "features.npy").is_file():
        parser.error(f"features.npy not found in {cache_root}")

    common_args = [
        "--cache-root", str(cache_root),
        "--epochs", "200",
        "--device", "cuda:0",
    ]
    baseline_keys = (
        "num_workers", "hidden_dim", "out_dim", "proj_dim", "dropout", "in_dim",
        "gnn_type", "num_layers", "graph_type", "edge_weight_mode", "knn_k",
        "readout", "classifier", "loss_type", "bce_weight", "ce_weight",
        "supcon_weight", "bce_pos_weight", "lr", "weight_decay", "temperature",
    )
    for key in baseline_keys:
        value = baseline[key]
        if value is not None:
            common_args.extend(["--" + key.replace("_", "-"), str(value)])
    if baseline["amp"]:
        common_args.append("--amp")

    out_root = args.out_root.expanduser().resolve()
    with ThreadPoolExecutor(max_workers=len(POSITIVE_COUNTS)) as executor:
        jobs = [
            executor.submit(run_ratio, train_script, common_args, out_root, positive)
            for positive in POSITIVE_COUNTS
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
