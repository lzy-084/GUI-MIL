import argparse
import csv
import json
from pathlib import Path


RATIOS = ((3, 12), (5, 12), (6, 12))
SEEDS = range(777, 797)
METRICS = {
    "BAcc": "bacc",
    "Precision": "precision_ulcer",
    "Recall": "recall_ulcer",
    "Specificity": "specificity",
    "F1": "f1_ulcer",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.expanduser()
    if not root.is_dir():
        parser.error(f"结果目录不存在：{root}")

    rows = []
    errors = []

    for positive, negative in RATIOS:
        group = root / f"pos{positive}_neg{negative}"

        for seed in SEEDS:
            path = group / f"seed{seed}" / "best_metrics.json"
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
                if result["seed"] != seed:
                    raise ValueError("JSON 中的 seed 与目录名不一致")

                test = result["test_eval"]
                scores = {name: float(test[key]) for name, key in METRICS.items()}
                if any(not 0 <= value <= 1 for value in scores.values()):
                    raise ValueError("存在超出 [0, 1] 的指标")

                rows.append({
                    "ratio": f"{positive}:{negative}",
                    "seed": seed,
                    **scores,
                })
            except (OSError, ValueError, TypeError, KeyError) as error:
                errors.append(f"{path}: {error}")

    if errors:
        raise SystemExit(
            f"已读取 {len(rows)}/60 条，CSV 未写入。\n" + "\n".join(errors)
        )

    output = root / "sampling_per_seed.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["ratio", "seed", *METRICS])
        writer.writeheader()
        writer.writerows(rows)

    print(f"已写入 {len(rows)} 条数据：{output}")


if __name__ == "__main__":
    main()