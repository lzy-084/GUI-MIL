from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from baseline_common import (
    BalancedPatientBatchSampler,
    EarlyStopState,
    amp_context,
    atomic_json,
    binary_metrics,
    set_seed,
    write_csv,
)
from baseline_models import IMAGE_MODELS, MIL_MODELS, build_image_model, build_mil_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patient-level image and MIL baseline trainer")
    parser.add_argument("--model", required=True, choices=IMAGE_MODELS + MIL_MODELS)
    parser.add_argument("--manifest", type=Path, help="CSV for the five raw-image baselines")
    parser.add_argument("--feature-cache", type=Path, help="USFM per-image feature cache for MIL")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help="Root containing resnet50/, densenet121/, convnext_tiny/, vit_b16/ and mae/",
    )
    parser.add_argument("--mae-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--positive-per-batch", type=int, default=4)
    parser.add_argument("--negative-per-batch", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--attention-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        help="Persist best.pt. By default the best state is kept in memory only.",
    )
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def _find_column(fieldnames: Sequence[str], aliases: Sequence[str]) -> str:
    lower = {name.lower(): name for name in fieldnames}
    for alias in aliases:
        if alias.lower() in lower:
            return lower[alias.lower()]
    raise ValueError(f"missing one of columns {list(aliases)}; found {list(fieldnames)}")


def _parse_label(value: str, class_name: str = "") -> int:
    text = str(value).strip().lower()
    if text in {"0", "gastritis", "negative", "neg"}:
        return 0
    if text in {"1", "ulcer", "positive", "pos"}:
        return 1
    name = str(class_name).strip().lower()
    if name == "gastritis":
        return 0
    if name == "ulcer":
        return 1
    raise ValueError(f"cannot map label={value!r}, class_name={class_name!r}; expected gastritis=0/ulcer=1")


def load_manifest(path: Path) -> List[Dict[str, object]]:
    path = path.resolve()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        image_col = _find_column(fields, ("image_path", "path", "filepath", "file_path"))
        patient_col = _find_column(fields, ("patient_id", "patient", "case_id", "subject_id"))
        split_col = _find_column(fields, ("split", "subset", "partition"))
        label_col = _find_column(fields, ("label", "target", "class_id", "y"))
        class_col = next((f for f in fields if f.lower() in {"class_name", "class", "diagnosis"}), None)
        rows: List[Dict[str, object]] = []
        for raw in reader:
            image_path = Path(str(raw[image_col]))
            if not image_path.is_absolute():
                image_path = (path.parent / image_path).resolve()
            split = str(raw[split_col]).strip().lower()
            if split == "validation":
                split = "val"
            rows.append({
                "image_path": str(image_path),
                "patient_id": str(raw[patient_col]).strip(),
                "split": split,
                "label": _parse_label(raw[label_col], raw[class_col] if class_col else ""),
            })
    _validate_rows(rows, source=path)
    return rows


def _validate_rows(rows: Sequence[Dict[str, object]], source: Path) -> None:
    if not rows:
        raise ValueError(f"no samples in {source}")
    patient_info: Dict[str, tuple] = {}
    for row in rows:
        pid, pair = str(row["patient_id"]), (int(row["label"]), str(row["split"]))
        if pid in patient_info and patient_info[pid] != pair:
            raise ValueError(f"patient {pid} has inconsistent label/split")
        patient_info[pid] = pair
    missing = {"train", "val", "test"} - {str(r["split"]) for r in rows}
    if missing:
        raise ValueError(f"missing splits: {sorted(missing)}")


def group_patients(rows: Sequence[Dict[str, object]], split: str) -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, object]] = {}
    for row in rows:
        if row["split"] != split:
            continue
        pid = str(row["patient_id"])
        grouped.setdefault(pid, {"patient_id": pid, "label": int(row["label"]), "paths": []})
        grouped[pid]["paths"].append(str(row["image_path"]))
    return [grouped[k] for k in sorted(grouped)]


def image_transforms(train: bool):
    normalise = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalise,
        ])
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalise])


class PatientOneImageDataset(Dataset):
    def __init__(self, patients: Sequence[Dict[str, object]], seed: int):
        self.patients, self.seed, self.epoch = list(patients), int(seed), 0
        self.labels = [int(p["label"]) for p in self.patients]
        self.transform = image_transforms(True)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.patients)

    def __getitem__(self, index: int):
        rec = self.patients[index]
        rng = np.random.default_rng(self.seed + 1000003 * self.epoch + index)
        path = rec["paths"][int(rng.integers(len(rec["paths"])))]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(rec["label"]), str(rec["patient_id"])


class ImageEvalDataset(Dataset):
    def __init__(self, patients: Sequence[Dict[str, object]]):
        self.records = [(p, path) for p in patients for path in p["paths"]]
        self.transform = image_transforms(False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        rec, path = self.records[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(rec["label"]), str(rec["patient_id"]), str(path)


class MILPatientDataset(Dataset):
    def __init__(self, cache_root: Path, split: str):
        root = cache_root.resolve()
        required = ("features.npy", "labels.npy", "splits.npy", "patients.npy")
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"incomplete feature cache {root}; missing={missing}")
        features = np.load(root / "features.npy", mmap_mode="r")
        labels = np.load(root / "labels.npy", allow_pickle=True)
        splits = np.load(root / "splits.npy", allow_pickle=True)
        patients = np.load(root / "patients.npy", allow_pickle=True)
        if not (len(features) == len(labels) == len(splits) == len(patients)):
            raise ValueError("cache arrays have different lengths")
        groups: Dict[str, List[int]] = defaultdict(list)
        for i, value in enumerate(splits):
            sp = str(value).lower()
            if sp == "validation":
                sp = "val"
            if sp == split:
                groups[str(patients[i])].append(i)
        self.features = features
        self.items = []
        for pid in sorted(groups):
            idx = groups[pid]
            ys = {int(labels[i]) for i in idx}
            if len(ys) != 1:
                raise ValueError(f"patient {pid} has inconsistent labels")
            self.items.append((pid, ys.pop(), np.asarray(idx, dtype=np.int64)))
        if not self.items:
            raise ValueError(f"no patients in split={split}")
        self.labels = [v[1] for v in self.items]
        self.input_dim = int(features.shape[1])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        pid, label, idx = self.items[index]
        return torch.from_numpy(np.asarray(self.features[idx], dtype=np.float32)), label, pid


def mil_collate(batch):
    n_max = max(x.shape[0] for x, _, _ in batch)
    dim = batch[0][0].shape[1]
    x = torch.zeros(len(batch), n_max, dim)
    mask = torch.zeros(len(batch), n_max, dtype=torch.bool)
    labels = torch.zeros(len(batch), dtype=torch.long)
    patient_ids = []
    for i, (bag, label, pid) in enumerate(batch):
        x[i, :bag.shape[0]] = bag
        mask[i, :bag.shape[0]] = True
        labels[i] = int(label)
        patient_ids.append(pid)
    return x, mask, labels, patient_ids


def make_image_loaders(args, rows):
    patients = {split: group_patients(rows, split) for split in ("train", "val", "test")}
    train_ds = PatientOneImageDataset(patients["train"], args.seed)
    sampler = BalancedPatientBatchSampler(train_ds.labels, args.positive_per_batch, args.negative_per_batch, args.seed)
    # Workers are recreated each epoch so they receive train_ds.epoch and select new images.
    train = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    val = DataLoader(ImageEvalDataset(patients["val"]), batch_size=args.eval_batch_size, shuffle=False,
                     num_workers=args.num_workers, pin_memory=True)
    test = DataLoader(ImageEvalDataset(patients["test"]), batch_size=args.eval_batch_size, shuffle=False,
                      num_workers=args.num_workers, pin_memory=True)
    return train, val, test, train_ds, sampler


def make_mil_loaders(args):
    datasets = {split: MILPatientDataset(args.feature_cache, split) for split in ("train", "val", "test")}
    sampler = BalancedPatientBatchSampler(datasets["train"].labels, args.positive_per_batch,
                                          args.negative_per_batch, args.seed)
    common = dict(collate_fn=mil_collate, num_workers=args.num_workers, pin_memory=True)
    train = DataLoader(datasets["train"], batch_sampler=sampler, **common)
    val = DataLoader(datasets["val"], batch_size=16, shuffle=False, **common)
    test = DataLoader(datasets["test"], batch_size=16, shuffle=False, **common)
    return train, val, test, datasets["train"], sampler


def mil_loss(model_name: str, output: Dict[str, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    loss = F.cross_entropy(output["logits"], labels)
    if model_name == "dsmil":
        max_instance = output["instance_logits"].max(dim=1).values
        loss = 0.5 * loss + 0.5 * F.cross_entropy(max_instance, labels)
    elif model_name == "acmil":
        branch = output["head_logits"]
        branch_loss = torch.stack([F.cross_entropy(branch[:, i], labels) for i in range(branch.shape[1])]).mean()
        loss = 0.5 * loss + 0.5 * branch_loss
    return loss


@torch.inference_mode()
def evaluate_image(model, loader, device, amp_enabled):
    model.eval()
    logits_by_patient, labels, paths = defaultdict(list), {}, defaultdict(list)
    for images, target, patient_ids, image_paths in loader:
        with amp_context(device, amp_enabled):
            logits = model(images.to(device, non_blocking=True))
        for i, pid in enumerate(patient_ids):
            logits_by_patient[pid].append(logits[i].float().cpu())
            labels[pid] = int(target[i])
            paths[pid].append(image_paths[i])
    rows, y_true, y_pred = [], [], []
    for pid in sorted(logits_by_patient):
        logits = torch.stack(logits_by_patient[pid]).mean(dim=0)
        prob = torch.softmax(logits, dim=0)[1].item()
        pred = int(logits.argmax())
        y_true.append(labels[pid]); y_pred.append(pred)
        rows.append({"patient_id": pid, "label": labels[pid], "prediction": pred,
                     "probability_ulcer": prob, "num_images": len(paths[pid])})
    return binary_metrics(y_true, y_pred), rows


@torch.inference_mode()
def evaluate_mil(model, loader, device, amp_enabled):
    model.eval()
    rows, y_true, y_pred = [], [], []
    for x, mask, labels, patient_ids in loader:
        with amp_context(device, amp_enabled):
            output = model(x.to(device, non_blocking=True), mask.to(device, non_blocking=True))
        probs = torch.softmax(output["logits"].float(), dim=1).cpu()
        pred = probs.argmax(dim=1)
        for i, pid in enumerate(patient_ids):
            y_true.append(int(labels[i])); y_pred.append(int(pred[i]))
            rows.append({"patient_id": pid, "label": int(labels[i]), "prediction": int(pred[i]),
                         "probability_ulcer": float(probs[i, 1]), "num_images": int(mask[i].sum())})
    return binary_metrics(y_true, y_pred), rows


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    amp_enabled = not args.no_amp and device.type == "cuda"
    is_image = args.model in IMAGE_MODELS

    if is_image:
        if args.manifest is None:
            raise ValueError("image baseline requires --manifest")
        rows = load_manifest(args.manifest)
        train_loader, val_loader, test_loader, train_ds, sampler = make_image_loaders(args, rows)
        model = build_image_model(
            args.model,
            2,
            not args.no_pretrained,
            args.checkpoint_root,
            args.mae_checkpoint,
        )
        evaluate = evaluate_image
    else:
        if args.feature_cache is None:
            raise ValueError("MIL baseline requires --feature-cache")
        train_loader, val_loader, test_loader, train_ds, sampler = make_mil_loaders(args)
        model = build_mil_model(args.model, train_ds.input_dim, args.hidden_dim, args.attention_dim, 2, args.dropout)
        evaluate = evaluate_mil

    split_sizes = {"train": len(train_loader.dataset), "val": len(val_loader.dataset), "test": len(test_loader.dataset)}
    config = vars(args).copy()
    config.update({"task": "patient_binary_ulcer_vs_gastritis", "ulcer_label": 1,
                   "split_policy": "reuse cache/manifest; never resplit", "split_sizes": split_sizes})
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    atomic_json(args.output_dir / "config.json", config)
    if args.check_only:
        print(json.dumps({"status": "validated", **config}, ensure_ascii=False, indent=2))
        return

    model.to(device)
    lr = args.lr if args.lr is not None else (1e-4 if is_image else 2e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    stop = EarlyStopState()
    history = []
    best_state = None
    best_epoch = -1
    best_val_metrics = None
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        if is_image:
            train_ds.set_epoch(epoch)
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if is_image:
                images, labels, _ = batch
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with amp_context(device, amp_enabled):
                    output = {"logits": model(images)}
                    loss = F.cross_entropy(output["logits"], labels)
            else:
                x, mask, labels, _ = batch
                x, mask, labels = x.to(device, non_blocking=True), mask.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with amp_context(device, amp_enabled):
                    output = model(x, mask)
                    loss = mil_loss(args.model, output, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        val_metrics, _ = evaluate(model, val_loader, device, amp_enabled)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": optimizer.param_groups[0]["lr"],
               **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        write_csv(args.output_dir / "history.csv", history)
        if stop.update(val_metrics["bacc"], epoch):
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            if args.save_checkpoint:
                torch.save(
                    {"model": best_state, "epoch": best_epoch, "val": best_val_metrics, "config": config},
                    args.output_dir / "best.pt",
                )
        print(f"epoch={epoch:03d} loss={row['train_loss']:.5f} val_bacc={val_metrics['bacc']:.5f}", flush=True)
        if stop.bad_epochs >= args.patience:
            print(f"early stop at epoch={epoch}; best_epoch={stop.best_epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError("training ended without a valid best model state")
    model.load_state_dict(best_state)
    model.to(device)
    val_metrics, val_rows = evaluate(model, val_loader, device, amp_enabled)
    test_metrics, test_rows = evaluate(model, test_loader, device, amp_enabled)
    write_csv(args.output_dir / "val_predictions.csv", val_rows)
    write_csv(args.output_dir / "test_predictions.csv", test_rows)
    result = {
        "model": args.model,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_selection_val": best_val_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "checkpoint_saved": bool(args.save_checkpoint),
        "elapsed_sec": time.time() - started,
    }
    atomic_json(args.output_dir / "result.json", result)
    (args.output_dir / "COMPLETED").write_text("ok\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
