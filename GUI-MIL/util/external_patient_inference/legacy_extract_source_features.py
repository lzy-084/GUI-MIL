import csv
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from omegaconf import open_dict
from hydra import compose, initialize_config_dir

from usdsgen.models.build import build_model


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EXTRA_MANIFEST_FIELDS = [
    "base_case_id",
    "bag_size",
    "ulcer_count",
    "gastritis_count",
    "image_index",
    "instance_type",
    "instance_label",
    "source_path",
    "construction_seed",
    "cohort",
]


class SimpleLogger:
    def info(self, msg):
        print(msg)

    def warning(self, msg):
        print(msg)

    def error(self, msg):
        print(msg)


def compose_cfg(configs_dir: Path, model_cfg_name: str, ckpt: str, img_size: int, interpolation: str):
    with initialize_config_dir(version_base="1.2", config_dir=str(configs_dir)):
        cfg = compose(
            config_name="train",
            overrides=[
                "mode=test",
                "+task=Cls",
                f"+model={model_cfg_name}",
                "+data.num_classes=0",
                f"+data.img_size={img_size}",
                f"+data.interpolation={interpolation}",
            ],
        )

    with open_dict(cfg):
        cfg.mode = "test"
        cfg.model.model_cfg.num_classes = 0
        cfg.model.model_cfg.pretrained = ckpt
        if "backbone" in cfg.model.model_cfg:
            cfg.model.model_cfg.backbone.pretrained = ckpt

    return cfg


def build_transform(img_size: int, interpolation: str = "bicubic"):
    interp_map = {
        "nearest": transforms.InterpolationMode.NEAREST,
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
        "lanczos": transforms.InterpolationMode.LANCZOS,
    }
    interp = interp_map.get(str(interpolation).lower(), transforms.InterpolationMode.BICUBIC)

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=interp),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def _optional_int(row: Dict[str, str], name: str, default: int = -1) -> int:
    value = str(row.get(name, "")).strip()
    return int(value) if value else default


def read_images_csv(images_csv: Path, use_splits: Optional[List[str]] = None) -> List[Dict]:
    items: List[Dict] = []

    with open(images_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"image_path", "class_name", "label", "patient_id", "split"}
        fields = set(reader.fieldnames or [])
        missing = required - fields
        if missing:
            raise ValueError(f"images.csv missing required fields: {missing}")

        for row in reader:
            split = row["split"].strip()
            if use_splits is not None and split not in use_splits:
                continue

            image_path = Path(row["image_path"]).expanduser().resolve()
            if not image_path.exists():
                raise FileNotFoundError(f"image not found: {image_path}")
            if image_path.suffix.lower() not in IMG_EXTS:
                continue

            patient_id = row["patient_id"].strip()
            instance_type = str(row.get("instance_type", "")).strip().lower()
            if str(row.get("instance_label", "")).strip():
                instance_label = int(row["instance_label"])
            elif instance_type in {"ulcer", "gastritis"}:
                instance_label = int(instance_type == "ulcer")
            else:
                instance_label = -1
            items.append(
                {
                    "index": len(items),
                    "split": split,
                    "class_name": row["class_name"].strip(),
                    # labels.npy remains the patient/bag label.
                    "label": int(row["label"]),
                    "patient_id": patient_id,
                    "image_name": image_path.name,
                    "image_path": str(image_path),
                    "base_case_id": str(
                        row.get("base_case_id", patient_id)
                    ).strip() or patient_id,
                    "bag_size": _optional_int(row, "bag_size"),
                    "ulcer_count": _optional_int(row, "ulcer_count"),
                    "gastritis_count": _optional_int(row, "gastritis_count"),
                    "image_index": _optional_int(row, "image_index"),
                    "instance_type": instance_type,
                    "instance_label": instance_label,
                    "source_path": str(row.get("source_path", image_path)).strip(),
                    "construction_seed": _optional_int(row, "construction_seed"),
                    "cohort": str(row.get("cohort", "")).strip(),
                }
            )

    if len(items) == 0:
        raise RuntimeError(f"no valid images found in csv: {images_csv}")

    return items


class GraphImageDataset(Dataset):
    def __init__(self, items: List[Dict], transform=None):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rec = self.items[idx]
        img = Image.open(rec["image_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return {
            "image": img,
            "index": rec["index"],
            "label": rec["label"],
        }


def collate_fn(batch):
    images = torch.stack([x["image"] for x in batch], dim=0)
    indices = torch.tensor([x["index"] for x in batch], dtype=torch.long)
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
    return images, indices, labels


def summarize_items(items: List[Dict]):
    print("\n===== scanned images.csv =====")
    for split in sorted(set(str(x["split"]) for x in items)):
        sub = [x for x in items if x["split"] == split]
        if len(sub) == 0:
            continue

        n_total = len(sub)
        n_pat = len(set(x["patient_id"] for x in sub))
        n_gas_img = sum(x["label"] == 0 for x in sub)
        n_ulc_img = sum(x["label"] == 1 for x in sub)
        n_gas_pat = len(set(x["patient_id"] for x in sub if x["label"] == 0))
        n_ulc_pat = len(set(x["patient_id"] for x in sub if x["label"] == 1))

        print(
            f"{split}: "
            f"images={n_total}, patients={n_pat}, "
            f"gastritis_patients={n_gas_pat}, gastritis_images={n_gas_img}, "
            f"ulcer_patients={n_ulc_pat}, ulcer_images={n_ulc_img}"
        )


def save_manifest(items: List[Dict], out_csv: Path):
    fieldnames = [
        "index", "split", "class_name", "label", "patient_id",
        "image_name", "image_path", *EXTRA_MANIFEST_FIELDS,
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for x in items:
            writer.writerow({k: x[k] for k in fieldnames})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--images-csv",
        type=str,
        default="data/usfm_datasets/Cls/gastric_ulcer_graph_split/images.csv",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="data/usfm_datasets/Cls/gastric_ulcer_graph_cache/usfm",
    )
    parser.add_argument(
        "--usfm-repo-root",
        type=str,
        default=None,
        help="USFM repository root containing configs/; defaults to this script's parent project",
    )
    parser.add_argument(
        "--model-cfg",
        type=str,
        default="Cls/vit",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="./assets/FMweight/USFM_latest.pth",
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--interpolation", type=str, default="bicubic")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--use-splits",
        type=str,
        default="external_test",
        help="逗号分隔；构造患者默认使用 external_test",
    )
    args = parser.parse_args()

    repo_root = (
        Path(args.usfm_repo_root).expanduser().resolve()
        if args.usfm_repo_root is not None
        else Path(__file__).resolve().parents[1]
    )
    configs_dir = repo_root / "configs"

    images_csv = (repo_root / args.images_csv).resolve() if not Path(args.images_csv).is_absolute() else Path(args.images_csv).resolve()
    out_root = (repo_root / args.out_root).resolve() if not Path(args.out_root).is_absolute() else Path(args.out_root).resolve()
    ckpt_path = (repo_root / args.ckpt).resolve() if not Path(args.ckpt).is_absolute() else Path(args.ckpt).resolve()

    out_root.mkdir(parents=True, exist_ok=True)

    use_splits = [x.strip() for x in args.use_splits.split(",") if x.strip()]

    # 1) 组合最小配置
    cfg = compose_cfg(
        configs_dir=configs_dir,
        model_cfg_name=args.model_cfg,
        ckpt=str(ckpt_path),
        img_size=int(args.img_size),
        interpolation=str(args.interpolation),
    )

    # 2) 读取 images.csv
    items = read_images_csv(images_csv, use_splits=use_splits)
    summarize_items(items)
    save_manifest(items, out_root / "manifest.csv")

    patient_labels: Dict[str, set] = {}
    for item in items:
        patient_labels.setdefault(item["patient_id"], set()).add(item["label"])
    inconsistent = [pid for pid, values in patient_labels.items() if len(values) != 1]
    if inconsistent:
        raise ValueError(f"patients with inconsistent bag labels: {inconsistent[:5]}")

    with open(out_root / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"gastritis": 0, "ulcer": 1}, f, ensure_ascii=False, indent=2)

    # 3) 构建模型
    logger = SimpleLogger()
    model = build_model(cfg, logger)
    model = model.to(args.device)
    model.eval()

    if not hasattr(model, "forward_features"):
        raise AttributeError("built model has no method 'forward_features'")

    # 4) 预处理
    transform = build_transform(img_size=int(args.img_size), interpolation=str(args.interpolation))

    ds = GraphImageDataset(items, transform=transform)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )

    # 5) 离线提取特征
    all_feats = []
    all_indices = []
    all_labels = []

    use_amp = args.amp and ("cuda" in args.device) and torch.cuda.is_available()

    with torch.no_grad():
        for step, (images, indices, labels) in enumerate(dl, start=1):
            images = images.to(args.device, non_blocking=True)

            if use_amp:
                with torch.cuda.amp.autocast():
                    feats = model.forward_features(images)
            else:
                feats = model.forward_features(images)

            if not isinstance(feats, torch.Tensor):
                raise TypeError("model.forward_features(images) must return torch.Tensor")
            if feats.ndim != 2:
                raise ValueError(f"feature tensor must be [B, D], got shape={tuple(feats.shape)}")

            all_feats.append(feats.detach().float().cpu().numpy())
            all_indices.append(indices.numpy())
            all_labels.append(labels.numpy())

            if step % 20 == 0 or step == len(dl):
                print(f"[extract] step={step}/{len(dl)}")

    features = np.concatenate(all_feats, axis=0)
    indices = np.concatenate(all_indices, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    # 6) 恢复到 manifest 顺序
    order = np.argsort(indices)
    features = features[order]
    labels = labels[order]

    splits = np.array([x["split"] for x in items], dtype=object)
    patients = np.array([x["patient_id"] for x in items], dtype=object)
    class_names = np.array([x["class_name"] for x in items], dtype=object)
    image_names = np.array([x["image_name"] for x in items], dtype=object)
    image_paths = np.array([x["image_path"] for x in items], dtype=object)
    instance_labels = np.array([x["instance_label"] for x in items], dtype=np.int64)
    instance_types = np.array([x["instance_type"] for x in items], dtype=object)
    source_paths = np.array([x["source_path"] for x in items], dtype=object)
    bag_sizes = np.array([x["bag_size"] for x in items], dtype=np.int64)
    ulcer_counts = np.array([x["ulcer_count"] for x in items], dtype=np.int64)
    gastritis_counts = np.array([x["gastritis_count"] for x in items], dtype=np.int64)
    image_indices = np.array([x["image_index"] for x in items], dtype=np.int64)
    base_case_ids = np.array([x["base_case_id"] for x in items], dtype=object)
    construction_seeds = np.array(
        [x["construction_seed"] for x in items], dtype=np.int64
    )
    cohorts = np.array([x["cohort"] for x in items], dtype=object)

    np.save(out_root / "features.npy", features.astype(np.float32))
    np.save(out_root / "labels.npy", labels.astype(np.int64))
    np.save(out_root / "splits.npy", splits)
    np.save(out_root / "patients.npy", patients)
    np.save(out_root / "class_names.npy", class_names)
    np.save(out_root / "image_names.npy", image_names)
    np.save(out_root / "image_paths.npy", image_paths)
    # Optional explanation truth; old training code safely ignores these files.
    np.save(out_root / "instance_labels.npy", instance_labels)
    np.save(out_root / "instance_types.npy", instance_types)
    np.save(out_root / "source_paths.npy", source_paths)
    np.save(out_root / "bag_sizes.npy", bag_sizes)
    np.save(out_root / "ulcer_counts.npy", ulcer_counts)
    np.save(out_root / "gastritis_counts.npy", gastritis_counts)
    np.save(out_root / "image_indices.npy", image_indices)
    np.save(out_root / "base_case_ids.npy", base_case_ids)
    np.save(out_root / "construction_seeds.npy", construction_seeds)
    np.save(out_root / "cohorts.npy", cohorts)

    meta = {
        "num_images": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
        "repo_root": str(repo_root),
        "configs_dir": str(configs_dir),
        "model_cfg": args.model_cfg,
        "images_csv": str(images_csv),
        "ckpt": str(ckpt_path),
        "img_size": int(args.img_size),
        "interpolation": str(args.interpolation),
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "device": str(args.device),
        "use_amp": bool(use_amp),
        "use_splits": use_splits,
        "patient_label_file": "labels.npy",
        "instance_truth_file": "instance_labels.npy",
        "instance_truth_available": bool(np.all(instance_labels >= 0)),
    }
    with open(out_root / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n===== saved =====")
    print(f"manifest:    {out_root / 'manifest.csv'}")
    print(f"features:    {out_root / 'features.npy'}")
    print(f"labels:      {out_root / 'labels.npy'}")
    print(f"splits:      {out_root / 'splits.npy'}")
    print(f"patients:    {out_root / 'patients.npy'}")
    print(f"class_names: {out_root / 'class_names.npy'}")
    print(f"image_names: {out_root / 'image_names.npy'}")
    print(f"image_paths: {out_root / 'image_paths.npy'}")
    print(f"instance_labels: {out_root / 'instance_labels.npy'}")
    print(f"base_case_ids:  {out_root / 'base_case_ids.npy'}")
    print(f"meta:        {out_root / 'meta.json'}")
    print(f"feature shape = {features.shape}")


if __name__ == "__main__":
    main()
