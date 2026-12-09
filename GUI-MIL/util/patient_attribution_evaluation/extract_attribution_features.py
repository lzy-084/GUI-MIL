#!/usr/bin/env python3
"""Extract each original once; expand into audited seed x bag-size feature caches."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader


class SimpleLogger:
    def info(self, msg):
        print(msg)

    def warning(self, msg):
        print(msg)

    def error(self, msg):
        print(msg)


def compose_cfg(
    configs_dir: Path,
    model_cfg_name: str,
    ckpt: str,
    img_size: int,
    interpolation: str,
):
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    with initialize_config_dir(
        version_base="1.2",
        config_dir=str(configs_dir),
    ):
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
    from torchvision import transforms

    interp_map = {
        "nearest": transforms.InterpolationMode.NEAREST,
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
        "lanczos": transforms.InterpolationMode.LANCZOS,
    }
    interp = interp_map.get(
        str(interpolation).lower(),
        transforms.InterpolationMode.BICUBIC,
    )

    return transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size),
                interpolation=interp,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pixel_hash(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.load()
        return hashlib.sha256(
            f"{im.width},{im.height}:RGB:".encode() + im.tobytes()
        ).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class SourceImages(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.rows[i]["source_path"]) as im:
            image = im.convert("RGB")
        return self.transform(image)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--usfm-repo-root", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--model-cfg", default="Cls/vit")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--interpolation", default="bicubic")
    p.add_argument("--amp", action="store_true")
    a = p.parse_args()

    if a.batch_size < 1 or a.num_workers < 0:
        p.error("Invalid batch size/workers")

    root = a.work_root.expanduser().resolve()
    repo = a.usfm_repo_root.expanduser().resolve()
    ckpt = a.ckpt.expanduser().resolve()

    summary = json.loads(
        (root / "construction_summary.json").read_text(
            encoding="utf-8"
        )
    )

    # Read bag sizes from the construction summary instead of
    # requiring the fixed list [2, 4, 6, 8].
    bag_sizes = summary.get("bag_sizes")
    if (
        not isinstance(bag_sizes, list)
        or not bag_sizes
        or any(type(n) is not int or n < 2 for n in bag_sizes)
        or len(set(bag_sizes)) != len(bag_sizes)
    ):
        raise ValueError(
            "bag_sizes must contain distinct integers >= 2"
        )
    bag_sizes = sorted(bag_sizes)

    if summary.get("model_training_involved") is not False:
        raise ValueError("Invalid construction summary")

    source = read_csv(root / "source_inventory.csv")
    lookup = {
        r["source_path"]: i
        for i, r in enumerate(source)
    }

    if not source or len(lookup) != len(source):
        raise ValueError("Invalid source inventory")

    for r in source:
        if pixel_hash(r["source_path"]) != r["pixel_sha256"]:
            raise ValueError(
                "Source image changed: " + r["source_path"]
            )

    for seed in summary["seeds"]:
        for n in bag_sizes:
            target = root / f"seed_{seed}" / "features" / f"N{n}"
            if target.exists():
                raise FileExistsError(target)

    cache = root / "source_features"
    if cache.exists():
        raise FileExistsError(
            f"Use a fresh work directory: {cache}"
        )

    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    sys.path.insert(0, str(repo))
    from usdsgen.models.build import build_model

    cfg = compose_cfg(
        repo / "configs",
        a.model_cfg,
        str(ckpt),
        a.img_size,
        a.interpolation,
    )

    torch.manual_seed(0)
    model = (
        build_model(cfg, SimpleLogger())
        .to(device)
        .eval()
        .requires_grad_(False)
    )

    loader = DataLoader(
        SourceImages(
            source,
            build_transform(a.img_size, a.interpolation),
        ),
        batch_size=a.batch_size,
        shuffle=False,
        num_workers=a.num_workers,
        pin_memory=device.type == "cuda",
    )

    values = []
    with torch.inference_mode():
        for i, images in enumerate(loader, 1):
            context = (
                torch.autocast("cuda", dtype=torch.float16)
                if a.amp and device.type == "cuda"
                else nullcontext()
            )
            with context:
                features = model.forward_features(
                    images.to(device, non_blocking=True)
                )

            if (
                not torch.is_tensor(features)
                or features.ndim != 2
                or not torch.isfinite(features).all()
            ):
                raise ValueError(
                    "USFM must return finite [images, feature_dim]"
                )

            values.append(features.float().cpu().numpy())

            if i % 10 == 0 or i == len(loader):
                print(
                    f"Extract sources: {i}/{len(loader)} batches",
                    flush=True,
                )

    features = np.concatenate(values).astype(np.float32)
    if len(features) != len(source):
        raise ValueError("Feature row mismatch")

    cache.mkdir()
    np.save(cache / "features.npy", features, allow_pickle=False)
    write_csv(cache / "manifest.csv", source)

    write_json(
        cache / "provenance.json",
        dict(
            status="passed",
            usfm_checkpoint=str(ckpt),
            usfm_checkpoint_sha256=sha(ckpt),
            usfm_repo=str(repo),
            model_cfg=a.model_cfg,
            img_size=a.img_size,
            interpolation=a.interpolation,
            amp=a.amp,
            source_manifest_sha256=sha(
                root / "source_inventory.csv"
            ),
            features_sha256=sha(cache / "features.npy"),
            num_unique_sources=len(source),
            feature_dim=features.shape[1],
            script_sha256=sha(__file__),
        ),
    )

    for seed in summary["seeds"]:
        for n in bag_sizes:
            cohort = root / f"seed_{seed}" / "cohorts" / f"N{n}"
            manifest = cohort / "patient_manifest.csv"
            rows = read_csv(manifest)
            audit = json.loads(
                (cohort / "audit.json").read_text(
                    encoding="utf-8"
                )
            )

            if sha(manifest) != audit["manifest_sha256"]:
                raise ValueError("Construction manifest changed")

            indices = []
            for r in rows:
                index = lookup[r["source_path"]]
                if (
                    source[index]["pixel_sha256"]
                    != r["pixel_sha256"]
                ):
                    raise ValueError("Source identity mismatch")
                indices.append(index)

            arrays = dict(
                features=features[indices],
                labels=np.array(
                    [int(r["label"]) for r in rows],
                    dtype=np.int64,
                ),
            )

            strings = {
                "patients": "patient_id",
                "class_names": "class_name",
                "image_paths": "image_path",
                "source_paths": "source_path",
                "instance_types": "instance_type",
                "splits": "split",
                "base_case_ids": "base_case_id",
                "cohorts": "cohort",
            }
            for name, key in strings.items():
                arrays[name] = np.array(
                    [r[key] for r in rows],
                    dtype=str,
                )

            arrays["image_names"] = np.array(
                [Path(r["image_path"]).name for r in rows],
                dtype=str,
            )
            arrays["image_ids"] = np.array(
                [r["pixel_sha256"] for r in rows],
                dtype=str,
            )

            integer_fields = [
                ("instance_labels", "instance_label"),
                ("image_indices", "image_index"),
                ("bag_sizes", "bag_size"),
                ("ulcer_counts", "ulcer_count"),
                ("gastritis_counts", "gastritis_count"),
                ("construction_seeds", "construction_seed"),
            ]
            for name, key in integer_fields:
                arrays[name] = np.array(
                    [int(r[key]) for r in rows],
                    dtype=np.int64,
                )

            target = root / f"seed_{seed}" / "features" / f"N{n}"
            target.mkdir(parents=True)
            write_csv(target / "manifest.csv", rows)

            for name, array in arrays.items():
                np.save(
                    target / (name + ".npy"),
                    array,
                    allow_pickle=False,
                )

            write_json(
                target / "COMPLETED.json",
                dict(
                    status="passed",
                    source_manifest=str(manifest),
                    source_manifest_sha256=sha(manifest),
                    source_features_provenance_sha256=sha(
                        cache / "provenance.json"
                    ),
                    arrays_sha256={
                        name + ".npy": sha(target / (name + ".npy"))
                        for name in arrays
                    },
                ),
            )

            print(
                f"seed={seed} N={n}: {len(rows)} cache rows",
                flush=True,
            )

    print("All attribution feature caches completed", flush=True)


if __name__ == "__main__":
    main()
