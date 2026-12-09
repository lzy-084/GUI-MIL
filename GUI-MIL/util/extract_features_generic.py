from __future__ import annotations

import argparse
import csv
import json
import random
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import timm
from timm.data import create_transform, resolve_model_data_config


MODEL_SPECS = {
    "resnet50_imagenet": {
        "timm_name": "resnet50.tv_in1k",
        "expected_dim": 2048,
        "pretraining": "supervised ImageNet-1k",
    },
    "vit_b16_imagenet": {
        "timm_name": "vit_base_patch16_224.augreg_in1k",
        "expected_dim": 768,
        "pretraining": "supervised ImageNet-1k with AugReg",
    },
    "mae_vit_b16_imagenet": {
        "timm_name": "vit_base_patch16_224.mae",
        "expected_dim": 768,
        "pretraining": "self-supervised MAE on ImageNet-1k",
    },
    "dinov2_vit_b14": {
        "timm_name": "vit_base_patch14_dinov2.lvd142m",
        "expected_dim": 768,
        "pretraining": "self-supervised DINOv2 on LVD-142M",
    },
}

REQUIRED_MANIFEST_FIELDS = {
    "image_id",
    "image_path",
    "patient_id",
    "label",
    "class_name",
    "split",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Unified timm feature extractor for ResNet-50, ViT-B/16, "
            "MAE ViT-B/16, and DINOv2 ViT-B/14."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional local timm-compatible checkpoint. If omitted, timm loads "
            "the registered pretrained weights and reuses its local cache."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--batch-candidates",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
    )
    parser.add_argument("--memory-fraction", type=float, default=0.70)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA float16 autocast; enabled by default.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return str(value)


def read_manifest(path: Path) -> List[Dict[str, str]]:
    path = path.expanduser().absolute()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_MANIFEST_FIELDS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Manifest is missing fields {sorted(missing)}; "
                f"found {reader.fieldnames}."
            )
        rows = []
        for row_index, row in enumerate(reader, start=2):
            normalized = {
                key: (row.get(key) or "").strip()
                for key in REQUIRED_MANIFEST_FIELDS
            }
            if not normalized["image_path"]:
                raise ValueError(f"Empty image_path at manifest row {row_index}.")
            image_path = Path(normalized["image_path"]).expanduser()
            if not image_path.is_absolute():
                image_path = path.parent / image_path
            image_path = image_path.absolute()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image not found at manifest row {row_index}: {image_path}"
                )
            normalized["image_path"] = str(image_path)
            rows.append(normalized)

    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


class ManifestImageDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, str]], transform):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        image_path = self.rows[index]["image_path"]
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Failed to read image: {image_path}") from exc
        return tensor


def resolve_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {requested}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def describe_pooling(model: torch.nn.Module) -> str:
    global_pool = getattr(model, "global_pool", None)
    if isinstance(global_pool, str):
        return global_pool or "none"
    if global_pool is not None:
        pool_type = getattr(global_pool, "pool_type", None)
        if pool_type:
            return f"{global_pool.__class__.__name__}:{pool_type}"
        return global_pool.__class__.__name__
    return "model-native forward head"


def build_model(
    encoder_name: str,
    checkpoint: Optional[Path],
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict, Dict]:
    spec = MODEL_SPECS[encoder_name]
    create_kwargs = {"num_classes": 0}
    if checkpoint is None:
        create_kwargs["pretrained"] = True
        weights_source = "timm_registered_pretrained"
        checkpoint_path = None
    else:
        checkpoint = checkpoint.expanduser().absolute()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        create_kwargs.update(
            {
                "pretrained": False,
                "checkpoint_path": str(checkpoint),
            }
        )
        weights_source = "local_timm_compatible_checkpoint"
        checkpoint_path = str(checkpoint)

    model = timm.create_model(spec["timm_name"], **create_kwargs)
    model.eval()
    model.requires_grad_(False)
    model.to(device)

    num_features = int(getattr(model, "num_features", -1))
    if num_features != int(spec["expected_dim"]):
        raise RuntimeError(
            f"Unexpected model.num_features={num_features}; "
            f"expected {spec['expected_dim']} for {encoder_name}."
        )

    data_config = resolve_model_data_config(model)
    weight_info = {
        "weights_source": weights_source,
        "checkpoint_path": checkpoint_path,
        "pretrained_cfg": jsonable(getattr(model, "pretrained_cfg", {})),
    }
    return model, data_config, weight_info


def make_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )


def autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def forward_embedding(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    images = images.to(device, non_blocking=device.type == "cuda")
    with torch.inference_mode(), autocast_context(device, use_amp):
        output = model(images)
    if not isinstance(output, torch.Tensor):
        raise TypeError(
            f"Expected tensor output from timm model, got {type(output).__name__}."
        )
    if output.ndim != 2:
        raise RuntimeError(f"Expected [B, d] embeddings, got shape={tuple(output.shape)}.")
    return output


def measure_candidate_batch(
    model: torch.nn.Module,
    dataset: Dataset,
    candidate: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> Dict:
    loader = make_loader(
        dataset=dataset,
        batch_size=candidate,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    images = next(iter(loader))
    actual_batch_size = int(images.shape[0])

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    started = time.perf_counter()
    output = forward_embedding(model, images, device, use_amp)
    synchronize(device)
    elapsed = time.perf_counter() - started

    record = {
        "requested_batch_size": candidate,
        "actual_batch_size": actual_batch_size,
        "feature_shape": list(output.shape),
        "elapsed_seconds": elapsed,
        "status": "passed",
    }
    if device.type == "cuda":
        record.update(
            {
                "peak_allocated_memory_mb": torch.cuda.max_memory_allocated(device)
                / (1024**2),
                "peak_reserved_memory_mb": torch.cuda.max_memory_reserved(device)
                / (1024**2),
            }
        )
    else:
        record.update(
            {
                "peak_allocated_memory_mb": None,
                "peak_reserved_memory_mb": None,
            }
        )
    del output, images, loader
    return record


def tune_batch_size(
    model: torch.nn.Module,
    dataset: Dataset,
    candidates: Sequence[int],
    memory_fraction: float,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> Tuple[int, List[Dict]]:
    if not 0 < memory_fraction <= 1:
        raise ValueError("--memory-fraction must be in (0, 1].")
    candidates = sorted(set(int(value) for value in candidates if int(value) > 0))
    candidates = [value for value in candidates if value <= len(dataset)]
    if not candidates:
        candidates = [1]

    records = []
    successful = []
    within_budget = []
    total_memory_mb = None
    if device.type == "cuda":
        total_memory_mb = torch.cuda.get_device_properties(device).total_memory / (
            1024**2
        )

    for candidate in candidates:
        try:
            record = measure_candidate_batch(
                model=model,
                dataset=dataset,
                candidate=candidate,
                num_workers=num_workers,
                device=device,
                use_amp=use_amp,
            )
            successful.append(candidate)
            if device.type != "cuda" or (
                record["peak_allocated_memory_mb"]
                <= memory_fraction * float(total_memory_mb)
            ):
                within_budget.append(candidate)
            records.append(record)
        except torch.cuda.OutOfMemoryError:
            records.append(
                {
                    "requested_batch_size": candidate,
                    "status": "cuda_oom",
                }
            )
            torch.cuda.empty_cache()
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            records.append(
                {
                    "requested_batch_size": candidate,
                    "status": "cuda_oom",
                }
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break

    if within_budget:
        recommended = max(within_budget)
    elif successful:
        recommended = min(successful)
    else:
        raise RuntimeError("No batch size candidate completed successfully.")
    return recommended, records


def previous_smoke_batch_size(output_dir: Path, encoder_name: str) -> Optional[int]:
    report_path = output_dir / "encoder_report.json"
    if not report_path.is_file():
        return None
    try:
        with report_path.open("r", encoding="utf-8") as file:
            report = json.load(file)
        if report.get("encoder_name") != encoder_name:
            return None
        value = int(report.get("recommended_batch_size"))
        return value if value > 0 else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def extract_once(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, Dict]:
    loader = make_loader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    outputs = []
    synchronize(device)
    started = time.perf_counter()
    for images in loader:
        output = forward_embedding(model, images, device, use_amp)
        outputs.append(output.float().cpu().numpy())
    synchronize(device)
    elapsed = time.perf_counter() - started

    features = np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
    metrics = {
        "elapsed_seconds": elapsed,
        "milliseconds_per_image": 1000.0 * elapsed / len(dataset),
    }
    if device.type == "cuda":
        metrics.update(
            {
                "peak_allocated_memory_mb": torch.cuda.max_memory_allocated(device)
                / (1024**2),
                "peak_reserved_memory_mb": torch.cuda.max_memory_reserved(device)
                / (1024**2),
            }
        )
    else:
        metrics.update(
            {
                "peak_allocated_memory_mb": None,
                "peak_reserved_memory_mb": None,
            }
        )
    return features, metrics


def validate_features(features: np.ndarray, expected_rows: int) -> Dict:
    if features.ndim != 2:
        raise ValueError(f"Expected 2-D features, got shape={features.shape}.")
    if features.shape[0] != expected_rows:
        raise ValueError(
            f"Feature rows={features.shape[0]} but manifest rows={expected_rows}."
        )

    nan_count = int(np.isnan(features).sum())
    inf_count = int(np.isinf(features).sum())
    norms = np.linalg.norm(features, axis=1)
    zero_norm_count = int(np.sum(norms <= 1e-12))
    if nan_count or inf_count:
        raise ValueError(f"Features contain NaN={nan_count}, Inf={inf_count}.")
    if zero_norm_count:
        raise ValueError(f"Features contain {zero_norm_count} zero-norm rows.")
    if expected_rows > 1 and np.allclose(features, features[0:1], atol=0, rtol=0):
        raise ValueError("All image embeddings are exactly identical.")

    return {
        "feature_shape": list(features.shape),
        "feature_dim": int(features.shape[1]),
        "feature_dtype": str(features.dtype),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_norm_count": zero_norm_count,
        "mean_feature_norm": float(norms.mean()),
        "std_feature_norm": float(norms.std()),
    }


def save_report(path: Path, report: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(jsonable(report), file, ensure_ascii=False, indent=2)


def run(args: argparse.Namespace) -> Dict:
    set_seed(args.seed)
    manifest_path = args.manifest.expanduser().absolute()
    output_dir = args.output_dir.expanduser().absolute()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest_path)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    model, data_config, weight_info = build_model(
        encoder_name=args.encoder,
        checkpoint=args.checkpoint,
        device=device,
    )
    transform = create_transform(**data_config, is_training=False)
    dataset = ManifestImageDataset(rows, transform)

    previous_batch = None
    batch_tuning = []
    if args.batch_size is not None:
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive.")
        batch_size = args.batch_size
        batch_source = "command_line"
    elif args.mode == "full":
        previous_batch = previous_smoke_batch_size(output_dir, args.encoder)
        if previous_batch is not None:
            batch_size = previous_batch
            batch_source = "previous_smoke_report"
        else:
            batch_size, batch_tuning = tune_batch_size(
                model=model,
                dataset=dataset,
                candidates=args.batch_candidates,
                memory_fraction=args.memory_fraction,
                num_workers=args.num_workers,
                device=device,
                use_amp=use_amp,
            )
            batch_source = "automatic_tuning"
    else:
        batch_size, batch_tuning = tune_batch_size(
            model=model,
            dataset=dataset,
            candidates=args.batch_candidates,
            memory_fraction=args.memory_fraction,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
        )
        batch_source = "automatic_tuning"

    features, extraction_metrics = extract_once(
        model=model,
        dataset=dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        device=device,
        use_amp=use_amp,
    )
    validation_metrics = validate_features(features, len(rows))

    repeat_max_abs_diff = None
    if args.mode == "smoke":
        repeated_features, _ = extract_once(
            model=model,
            dataset=dataset,
            batch_size=batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
        )
        if repeated_features.shape != features.shape:
            raise RuntimeError(
                "Repeated forward pass returned a different feature shape: "
                f"{repeated_features.shape} vs {features.shape}."
            )
        repeat_max_abs_diff = float(
            np.max(np.abs(features - repeated_features))
        )

    np.save(output_dir / "features.npy", features)
    spec = MODEL_SPECS[args.encoder]
    total_gpu_memory_mb = None
    gpu_name = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        total_gpu_memory_mb = properties.total_memory / (1024**2)
        gpu_name = properties.name

    input_size = data_config.get("input_size")
    report = {
        "status": "passed",
        "encoder_name": args.encoder,
        "timm_model_name": spec["timm_name"],
        "pretraining": spec["pretraining"],
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "manifest": str(manifest_path),
        "run_mode": args.mode,
        "num_images": len(rows),
        "device": str(device),
        "gpu_name": gpu_name,
        "total_gpu_memory_mb": total_gpu_memory_mb,
        "amp": use_amp,
        "input_size": list(input_size[-2:]) if input_size else None,
        "data_config": jsonable(data_config),
        "pooling": describe_pooling(model),
        "feature_extraction_api": "model(x) with num_classes=0",
        "recommended_batch_size": batch_size,
        "batch_size_source": batch_source,
        "memory_fraction": args.memory_fraction,
        "batch_tuning": batch_tuning,
        "num_workers": args.num_workers,
        "repeat_max_abs_diff": repeat_max_abs_diff,
        **weight_info,
        **validation_metrics,
        **extraction_metrics,
    }
    save_report(output_dir / "encoder_report.json", report)
    return report


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().absolute()
    report_path = output_dir / "encoder_report.json"
    try:
        report = run(args)
        print(json.dumps(jsonable(report), ensure_ascii=False, indent=2))
    except Exception as exc:
        failed_report = {
            "status": "failed",
            "encoder_name": args.encoder,
            "run_mode": args.mode,
            "manifest": str(args.manifest.expanduser().absolute()),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        save_report(report_path, failed_report)
        raise


if __name__ == "__main__":
    main()