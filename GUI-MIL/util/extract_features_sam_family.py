from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
import traceback
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


MODEL_SPECS = {
    "sam_vit_b": {
        "checkpoint_dir": "sam",
        "checkpoint_name": "sam_vit_b_01ec64.pth",
        "loader": "segment_anything",
        "pretraining": "SAM ViT-B trained on SA-1B",
    },
    "medsam_vit_b": {
        "checkpoint_dir": "medsam",
        "checkpoint_name": "medsam_vit_b.pth",
        "loader": "segment_anything",
        "pretraining": "MedSAM ViT-B fine-tuned on medical image segmentation",
    },
    "ultrasam_vit_b": {
        "checkpoint_dir": "ultrasam",
        "checkpoint_name": "UltraSam.pth",
        "loader": "mmpretrain_vitsam",
        "pretraining": "UltraSAM ViT-B trained on US-43d ultrasound segmentation",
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

IMAGE_SIZE = 1024
PIXEL_MEAN = (123.675, 116.28, 103.53)
PIXEL_STD = (58.395, 57.12, 57.375)
EXPECTED_FEATURE_DIM = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified frozen image-encoder extractor for SAM, MedSAM, and UltraSAM."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help=(
            "Parent directory containing sam/, medsam/, and ultrasam/. The default "
            "is <USFM_ROOT>/checkpoint, inferred from this script in USFM/util."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint override for the selected encoder.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--batch-candidates", type=int, nargs="+", default=[1, 2, 4]
    )
    parser.add_argument("--memory-fraction", type=float, default=0.70)
    parser.add_argument("--num-workers", type=int, default=2)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=True)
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
    if isinstance(value, Mapping):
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
                f"Manifest is missing fields {sorted(missing)}; found {reader.fieldnames}."
            )
        rows = []
        for row_index, row in enumerate(reader, start=2):
            normalized = {
                key: (row.get(key) or "").strip()
                for key in REQUIRED_MANIFEST_FIELDS
            }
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


def resize_longest_side(image: Image.Image, target: int) -> Image.Image:
    old_width, old_height = image.size
    scale = float(target) / max(old_height, old_width)
    new_height = int(old_height * scale + 0.5)
    new_width = int(old_width * scale + 0.5)
    return image.resize((new_width, new_height), Image.Resampling.BILINEAR)


class SamImageDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, str]]):
        self.rows = rows
        self.pixel_mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.pixel_std = torch.tensor(PIXEL_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        image_path = self.rows[index]["image_path"]
        try:
            with Image.open(image_path) as image:
                image = resize_longest_side(image.convert("RGB"), IMAGE_SIZE)
                array = np.array(image, dtype=np.float32, copy=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to read image: {image_path}") from exc

        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        tensor = (tensor - self.pixel_mean) / self.pixel_std
        height, width = tensor.shape[-2:]
        tensor = F.pad(tensor, (0, IMAGE_SIZE - width, 0, IMAGE_SIZE - height))
        if tensor.shape != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(
                f"Unexpected preprocessed shape={tuple(tensor.shape)} for {image_path}."
            )
        return tensor


class PooledImageEncoder(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.encoder(images)
        if isinstance(output, (tuple, list)):
            if len(output) != 1:
                raise RuntimeError(
                    f"Expected one backbone output, received {len(output)} outputs."
                )
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"Expected tensor backbone output, got {type(output).__name__}."
            )
        if output.ndim == 4:
            output = output.mean(dim=(-2, -1))
        elif output.ndim == 3:
            output = output.mean(dim=1)
        if output.ndim != 2:
            raise RuntimeError(
                f"Expected pooled [B, d] features, got shape={tuple(output.shape)}."
            )
        return output


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.expanduser().absolute()
    else:
        if args.checkpoint_root is None:
            checkpoint_root = Path(__file__).resolve().parent.parent / "checkpoint"
        else:
            checkpoint_root = args.checkpoint_root.expanduser().absolute()
        spec = MODEL_SPECS[args.encoder]
        checkpoint = (
            checkpoint_root / spec["checkpoint_dir"] / spec["checkpoint_name"]
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found for {args.encoder}: {checkpoint}"
        )
    return checkpoint


def extract_state_dict(payload) -> Mapping[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"UltraSAM checkpoint must contain a mapping, got {type(payload).__name__}."
        )
    for key in ("state_dict", "model", "model_state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    return payload


def candidate_backbone_keys(raw_key: str) -> List[str]:
    keys = [raw_key]
    current = raw_key
    removable = ("module.", "_orig_mod.", "model.")
    changed = True
    while changed:
        changed = False
        for prefix in removable:
            if current.startswith(prefix):
                current = current[len(prefix) :]
                keys.append(current)
                changed = True
    for key in list(keys):
        if key.startswith("backbone."):
            keys.append(key[len("backbone.") :])
        marker = ".backbone."
        if marker in key:
            keys.append(key.split(marker, 1)[1])
    return list(OrderedDict.fromkeys(keys))


def load_ultrasam_backbone(
    checkpoint: Path,
) -> Tuple[nn.Module, Dict]:
    try:
        from mmpretrain.models.backbones import ViTSAM
    except ImportError as exc:
        raise ImportError(
            "UltraSAM requires mmpretrain with ViTSAM support."
        ) from exc

    backbone = ViTSAM(
        arch="base",
        img_size=IMAGE_SIZE,
        patch_size=16,
        out_channels=EXPECTED_FEATURE_DIM,
        out_indices=-1,
        out_type="avg_featmap",
        use_abs_pos=True,
        use_rel_pos=True,
        window_size=14,
    )
    payload = torch.load(str(checkpoint), map_location="cpu")
    source_state = extract_state_dict(payload)
    target_state = backbone.state_dict()
    matched = {}
    shape_mismatches = []

    for raw_key, value in source_state.items():
        if not isinstance(raw_key, str) or not isinstance(value, torch.Tensor):
            continue
        for key in candidate_backbone_keys(raw_key):
            if key not in target_state:
                continue
            if tuple(value.shape) != tuple(target_state[key].shape):
                shape_mismatches.append(
                    {
                        "source_key": raw_key,
                        "target_key": key,
                        "source_shape": list(value.shape),
                        "target_shape": list(target_state[key].shape),
                    }
                )
                continue
            matched[key] = value
            break

    matched_numel = sum(int(value.numel()) for value in matched.values())
    target_numel = sum(int(value.numel()) for value in target_state.values())
    coverage = matched_numel / max(target_numel, 1)
    if coverage < 0.95:
        raise RuntimeError(
            "UltraSAM backbone checkpoint coverage is too low: "
            f"{coverage:.2%} ({len(matched)}/{len(target_state)} tensors). "
            "The checkpoint or UltraSAM/MMPretrain version is incompatible."
        )

    incompatible = backbone.load_state_dict(matched, strict=False)
    load_info = {
        "matched_tensor_count": len(matched),
        "target_tensor_count": len(target_state),
        "matched_parameter_fraction": coverage,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "shape_mismatch_count": len(shape_mismatches),
        "shape_mismatches": shape_mismatches[:20],
    }
    return backbone, load_info


def build_model(
    encoder_name: str, checkpoint: Path, device: torch.device
) -> Tuple[nn.Module, Dict]:
    spec = MODEL_SPECS[encoder_name]
    if spec["loader"] == "segment_anything":
        try:
            from segment_anything import sam_model_registry
        except ImportError as exc:
            raise ImportError(
                "SAM and MedSAM require the segment_anything package."
            ) from exc
        sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        model = PooledImageEncoder(sam.image_encoder)
        del sam
        load_info = {
            "checkpoint_loader": "segment_anything.sam_model_registry['vit_b']",
            "checkpoint_strict": True,
        }
    else:
        backbone, load_info = load_ultrasam_backbone(checkpoint)
        model = PooledImageEncoder(backbone)

    model.eval()
    model.requires_grad_(False)
    model.to(device)
    return model, load_info


def resolve_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {requested}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def make_loader(
    dataset: Dataset, batch_size: int, num_workers: int, pin_memory: bool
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
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    images = images.to(device, non_blocking=device.type == "cuda")
    with torch.inference_mode(), autocast_context(device, use_amp):
        output = model(images)
    if output.ndim != 2 or output.shape[1] != EXPECTED_FEATURE_DIM:
        raise RuntimeError(
            f"Expected [B, {EXPECTED_FEATURE_DIM}] embeddings, "
            f"got shape={tuple(output.shape)}."
        )
    return output


def measure_candidate_batch(
    model: nn.Module,
    dataset: Dataset,
    candidate: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> Dict:
    loader = make_loader(
        dataset, candidate, num_workers, pin_memory=device.type == "cuda"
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
        "peak_allocated_memory_mb": None,
        "peak_reserved_memory_mb": None,
    }
    if device.type == "cuda":
        record["peak_allocated_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024**2)
        record["peak_reserved_memory_mb"] = torch.cuda.max_memory_reserved(device) / (1024**2)
    del output, images, loader
    return record


def tune_batch_size(
    model: nn.Module,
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
    candidates = [value for value in candidates if value <= len(dataset)] or [1]
    records = []
    successful = []
    within_budget = []
    total_memory_mb = None
    if device.type == "cuda":
        total_memory_mb = torch.cuda.get_device_properties(device).total_memory / (1024**2)

    for candidate in candidates:
        try:
            record = measure_candidate_batch(
                model, dataset, candidate, num_workers, device, use_amp
            )
            successful.append(candidate)
            if device.type != "cuda" or record["peak_allocated_memory_mb"] <= memory_fraction * float(total_memory_mb):
                within_budget.append(candidate)
            records.append(record)
        except torch.cuda.OutOfMemoryError:
            records.append({"requested_batch_size": candidate, "status": "cuda_oom"})
            torch.cuda.empty_cache()
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            records.append({"requested_batch_size": candidate, "status": "cuda_oom"})
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break

    if within_budget:
        return max(within_budget), records
    if successful:
        return min(successful), records
    raise RuntimeError("No batch size candidate completed successfully.")


def extract_once(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, Dict]:
    loader = make_loader(
        dataset, batch_size, num_workers, pin_memory=device.type == "cuda"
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
        "peak_allocated_memory_mb": None,
        "peak_reserved_memory_mb": None,
    }
    if device.type == "cuda":
        metrics["peak_allocated_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024**2)
        metrics["peak_reserved_memory_mb"] = torch.cuda.max_memory_reserved(device) / (1024**2)
    return features, metrics


def validate_features(features: np.ndarray, expected_rows: int) -> Dict:
    if features.shape != (expected_rows, EXPECTED_FEATURE_DIM):
        raise ValueError(
            f"Expected feature shape {(expected_rows, EXPECTED_FEATURE_DIM)}, "
            f"got {features.shape}."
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
        "feature_dim": EXPECTED_FEATURE_DIM,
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
    checkpoint = resolve_checkpoint(args)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    model, load_info = build_model(args.encoder, checkpoint, device)
    dataset = SamImageDataset(rows)

    if args.batch_size is not None:
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive.")
        batch_size = args.batch_size
        batch_source = "command_line"
        batch_tuning = []
    else:
        batch_size, batch_tuning = tune_batch_size(
            model,
            dataset,
            args.batch_candidates,
            args.memory_fraction,
            args.num_workers,
            device,
            use_amp,
        )
        batch_source = "automatic_tuning"

    features, extraction_metrics = extract_once(
        model, dataset, batch_size, args.num_workers, device, use_amp
    )
    validation_metrics = validate_features(features, len(rows))
    repeat_max_abs_diff = None
    if args.mode == "smoke":
        repeated_features, _ = extract_once(
            model, dataset, batch_size, args.num_workers, device, use_amp
        )
        if repeated_features.shape != features.shape:
            raise RuntimeError(
                "Repeated forward pass returned a different feature shape."
            )
        repeat_max_abs_diff = float(np.max(np.abs(features - repeated_features)))

    np.save(output_dir / "features.npy", features)
    gpu_name = None
    total_gpu_memory_mb = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu_name = properties.name
        total_gpu_memory_mb = properties.total_memory / (1024**2)

    spec = MODEL_SPECS[args.encoder]
    report = {
        "status": "passed",
        "encoder_name": args.encoder,
        "architecture": "SAM ViT-B image encoder",
        "pretraining": spec["pretraining"],
        "torch_version": torch.__version__,
        "checkpoint_path": str(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "manifest": str(manifest_path),
        "run_mode": args.mode,
        "num_images": len(rows),
        "device": str(device),
        "gpu_name": gpu_name,
        "total_gpu_memory_mb": total_gpu_memory_mb,
        "amp": use_amp,
        "input_size": [IMAGE_SIZE, IMAGE_SIZE],
        "preprocessing": {
            "resize": "longest side to 1024 with bilinear interpolation",
            "padding": "right and bottom to 1024x1024 after normalization",
            "pixel_mean_0_255": list(PIXEL_MEAN),
            "pixel_std_0_255": list(PIXEL_STD),
        },
        "feature_extraction": "global average pooling of final 256-channel SAM image embedding",
        "recommended_batch_size": batch_size,
        "batch_size_source": batch_source,
        "memory_fraction": args.memory_fraction,
        "batch_tuning": batch_tuning,
        "num_workers": args.num_workers,
        "repeat_max_abs_diff": repeat_max_abs_diff,
        "checkpoint_load": load_info,
        **validation_metrics,
        **extraction_metrics,
    }
    save_report(output_dir / "encoder_report.json", report)
    return report


def main() -> None:
    args = parse_args()
    report_path = args.output_dir.expanduser().absolute() / "encoder_report.json"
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