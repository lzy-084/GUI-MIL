from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
import traceback
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


ENCODER_NAME = "openus_vmamba_s"
EXPECTED_DIM = 768
INPUT_SIZE = 224
RESIZE_SIZE = 256
DEFAULT_CHECKPOINT_NAMES = (
    "openus_cpt0150.pth",
    "openus_s.pth",
    "openus_vmamba_s.pth",
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
REQUIRED_MANIFEST_FIELDS = {
    "image_id",
    "image_path",
    "patient_id",
    "label",
    "class_name",
    "split",
}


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
    def __init__(self, rows: Sequence[Dict[str, str]], transform) -> None:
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
    if not isinstance(output, torch.Tensor):
        raise TypeError(
            f"Expected tensor output from OpenUS model, got {type(output).__name__}."
        )
    if output.ndim != 2:
        raise RuntimeError(f"Expected [B, d] embeddings, got {tuple(output.shape)}.")
    return output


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
        persistent_workers=False,
    )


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
        record.update(
            {
                "peak_allocated_memory_mb": torch.cuda.max_memory_allocated(device)
                / (1024**2),
                "peak_reserved_memory_mb": torch.cuda.max_memory_reserved(device)
                / (1024**2),
            }
        )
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
        total_memory_mb = torch.cuda.get_device_properties(device).total_memory / (
            1024**2
        )

    for candidate in candidates:
        try:
            record = measure_candidate_batch(
                model, dataset, candidate, num_workers, device, use_amp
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
                {"requested_batch_size": candidate, "status": "cuda_oom"}
            )
            torch.cuda.empty_cache()
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            records.append(
                {"requested_batch_size": candidate, "status": "cuda_oom"}
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break

    if within_budget:
        return max(within_budget), records
    if successful:
        return min(successful), records
    raise RuntimeError("No batch size candidate completed successfully.")


def previous_smoke_batch_size(output_dir: Path, encoder_name: str) -> Optional[int]:
    report_path = output_dir.expanduser().absolute() / "encoder_report.json"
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
        metrics.update(
            {
                "peak_allocated_memory_mb": torch.cuda.max_memory_allocated(device)
                / (1024**2),
                "peak_reserved_memory_mb": torch.cuda.max_memory_reserved(device)
                / (1024**2),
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


class OpenUSImageEncoder(nn.Module):
    """Return the official OpenUS VMamba-S global image representation."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.backbone(images)
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                "OpenUS backbone must return a tensor when seg_head=False; "
                f"got {type(output).__name__}."
            )
        if output.ndim != 3:
            raise RuntimeError(
                "Expected OpenUS token output [B, 1+L, 768], "
                f"got shape={tuple(output.shape)}."
            )
        if int(output.shape[-1]) != EXPECTED_DIM:
            raise RuntimeError(
                f"Expected OpenUS token dimension {EXPECTED_DIM}, "
                f"got shape={tuple(output.shape)}."
            )
        if int(output.shape[1]) < 2:
            raise RuntimeError(
                "OpenUS output does not contain the global token and region tokens: "
                f"shape={tuple(output.shape)}."
            )
        # In the official Backbone_DINOv2_VSSM_2 forward method, token 0 is
        # global average pooling over the final-stage VMamba region tokens.
        return output[:, 0, :]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen OpenUS-S VMamba image feature extractor."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=[ENCODER_NAME], required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--openus-root",
        type=Path,
        default=None,
        help="Root of the official XZheng0427/OpenUS source tree.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--batch-candidates", type=int, nargs="+", default=[1, 2, 4, 8, 16]
    )
    parser.add_argument("--memory-fraction", type=float, default=0.70)
    # OpenUS lazily compiles Triton CUDA kernels on the first forward pass.
    # Forking DataLoader workers after CUDA initialization can make a worker
    # inherit an unsafe CUDA context and terminate with SIGSEGV.
    parser.add_argument("--num-workers", type=int, default=0)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=True)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_openus_root(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        root = explicit.expanduser().absolute()
        candidates = [root]
    else:
        base = project_root()
        candidates = [
            base / "OpenUS",
            base / "third_party" / "OpenUS",
            base / "external" / "OpenUS",
            base / "OpenUS-main",
            base / "third_party" / "OpenUS-main",
        ]

    for root in candidates:
        required = root / "vmamba_models" / "dino_vmamba.py"
        if required.is_file():
            return root
    raise FileNotFoundError(
        "Official OpenUS source tree not found. Expected vmamba_models/"
        "dino_vmamba.py under one of: "
        + ", ".join(str(path) for path in candidates)
    )


def resolve_checkpoint(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        checkpoint = explicit.expanduser().absolute()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    root = project_root() / "checkpoint" / "openus"
    for name in DEFAULT_CHECKPOINT_NAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "OpenUS checkpoint not found. Expected one of: "
        + ", ".join(str(root / name) for name in DEFAULT_CHECKPOINT_NAMES)
    )


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_file(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def contains_tensors(mapping: Mapping) -> bool:
    return any(isinstance(value, torch.Tensor) for value in mapping.values())


def extract_tensor_mapping(payload) -> Tuple[Mapping[str, torch.Tensor], str]:
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Checkpoint must contain a mapping, got {type(payload).__name__}."
        )

    # OpenUS pretraining checkpoints store the frozen evaluation backbone in
    # the teacher branch. Do not silently prefer the student branch.
    teacher = payload.get("teacher")
    if isinstance(teacher, Mapping) and contains_tensors(teacher):
        return teacher, "teacher"

    for key in ("state_dict", "model", "backbone", "encoder"):
        value = payload.get(key)
        if isinstance(value, Mapping) and contains_tensors(value):
            return value, key
    if contains_tensors(payload):
        return payload, "checkpoint_root"
    raise ValueError("No tensor state_dict was found in the OpenUS checkpoint.")


def normalize_checkpoint_key(raw_key: str) -> str:
    key = raw_key
    # Distributed and wrapper prefixes can occur more than once.
    wrapper_prefixes = ("module.", "teacher.", "model.")
    changed = True
    while changed:
        changed = False
        for prefix in wrapper_prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True

    if key.startswith("backbone."):
        key = key[len("backbone.") :]
    return key


def is_encoder_state_key(key: str) -> bool:
    # Reconstruction decoders are not used by the frozen image encoder.
    return not key.startswith(("decoder.", "decoder2."))


def load_openus_weights(backbone: nn.Module, checkpoint: Path) -> Dict[str, object]:
    payload = load_checkpoint_file(checkpoint)
    raw_state, state_source = extract_tensor_mapping(payload)
    target = backbone.state_dict()
    required_keys = {key for key in target if is_encoder_state_key(key)}
    filtered = OrderedDict()
    shape_mismatches = []

    for raw_key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = normalize_checkpoint_key(str(raw_key))
        if key not in required_keys:
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            shape_mismatches.append(
                {
                    "key": key,
                    "checkpoint": list(value.shape),
                    "model": list(target[key].shape),
                }
            )
            continue
        filtered[key] = value

    backbone.load_state_dict(filtered, strict=False)
    missing_required = sorted(required_keys.difference(filtered))
    total_numel = sum(target[key].numel() for key in required_keys)
    loaded_numel = sum(target[key].numel() for key in filtered)
    coverage = loaded_numel / max(total_numel, 1)

    if coverage < 0.98 or missing_required or shape_mismatches:
        raise RuntimeError(
            "OpenUS checkpoint did not load as the complete official VMamba-S "
            "image encoder: "
            f"container={state_source}, coverage={coverage:.6f}, "
            f"missing={missing_required[:16]}, "
            f"shape_mismatches={shape_mismatches[:8]}."
        )

    return {
        "checkpoint_container": state_source,
        "checkpoint_tensor_keys": sum(
            isinstance(value, torch.Tensor) for value in raw_state.values()
        ),
        "loaded_tensor_keys": len(filtered),
        "required_encoder_keys": len(required_keys),
        "parameter_coverage": coverage,
        "missing_required_keys": missing_required,
        "shape_mismatches": shape_mismatches,
        "unused_checkpoint_tensor_keys": sum(
            isinstance(value, torch.Tensor) for value in raw_state.values()
        )
        - len(filtered),
    }


def build_backbone(openus_root: Path) -> nn.Module:
    root_text = str(openus_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    try:
        from vmamba_models.dino_vmamba import Backbone_DINOv2_VSSM_2
    except Exception as exc:
        raise RuntimeError(
            "Failed to import official OpenUS VMamba source from "
            f"{openus_root}. Verify the source tree and env_openus dependencies."
        ) from exc

    return Backbone_DINOv2_VSSM_2(
        depths=[2, 2, 15, 2],
        dims=96,
        drop_path_rate=0.3,
        patch_size=4,
        in_chans=3,
        ssm_d_state=1,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",
        ssm_conv=3,
        ssm_conv_bias=False,
        ssm_drop_rate=0.0,
        ssm_init="v0",
        forward_type="v05_noz",
        mlp_ratio=4.0,
        mlp_act_layer="gelu",
        mlp_drop_rate=0.0,
        gmlp=False,
        patch_norm=True,
        norm_layer="ln2d",
        downsample_version="v3",
        patchembed_version="v2",
        use_checkpoint=False,
        posembed=False,
        imgsize=INPUT_SIZE,
        out_indices=(0, 1, 2, 3),
        pretrained=None,
        masked_im_modeling=False,
        training=False,
        seg_head=False,
    )


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                RESIZE_SIZE,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.CenterCrop(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def select_batch_size(args, model, dataset, device, use_amp):
    if args.batch_size is not None:
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive.")
        return args.batch_size, "command_line", []
    if args.mode == "full":
        previous = previous_smoke_batch_size(args.output_dir, args.encoder)
        if previous is not None:
            return previous, "previous_smoke_report", []
    batch_size, records = tune_batch_size(
        model=model,
        dataset=dataset,
        candidates=args.batch_candidates,
        memory_fraction=args.memory_fraction,
        num_workers=args.num_workers,
        device=device,
        use_amp=use_amp,
    )
    return batch_size, "automatic_tuning", records


def run(args: argparse.Namespace) -> Dict:
    set_seed(args.seed)
    manifest = args.manifest.expanduser().absolute()
    output_dir = args.output_dir.expanduser().absolute()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    openus_root = resolve_openus_root(args.openus_root)
    checkpoint = resolve_checkpoint(args.checkpoint)

    backbone = build_backbone(openus_root)
    load_info = load_openus_weights(backbone, checkpoint)
    model = OpenUSImageEncoder(backbone)
    model.eval().requires_grad_(False).to(device)
    dataset = ManifestImageDataset(rows, build_transform())
    batch_size, batch_source, batch_tuning = select_batch_size(
        args, model, dataset, device, use_amp
    )
    features, extraction_metrics = extract_once(
        model, dataset, batch_size, args.num_workers, device, use_amp
    )
    validation_metrics = validate_features(features, len(rows))
    if int(features.shape[1]) != EXPECTED_DIM:
        raise RuntimeError(
            f"Expected {EXPECTED_DIM}-D features, got {features.shape[1]}."
        )

    repeat_max_abs_diff = None
    if args.mode == "smoke":
        repeated, _ = extract_once(
            model, dataset, batch_size, args.num_workers, device, use_amp
        )
        if repeated.shape != features.shape:
            raise RuntimeError(
                "Repeated forward pass returned a different feature shape: "
                f"{repeated.shape} vs {features.shape}."
            )
        repeat_max_abs_diff = float(np.max(np.abs(features - repeated)))

    np.save(output_dir / "features.npy", features)
    properties = (
        torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    )
    report = {
        "status": "passed",
        "encoder_name": ENCODER_NAME,
        "architecture": "OpenUS-S / VMamba-Small",
        "pretraining": (
            "OpenUS self-adaptive masked contrastive pretraining for ultrasound"
        ),
        "torch_version": torch.__version__,
        "manifest": str(manifest),
        "run_mode": args.mode,
        "num_images": len(rows),
        "device": str(device),
        "gpu_name": properties.name if properties else None,
        "total_gpu_memory_mb": (
            properties.total_memory / (1024**2) if properties else None
        ),
        "amp": use_amp,
        "input_size": [INPUT_SIZE, INPUT_SIZE],
        "resize_size": RESIZE_SIZE,
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
        "pooling": "official first token: global mean of final VMamba region tokens",
        "feature_extraction_api": (
            "Backbone_DINOv2_VSSM_2(x)[:, 0, :] with seg_head=False"
        ),
        "feature_dim_expected": EXPECTED_DIM,
        "recommended_batch_size": batch_size,
        "batch_size_source": batch_source,
        "memory_fraction": args.memory_fraction,
        "batch_tuning": batch_tuning,
        "num_workers": args.num_workers,
        "repeat_max_abs_diff": repeat_max_abs_diff,
        "weights_source": "local_official_OpenUS-S_teacher_checkpoint",
        "openus_root": str(openus_root),
        "checkpoint_path": str(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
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
        save_report(
            report_path,
            {
                "status": "failed",
                "encoder_name": ENCODER_NAME,
                "run_mode": args.mode,
                "manifest": str(args.manifest.expanduser().absolute()),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()