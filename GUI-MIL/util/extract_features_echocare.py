from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import monai
from monai.networks.blocks import UnetrBasicBlock
from monai.networks.nets.swin_unetr import SwinTransformer

from extract_features_generic import (
    ManifestImageDataset,
    extract_once,
    jsonable,
    previous_smoke_batch_size,
    read_manifest,
    resolve_device,
    save_report,
    set_seed,
    tune_batch_size,
    validate_features,
)


ENCODER_NAME = "echocare"
EXPECTED_DIM = 2048
INPUT_SIZE = 256
DEFAULT_CHECKPOINT_NAMES = (
    "echocare_encoder.pth",
    "echocare_swin.pth",
    "echocare.pth",
    "checkpoint.pth",
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def replace_v2_residual_blocks_with_2d(encoder: SwinTransformer) -> None:
    """Correct MONAI 1.3's hard-coded 3-D residual blocks for 2-D Swin V2."""

    for stage_index, channels in enumerate((128, 256, 512, 1024), start=1):
        block = UnetrBasicBlock(
            spatial_dims=2,
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            norm_name="instance",
            res_block=True,
        )
        setattr(encoder, f"layers{stage_index}c", nn.ModuleList([block]))


class EchoCareImageEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = SwinTransformer(
            in_chans=3,
            embed_dim=128,
            window_size=[8, 8],
            patch_size=[2, 2],
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            mlp_ratio=4.0,
            qkv_bias=True,
            use_checkpoint=False,
            spatial_dims=2,
            use_v2=True,
        )
        replace_v2_residual_blocks_with_2d(self.encoder)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(images)
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise TypeError(
                "EchoCare Swin encoder must return a non-empty feature pyramid."
            )
        feature_map = outputs[-1]
        if feature_map.ndim != 4 or feature_map.shape[1] != EXPECTED_DIM:
            raise RuntimeError(
                "Unexpected EchoCare final feature map: "
                f"shape={tuple(feature_map.shape)}, expected [B, 2048, H, W]."
            )
        return feature_map.mean(dim=(2, 3))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen EchoCare Swin image feature extractor."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=[ENCODER_NAME], required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--batch-candidates", type=int, nargs="+", default=[1, 2, 4]
    )
    parser.add_argument("--memory-fraction", type=float, default=0.70)
    parser.add_argument("--num-workers", type=int, default=4)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=True)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def resolve_checkpoint(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        checkpoint = explicit.expanduser().absolute()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    root = Path(__file__).resolve().parent.parent / "checkpoint" / "echocare"
    for name in DEFAULT_CHECKPOINT_NAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "EchoCare checkpoint not found. Expected one of: "
        + ", ".join(str(root / name) for name in DEFAULT_CHECKPOINT_NAMES)
    )


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_tensor_mapping(payload) -> Tuple[Mapping[str, torch.Tensor], str]:
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Checkpoint must contain a mapping, got {type(payload).__name__}."
        )
    for key in ("model", "state_dict", "encoder", "backbone", "teacher"):
        value = payload.get(key)
        if isinstance(value, Mapping) and any(
            isinstance(item, torch.Tensor) for item in value.values()
        ):
            return value, key
    if any(isinstance(item, torch.Tensor) for item in payload.values()):
        return payload, "checkpoint_root"
    raise ValueError("No tensor state_dict was found in the checkpoint.")


def normalize_key(key: str) -> str:
    prefixes = (
        "module.",
        "model.",
        "encoder.",
        "backbone.",
        "teacher.",
        "swinViT.",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def load_checkpoint_file(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def load_encoder_weights(
    encoder: nn.Module, checkpoint: Path
) -> Dict[str, object]:
    payload = load_checkpoint_file(checkpoint)
    raw_state, state_source = extract_tensor_mapping(payload)
    target = encoder.state_dict()
    filtered = OrderedDict()
    shape_mismatches = []

    for raw_key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = normalize_key(str(raw_key))
        if key == "mask_token" or key.startswith(
            ("decoder.", "decoder_", "head.", "classifier.")
        ):
            continue
        if key not in target:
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

    incompatible = encoder.load_state_dict(filtered, strict=False)
    total_numel = sum(tensor.numel() for tensor in target.values())
    loaded_numel = sum(target[key].numel() for key in filtered)
    coverage = loaded_numel / max(total_numel, 1)
    if coverage < 0.95 or incompatible.missing_keys or shape_mismatches:
        raise RuntimeError(
            "EchoCare checkpoint did not load as the complete official Swin encoder: "
            f"coverage={coverage:.6f}, missing={list(incompatible.missing_keys)[:12]}, "
            f"shape_mismatches={shape_mismatches[:6]}."
        )
    return {
        "checkpoint_container": state_source,
        "checkpoint_tensor_keys": len(raw_state),
        "loaded_tensor_keys": len(filtered),
        "parameter_coverage": coverage,
        "missing_keys": list(incompatible.missing_keys),
        "unused_checkpoint_keys": len(raw_state) - len(filtered),
    }


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize(
                (INPUT_SIZE, INPUT_SIZE),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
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
    checkpoint = resolve_checkpoint(args.checkpoint)

    model = EchoCareImageEncoder()
    load_info = load_encoder_weights(model.encoder, checkpoint)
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
        repeat_max_abs_diff = float(np.max(np.abs(features - repeated)))

    np.save(output_dir / "features.npy", features)
    properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    report = {
        "status": "passed",
        "encoder_name": ENCODER_NAME,
        "architecture": "EchoCare 2-D Swin Transformer",
        "pretraining": "EchoCare self-supervised pretraining on EchoAtlas",
        "torch_version": torch.__version__,
        "monai_version": monai.__version__,
        "monai_v2_residual_spatial_dims": 2,
        "manifest": str(manifest),
        "run_mode": args.mode,
        "num_images": len(rows),
        "device": str(device),
        "gpu_name": properties.name if properties else None,
        "total_gpu_memory_mb": properties.total_memory / (1024**2) if properties else None,
        "amp": use_amp,
        "input_size": [INPUT_SIZE, INPUT_SIZE],
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
        "pooling": "global average pooling of final 2048-channel feature map",
        "feature_extraction_api": "last output of MONAI SwinTransformer",
        "recommended_batch_size": batch_size,
        "batch_size_source": batch_source,
        "memory_fraction": args.memory_fraction,
        "batch_tuning": batch_tuning,
        "num_workers": args.num_workers,
        "repeat_max_abs_diff": repeat_max_abs_diff,
        "weights_source": "local_official_checkpoint",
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