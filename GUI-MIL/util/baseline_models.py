from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGE_MODELS = ("resnet50", "densenet121", "convnext_tiny", "mae_vit_b16", "vit_b16")
MIL_MODELS = ("abmil", "gated_abmil", "acmil", "dsmil", "mad_mil")


LOCAL_IMAGE_CHECKPOINTS = {
    "resnet50": Path("resnet50") / "resnet50-11ad3fa6.pth",
    "densenet121": Path("densenet121") / "densenet121-a639ec97.pth",
    "convnext_tiny": Path("convnext_tiny") / "convnext_tiny-983f1562.pth",
    "vit_b16": Path("vit_b16") / "vit_b_16-c867db91.pth",
    "mae_vit_b16": Path("mae") / "mae_pretrain_vit_base.pth",
}


def resolve_image_checkpoint(
    name: str,
    checkpoint_root: Optional[Path],
    mae_checkpoint: Optional[Path] = None,
) -> Path:
    if name == "mae_vit_b16" and mae_checkpoint is not None:
        path = mae_checkpoint.expanduser().resolve()
    else:
        if checkpoint_root is None:
            raise ValueError(
                f"pretrained {name} requires --checkpoint-root pointing to the local checkpoint directory"
            )
        path = checkpoint_root.expanduser().resolve() / LOCAL_IMAGE_CHECKPOINTS[name]
    if not path.is_file():
        raise FileNotFoundError(f"local pretrained checkpoint not found for {name}: {path}")
    return path


def load_torchvision_checkpoint(model: nn.Module, checkpoint_path: Path, model_name: str) -> None:
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"invalid Torchvision checkpoint: {checkpoint_path}")
    state = {str(k).removeprefix("module."): v for k, v in state.items()}
    if model_name == "densenet121":
        # Official DenseNet weights use legacy keys such as norm.1.weight.
        # Torchvision applies this same conversion in its internal loader.
        pattern = re.compile(
            r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$"
        )
        converted = {}
        for key, value in state.items():
            match = pattern.match(key)
            converted[match.group(1) + match.group(2) if match else key] = value
        state = converted
    model.load_state_dict(state, strict=True)


def build_image_model(
    name: str,
    num_classes: int,
    pretrained: bool,
    checkpoint_root: Optional[Path],
    mae_checkpoint: Optional[Path],
):
    from torchvision import models

    if name == "resnet50":
        model = models.resnet50(weights=None)
        if pretrained:
            load_torchvision_checkpoint(model, resolve_image_checkpoint(name, checkpoint_root), name)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "densenet121":
        model = models.densenet121(weights=None)
        if pretrained:
            load_torchvision_checkpoint(model, resolve_image_checkpoint(name, checkpoint_root), name)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif name == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        if pretrained:
            load_torchvision_checkpoint(model, resolve_image_checkpoint(name, checkpoint_root), name)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "vit_b16":
        model = models.vit_b_16(weights=None)
        if pretrained:
            load_torchvision_checkpoint(model, resolve_image_checkpoint(name, checkpoint_root), name)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    elif name == "mae_vit_b16":
        import timm

        model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=num_classes)
        if pretrained:
            path = resolve_image_checkpoint(name, checkpoint_root, mae_checkpoint)
            load_official_mae(model, path)
    else:
        raise ValueError(f"unknown image model: {name}")
    return model


def load_official_mae(model: nn.Module, checkpoint_path: Path) -> Dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    state = {str(k).removeprefix("module."): v for k, v in state.items()}
    current = model.state_dict()
    for key in ("head.weight", "head.bias"):
        if key in state and key in current and state[key].shape != current[key].shape:
            del state[key]
    result = model.load_state_dict(state, strict=False)
    loaded = len(set(state).intersection(current))
    if loaded < int(0.8 * len(current)):
        raise RuntimeError(f"MAE checkpoint coverage too low: {loaded}/{len(current)}")
    return {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys), "loaded": loaded}


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    while mask.ndim < scores.ndim:
        mask = mask.unsqueeze(1)
    weights = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=dim)
    return torch.where(mask, weights, torch.zeros_like(weights))


class FeatureProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ABMIL(nn.Module):
    """Ilse et al. attention MIL: tanh attention, softmax over instances."""

    def __init__(self, input_dim: int, hidden_dim: int, attention_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.project = FeatureProjector(input_dim, hidden_dim, dropout)
        self.attention = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh(), nn.Linear(attention_dim, 1))
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.project(x)
        a = masked_softmax(self.attention(h).squeeze(-1), mask)
        pooled = torch.sum(a.unsqueeze(-1) * h, dim=1)
        return {"logits": self.classifier(pooled), "attention": a}


class GatedABMIL(nn.Module):
    """Ilse et al. gated tanh/sigmoid attention."""

    def __init__(self, input_dim: int, hidden_dim: int, attention_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.project = FeatureProjector(input_dim, hidden_dim, dropout)
        self.v = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Sigmoid())
        self.w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.project(x)
        a = masked_softmax(self.w(self.v(h) * self.u(h)).squeeze(-1), mask)
        pooled = torch.sum(a.unsqueeze(-1) * h, dim=1)
        return {"logits": self.classifier(pooled), "attention": a}


class ACMIL(nn.Module):
    """Adapted MBA + STKIM implementation from the official ACMIL design."""

    def __init__(self, input_dim: int, hidden_dim: int, attention_dim: int, num_classes: int,
                 dropout: float, heads: int = 5, topk: int = 10, mask_drop: float = 0.6):
        super().__init__()
        self.project = FeatureProjector(input_dim, hidden_dim, dropout)
        self.v = nn.Linear(hidden_dim, attention_dim)
        self.u = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, heads)
        self.classifiers = nn.ModuleList([nn.Linear(hidden_dim, num_classes) for _ in range(heads)])
        self.heads, self.topk, self.mask_drop = heads, topk, mask_drop

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.project(x)
        scores = self.score(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).transpose(1, 2)
        base_scores = scores
        if self.training and self.topk > 0 and self.mask_drop > 0:
            scores = scores.clone()
            for b in range(scores.shape[0]):
                n_valid = int(mask[b].sum())
                k = min(self.topk, max(n_valid - 1, 0))
                if k == 0:
                    continue
                reference = base_scores[b].mean(dim=0).masked_fill(~mask[b], -torch.inf)
                top = torch.topk(reference, k=k).indices
                for head in range(self.heads):
                    if torch.rand((), device=x.device) < self.mask_drop:
                        scores[b, head, top] = -torch.inf
        a = masked_softmax(scores, mask)
        pooled = torch.einsum("bhn,bnd->bhd", a, h)
        head_logits = torch.stack([self.classifiers[i](pooled[:, i]) for i in range(self.heads)], dim=1)
        logits = head_logits.mean(dim=1)
        return {"logits": logits, "attention": a, "head_logits": head_logits}


class DSMIL(nn.Module):
    """Dual-stream MIL following the official critical-instance/query formulation."""

    def __init__(self, input_dim: int, hidden_dim: int, attention_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.project = FeatureProjector(input_dim, hidden_dim, dropout)
        self.instance_classifier = nn.Linear(hidden_dim, num_classes)
        self.q = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.ReLU(), nn.Linear(attention_dim, attention_dim), nn.Tanh())
        self.v = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.bag_classifier = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_classes)])
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.project(x)
        inst = self.instance_classifier(h).masked_fill(~mask.unsqueeze(-1), -torch.inf)
        q, v = self.q(h), self.v(h)
        critical_idx = inst.argmax(dim=1)
        critical = torch.stack([q[b, critical_idx[b]] for b in range(q.shape[0])])
        attn_logits = torch.einsum("bna,bca->bcn", q, critical) / math.sqrt(q.shape[-1])
        a = masked_softmax(attn_logits, mask)
        bag_repr = torch.einsum("bcn,bnd->bcd", a, v)
        bag_logits = torch.cat([self.bag_classifier[c](bag_repr[:, c]) for c in range(self.num_classes)], dim=1)
        return {"logits": bag_logits, "attention": a, "instance_logits": inst}


class MADMIL(nn.Module):
    """Five-head ABMIL variant used by the official MAD-MIL abmil_multihead setting."""

    def __init__(self, input_dim: int, hidden_dim: int, attention_dim: int, num_classes: int,
                 dropout: float, heads: int = 5):
        super().__init__()
        self.project = FeatureProjector(input_dim, hidden_dim, dropout)
        self.attention = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh(), nn.Linear(attention_dim, heads))
        self.classifier = nn.Linear(hidden_dim * heads, num_classes)
        self.heads = heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.project(x)
        a = masked_softmax(self.attention(h).transpose(1, 2), mask)
        pooled = torch.einsum("bhn,bnd->bhd", a, h).flatten(1)
        return {"logits": self.classifier(pooled), "attention": a}


def build_mil_model(name: str, input_dim: int, hidden_dim: int = 256, attention_dim: int = 128,
                    num_classes: int = 2, dropout: float = 0.25) -> nn.Module:
    common = dict(input_dim=input_dim, hidden_dim=hidden_dim, attention_dim=attention_dim,
                  num_classes=num_classes, dropout=dropout)
    if name == "abmil":
        return ABMIL(**common)
    if name == "gated_abmil":
        return GatedABMIL(**common)
    if name == "acmil":
        return ACMIL(**common)
    if name == "dsmil":
        return DSMIL(**common)
    if name == "mad_mil":
        return MADMIL(**common)
    raise ValueError(f"unknown MIL model: {name}")
