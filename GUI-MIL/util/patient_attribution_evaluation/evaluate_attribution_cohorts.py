#!/usr/bin/env python3
"""Classification and Attention/LONO evaluation; model loader is included, no MILLI dependency."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

import importlib.util
import sys
import hashlib
from typing import Any
PatientGraphModel = torch.nn.Module


def load_project_module(model_script: Path) -> Any:
    model_script = model_script.expanduser().resolve()
    if not model_script.is_file():
        raise FileNotFoundError(f"model script not found: {model_script}")
    spec = importlib.util.spec_from_file_location("patient_graph_project", model_script)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import model script: {model_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    required = ("PatientGraphAblationModel",)
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"model script is missing required symbols: {missing}")
    return module

def load_checkpoint(path: Path, device: Any) -> Mapping[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must be a mapping")
    return payload

def extract_state_dict(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    state: Any = payload
    for key in ("model", "state_dict", "model_state_dict", "net", "weights"):
        if key in payload:
            state = payload[key]
            break
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint does not contain a model state_dict")
    return {
        (key[7:] if str(key).startswith("module.") else str(key)): value
        for key, value in state.items()
    }

def _config_value(
    config: Mapping[str, Any], key: str, default: Any, *aliases: str
) -> Any:
    for candidate in (key, *aliases):
        if candidate in config and config[candidate] is not None:
            return config[candidate]
    return default

def build_model_from_checkpoint(
    project: Any,
    payload: Mapping[str, Any],
    input_dim: int,
    device: Any,
    external_config: Optional[Mapping[str, Any]] = None,
) -> Tuple[Any, str, Optional[np.ndarray], Dict[str, Any]]:
    config_obj = payload.get("config", {})
    config: Dict[str, Any] = (
        dict(config_obj) if isinstance(config_obj, Mapping) else {}
    )
    if external_config is not None:
        config.update(dict(external_config))
    classifier = str(_config_value(config, "classifier", "mlp"))
    model_kwargs = {
        "in_dim": int(_config_value(config, "in_dim_resolved", input_dim, "in_dim")),
        "hidden_dim": int(_config_value(config, "hidden_dim", 256)),
        "out_dim": int(_config_value(config, "out_dim", 128)),
        "proj_dim": int(_config_value(config, "proj_dim", 128)),
        "dropout": float(_config_value(config, "dropout", 0.1)),
        "readout": str(_config_value(config, "readout", "attention")),
        "gnn_type": str(_config_value(config, "gnn_type", "graphsage")),
        "num_layers": int(_config_value(config, "num_layers", 3)),
        "classifier": classifier,
        "num_classes": 2,
        "graph_type": str(_config_value(config, "graph_type", "knn")),
        "edge_weight_mode": str(
            _config_value(config, "edge_weight_mode", "weighted")
        ),
        "knn_k": int(_config_value(config, "knn_k", 5)),
    }
    if model_kwargs["in_dim"] != input_dim:
        raise ValueError(
            f"checkpoint in_dim={model_kwargs['in_dim']} but cache features have "
            f"dimension {input_dim}"
        )
    model = project.PatientGraphAblationModel(**model_kwargs).to(device)
    model.load_state_dict(extract_state_dict(payload), strict=True)
    model.eval()

    prototypes_obj = payload.get("prototypes")
    prototypes: Optional[np.ndarray]
    if prototypes_obj is None:
        prototypes = None
    elif torch.is_tensor(prototypes_obj):
        prototypes = prototypes_obj.detach().cpu().numpy().astype(np.float32)
    else:
        prototypes = np.asarray(prototypes_obj, dtype=np.float32)
    if classifier == "prototype" and prototypes is None:
        raise ValueError("prototype checkpoint must contain class prototypes")
    return model, classifier, prototypes, model_kwargs


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


REQUIRED_CACHE_FILES = (
    "features.npy",
    "labels.npy",
    "patients.npy",
    "class_names.npy",
    "image_names.npy",
    "image_paths.npy",
    "image_ids.npy",
    "instance_types.npy",
    "source_paths.npy",
)


@dataclass
class PatientItem:
    patient_id: str
    label: int
    features: torch.Tensor
    image_names: List[str]
    image_paths: List[str]
    image_ids: List[str]
    instance_types: List[str]
    source_paths: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one frozen GraphSAGE checkpoint on nested constructed-patient "
            "cohorts, with attention and full leave-one-node-out explanations."
        )
    )
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--model-script", type=Path, required=True)
    parser.add_argument("--model-config-json", type=Path)
    parser.add_argument("--graph-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bag-sizes", type=int, nargs="+",
                        help="Bag sizes to evaluate; default: construction_summary.json, otherwise audited N* caches")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--edge-weight-mode",
        choices=("auto", "weighted", "binary"),
        default="auto",
        help="Use checkpoint config by default; specify only for an old checkpoint lacking config.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_cache(cache_dir: Path, expected_n: int) -> List[PatientItem]:
    missing = [name for name in REQUIRED_CACHE_FILES if not (cache_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete cache {cache_dir}; missing {missing}")
    marker=cache_dir / "COMPLETED.json"
    if not marker.is_file():raise FileNotFoundError(f"Missing cache audit: {marker}; use bundled extractor")
    cache_audit=json.loads(marker.read_text())
    for name,value in cache_audit['arrays_sha256'].items():
        if sha(cache_dir/name)!=value:raise ValueError(f"Changed cache: {cache_dir/name}")
    if sha(cache_audit['source_manifest'])!=cache_audit['source_manifest_sha256']:
        raise ValueError('Construction manifest changed after extraction')
    arrays = {
        "features": np.load(cache_dir / "features.npy"),
        "labels": np.load(cache_dir / "labels.npy"),
        "patients": np.load(cache_dir / "patients.npy", allow_pickle=True).astype(str),
        "class_names": np.load(cache_dir / "class_names.npy", allow_pickle=True).astype(str),
        "image_names": np.load(cache_dir / "image_names.npy", allow_pickle=True).astype(str),
        "image_paths": np.load(cache_dir / "image_paths.npy", allow_pickle=True).astype(str),
        "image_ids": np.load(cache_dir / "image_ids.npy", allow_pickle=True).astype(str),
        "instance_types": np.load(cache_dir / "instance_types.npy", allow_pickle=True).astype(str),
        "source_paths": np.load(cache_dir / "source_paths.npy", allow_pickle=True).astype(str),
    }
    length = arrays["features"].shape[0]
    if arrays["features"].ndim != 2 or not np.isfinite(arrays["features"]).all():
        raise ValueError(f"Invalid features in {cache_dir}: {arrays['features'].shape}")
    for name, array in arrays.items():
        if len(array) != length:
            raise ValueError(f"Cache length mismatch: {name}={len(array)}, features={length}")

    groups: Dict[str, List[int]] = defaultdict(list)
    for index, patient_id in enumerate(arrays["patients"]):
        groups[str(patient_id)].append(index)
    items = []
    label_counts = Counter()
    for patient_id in sorted(groups):
        indices = groups[patient_id]
        if len(indices) != expected_n:
            raise ValueError(
                f"Patient {patient_id} has {len(indices)} images in N{expected_n}"
            )
        labels = {int(arrays["labels"][index]) for index in indices}
        if len(labels) != 1:
            raise ValueError(f"Inconsistent labels for {patient_id}")
        label = next(iter(labels))
        if label not in (0,1):raise ValueError(f"Invalid binary label: {patient_id}")
        instance_types = [str(arrays["instance_types"][index]) for index in indices]
        ulcer_count = sum(value.lower() == "ulcer" for value in instance_types)
        if label == 1 and ulcer_count != 1:
            raise ValueError(f"Positive patient has no ulcer image: {patient_id}")
        if label == 0 and ulcer_count != 0:
            raise ValueError(f"Negative patient has an ulcer image: {patient_id}")
        label_counts[label] += 1
        items.append(
            PatientItem(
                patient_id=patient_id,
                label=label,
                features=torch.from_numpy(arrays["features"][indices].astype(np.float32)),
                image_names=[str(arrays["image_names"][index]) for index in indices],
                image_paths=[str(arrays["image_paths"][index]) for index in indices],
                image_ids=[str(arrays["image_ids"][index]) for index in indices],
                instance_types=instance_types,
                source_paths=[str(arrays["source_paths"][index]) for index in indices],
            )
        )
    if not label_counts[0] or not label_counts[1]:
        raise ValueError("Both patient classes are required")
    return items


def autocast_context(device: torch.device, use_amp: bool):
    if device.type == "cuda" and use_amp:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def forward_features(
    model: PatientGraphModel,
    features: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    return_attn: bool,
) -> Dict[str, Optional[torch.Tensor]]:
    x = features.unsqueeze(0).to(device)
    mask = torch.ones((1, features.shape[0]), dtype=torch.bool, device=device)
    with torch.inference_mode(), autocast_context(device, use_amp):
        return model(x, mask, return_attn=return_attn)


def descending_ranks(values: Sequence[float]) -> List[int]:
    order = sorted(range(len(values)), key=lambda index: (-float(values[index]), index))
    ranks = [0] * len(values)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return ranks


def outcome_type(label: int, prediction: int) -> str:
    return { (1, 1): "TP", (1, 0): "FN", (0, 1): "FP", (0, 0): "TN" }[(label, prediction)]


def explain_patient(
    model: PatientGraphModel,
    item: PatientItem,
    n: int,
    device: torch.device,
    use_amp: bool,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    full = forward_features(model, item.features, device, use_amp, return_attn=True)
    logits = full["logits"].squeeze(0).float().cpu()
    if logits.shape != (2,) or not torch.isfinite(logits).all():
        raise ValueError(f"Invalid binary logits for {item.patient_id}")
    ulcer_score = float((logits[1] - logits[0]).item())
    ulcer_probability = float(torch.sigmoid(logits[1] - logits[0]).item())
    prediction = int(torch.argmax(logits).item())
    attention = full["attn"].squeeze(0).float().cpu().numpy().tolist()

    deltas = []
    minus_scores = []
    for node_index in range(n):
        keep = [index for index in range(n) if index != node_index]
        minus = forward_features(
            model, item.features[keep], device, use_amp, return_attn=False
        )
        minus_logits = minus["logits"].squeeze(0).float().cpu()
        if minus_logits.shape!=(2,) or not torch.isfinite(minus_logits).all():
            raise ValueError(f"Invalid LONO logits for {item.patient_id}")
        minus_score = float((minus_logits[1] - minus_logits[0]).item())
        minus_scores.append(minus_score)
        deltas.append(ulcer_score - minus_score)

    attention_ranks = descending_ranks(attention)
    lono_ranks = descending_ranks(deltas)
    if len(attention)!=n or not np.isfinite(attention).all():
        raise ValueError(f"Invalid attention for {item.patient_id}")
    outcome = outcome_type(item.label, prediction)
    node_rows = []
    for index in range(n):
        node_rows.append(
            {
                "num_images": n,
                "patient_id": item.patient_id,
                "true_label": item.label,
                "pred_label": prediction,
                "outcome_type": outcome,
                "node_index": index,
                "image_id": item.image_ids[index],
                "image_name": item.image_names[index],
                "image_path": item.image_paths[index],
                "source_path": item.source_paths[index],
                "instance_type": item.instance_types[index],
                "is_true_ulcer_image": int(item.instance_types[index].lower() == "ulcer"),
                "attention_weight": attention[index],
                "attention_rank": attention_ranks[index],
                "leave_one_out_score": minus_scores[index],
                "leave_one_out_delta": deltas[index],
                "leave_one_out_rank": lono_ranks[index],
            }
        )
    patient_row = {
        "num_images": n,
        "patient_id": item.patient_id,
        "true_label": item.label,
        "pred_label": prediction,
        "outcome_type": outcome,
        "gastritis_logit": float(logits[0].item()),
        "ulcer_logit": float(logits[1].item()),
        "ulcer_score": ulcer_score,
        "ulcer_probability": ulcer_probability,
        "ulcer_instance_count": sum(
            value.lower() == "ulcer" for value in item.instance_types
        ),
        "correct": int(item.label == prediction),
    }
    return patient_row, node_rows


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            wins += float(positive > negative) + 0.5 * float(positive == negative)
    return wins / (len(positives) * len(negatives))


def classification_metrics(rows: Sequence[Dict[str, object]], n: int) -> Dict[str, object]:
    counts = Counter(str(row["outcome_type"]) for row in rows)
    tp, fn, fp, tn = (counts[name] for name in ("TP", "FN", "FP", "TN"))
    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    precision = safe_div(tp, tp + fp)
    fpr = safe_div(fp, fp + tn)
    f1 = safe_div(2 * precision * sensitivity, precision + sensitivity)
    return {
        "num_images": n,
        "num_patients": len(rows),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "TP_fraction": f"{tp}/{tp+fn}",
        "FN_fraction": f"{fn}/{tp+fn}",
        "FP_fraction": f"{fp}/{tn+fp}",
        "TN_fraction": f"{tn}/{tn+fp}",
        "predicted_ulcer_count": tp + fp,
        "predicted_ulcer_fraction": f"{tp+fp}/{len(rows)}",
        "predicted_gastritis_count": tn + fn,
        "accuracy": safe_div(tp + tn, len(rows)),
        "sensitivity": sensitivity,
        "false_positive_rate": fpr,
        "specificity": specificity,
        "precision": precision,
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "f1": f1,
        "roc_auc": roc_auc(
            [int(row["true_label"]) for row in rows],
            [float(row["ulcer_score"]) for row in rows],
        ),
    }


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else None


def median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else None


def positive_explanation_rows(
    patient_rows: Sequence[Dict[str, object]],
    node_rows: Sequence[Dict[str, object]],
    n: int,
) -> List[Dict[str, object]]:
    nodes_by_patient: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in node_rows:
        nodes_by_patient[str(row["patient_id"])].append(row)
    output = []
    for patient in patient_rows:
        if int(patient["true_label"]) != 1:
            continue
        nodes = nodes_by_patient[str(patient["patient_id"])]
        ulcer_nodes = [row for row in nodes if int(row["is_true_ulcer_image"]) == 1]
        if not ulcer_nodes:
            raise RuntimeError(f"No true ulcer node for {patient['patient_id']}")
        record = {
            "num_images": n,
            "patient_id": patient["patient_id"],
            "outcome_type": patient["outcome_type"],
            "ulcer_instance_count": len(ulcer_nodes),
        }
        for method, rank_field in (
            ("attention", "attention_rank"),
            ("lono", "leave_one_out_rank"),
        ):
            best_rank = min(int(row[rank_field]) for row in ulcer_nodes)
            record[f"{method}_best_ulcer_rank"] = best_rank
            record[f"{method}_normalized_rank"] = (best_rank - 1) / (n - 1)
            record[f"{method}_reciprocal_rank"] = 1.0 / best_rank
            for k in range(1, n // 2 + 1):
                record[f"{method}_top{k}_hit"] = int(best_rank <= k)
        output.append(record)
    return output


def explanation_summary(
    positive_rows: Sequence[Dict[str, object]], n: int
) -> List[Dict[str, object]]:
    summaries = []
    for subset, allowed_outcomes in (
        ("all_true_ulcer", {"TP", "FN"}),
        ("true_positive", {"TP"}),
        ("false_negative", {"FN"}),
    ):
        selected = [row for row in positive_rows if row["outcome_type"] in allowed_outcomes]
        for method in ("attention", "lono"):
            ranks = [float(row[f"{method}_best_ulcer_rank"]) for row in selected]
            normalized = [float(row[f"{method}_normalized_rank"]) for row in selected]
            reciprocal = [float(row[f"{method}_reciprocal_rank"]) for row in selected]
            summary: Dict[str, object] = {
                "num_images": n,
                "subset": subset,
                "method": method,
                "num_patients": len(selected),
                "mean_best_ulcer_rank": mean(ranks),
                "median_best_ulcer_rank": median(ranks),
                "mean_normalized_rank": mean(normalized),
                "median_normalized_rank": median(normalized),
                "mean_reciprocal_rank": mean(reciprocal),
            }
            for k in range(1, 5):
                key = f"{method}_top{k}_hit"
                summary[f"top{k}_hit_rate"] = (
                    mean([float(row[key]) for row in selected])
                    if k <= n // 2 and selected
                    else ""
                )
            summaries.append(summary)
    return summaries


def false_positive_rows(
    patient_rows: Sequence[Dict[str, object]],
    node_rows: Sequence[Dict[str, object]],
    n: int,
) -> List[Dict[str, object]]:
    nodes_by_patient: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in node_rows:
        nodes_by_patient[str(row["patient_id"])].append(row)
    output = []
    for patient in patient_rows:
        if patient["outcome_type"] != "FP":
            continue
        nodes = nodes_by_patient[str(patient["patient_id"])]
        top_lono = min(nodes, key=lambda row: int(row["leave_one_out_rank"]))
        top_attention = min(nodes, key=lambda row: int(row["attention_rank"]))
        output.append(
            {
                "num_images": n,
                "patient_id": patient["patient_id"],
                "ulcer_score": patient["ulcer_score"],
                "ulcer_probability": patient["ulcer_probability"],
                "top_lono_image_id": top_lono["image_id"],
                "top_lono_image_path": top_lono["image_path"],
                "top_lono_delta": top_lono["leave_one_out_delta"],
                "top_lono_attention_weight": top_lono["attention_weight"],
                "top_lono_attention_rank": top_lono["attention_rank"],
                "top_attention_image_id": top_attention["image_id"],
                "top_attention_image_path": top_attention["image_path"],
                "top_attention_weight": top_attention["attention_weight"],
                "top_attention_lono_delta": top_attention["leave_one_out_delta"],
                "top_attention_lono_rank": top_attention["leave_one_out_rank"],
            }
        )
    return output


def json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    return value


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fields: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(json_value(payload), file, ensure_ascii=False, indent=2)
    temporary.replace(path)


def save_per_patient(
    output_dir: Path,
    patient_rows: Sequence[Dict[str, object]],
    node_rows: Sequence[Dict[str, object]],
) -> None:
    nodes_by_patient: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in node_rows:
        nodes_by_patient[str(row["patient_id"])].append(row)
    for patient in patient_rows:
        patient_id = str(patient["patient_id"])
        patient_dir = output_dir / "explain" / patient_id
        write_json(patient_dir / "summary.json", patient)
        write_csv(patient_dir / "node_scores.csv", nodes_by_patient[patient_id])


def resolve_bag_sizes(feature_root: Path, requested=None) -> List[int]:
    summary_path = feature_root.parent.parent / "construction_summary.json"
    declared = None
    if summary_path.is_file():
        declared = json.loads(summary_path.read_text(encoding="utf-8"))["bag_sizes"]
        if (not isinstance(declared, list) or not declared
                or any(type(n) is not int or n < 2 for n in declared)
                or len(set(declared)) != len(declared)):
            raise ValueError("Invalid bag_sizes in construction_summary.json")
    sizes = requested if requested is not None else declared
    if sizes is None:
        sizes = [int(p.name[1:]) for p in feature_root.iterdir()
                 if p.is_dir() and p.name.startswith("N")
                 and p.name[1:].isdigit()
                 and (p / "COMPLETED.json").is_file()]
    if (not sizes or any(type(n) is not int or n < 2 for n in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("Bag sizes must be distinct integers >= 2")
    if declared is not None and not set(sizes).issubset(declared):
        raise ValueError("Requested bag sizes are absent from construction summary")
    sizes = sorted(sizes)
    for n in sizes:
        cache = feature_root / f"N{n}"
        for name in (*REQUIRED_CACHE_FILES, "COMPLETED.json"):
            if not (cache / name).is_file():
                raise FileNotFoundError(f"Incomplete N={n} cache: {cache / name}")
    return sizes


def main() -> None:
    args = parse_args()
    feature_root = args.feature_root.expanduser().resolve()
    bag_sizes = resolve_bag_sizes(feature_root, args.bag_sizes)
    checkpoint = args.graph_checkpoint.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Graph checkpoint not found: {checkpoint}")
    if output_root.exists() and any(output_root.iterdir()) and not args.force:
        raise FileExistsError(
            f"Output directory is not empty: {output_root}; use --force to replace result files"
        )
    output_root.mkdir(parents=True, exist_ok=True)

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {args.device}")
    if requested_device.type == "cuda":
        torch.cuda.set_device(requested_device)
    device = requested_device
    use_amp = bool(device.type == "cuda" and not args.no_amp)

    first_features = np.load(feature_root / f"N{bag_sizes[0]}" / "features.npy", mmap_mode="r")
    if first_features.ndim != 2:
        raise ValueError(f"Invalid N={bag_sizes[0]} feature array: {first_features.shape}")
    project = load_project_module(args.model_script)
    sidecar=checkpoint.parent.parent / "config.json"
    config=json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    if args.model_config_json:
        config.update(json.loads(args.model_config_json.read_text(encoding="utf-8")))
    if args.edge_weight_mode != "auto":
        config["edge_weight_mode"]=args.edge_weight_mode
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    model, classifier, prototypes, model_details = build_model_from_checkpoint(
        project, payload, int(first_features.shape[1]), device, external_config=config)
    if classifier != "mlp":
        raise ValueError("This Attention/LONO evaluator requires the project's MLP classifier")
    model.eval().requires_grad_(False).to(device)

    classification_all = []
    explanation_all = []
    false_positive_all = []
    per_n_report = {}
    total_lono_forwards = 0
    for n in bag_sizes:
        print(f"[N={n}] loading cache and running patients", flush=True)
        items = load_cache(feature_root / f"N{n}", expected_n=n)
        patient_rows = []
        node_rows = []
        for index, item in enumerate(items, start=1):
            patient_row, patient_nodes = explain_patient(
                model=model,
                item=item,
                n=n,
                device=device,
                use_amp=use_amp,
            )
            patient_rows.append(patient_row)
            node_rows.extend(patient_nodes)
            total_lono_forwards += n
            if index % 25 == 0 or index == len(items):
                print(f"[N={n}] {index}/{len(items)} patients", flush=True)

        n_dir = output_root / f"N{n}"
        write_csv(n_dir / "patient_predictions.csv", patient_rows)
        write_csv(n_dir / "node_scores.csv", node_rows)
        save_per_patient(n_dir, patient_rows, node_rows)

        metrics = classification_metrics(patient_rows, n)
        positive_rows = positive_explanation_rows(patient_rows, node_rows, n)
        explanation = explanation_summary(positive_rows, n)
        false_positives = false_positive_rows(patient_rows, node_rows, n)
        write_json(n_dir / "classification_metrics.json", metrics)
        write_csv(n_dir / "positive_explanation_patient_metrics.csv", positive_rows)
        write_csv(n_dir / "explanation_metrics.csv", explanation)
        write_csv(n_dir / "false_positive_explanations.csv", false_positives)

        classification_all.append(metrics)
        explanation_all.extend(explanation)
        false_positive_all.extend(false_positives)
        per_n_report[f"N{n}"] = {
            "classification": metrics,
            "explanation": explanation,
            "false_positive_patients": len(false_positives),
            "full_graph_forwards": len(items),
            "lono_forwards": len(items) * n,
            "effective_knn_k_full": min(5, n - 1),
            "effective_knn_k_after_lono": min(5, n - 2),
            "valid_topk": list(range(1, n // 2 + 1)),
        }

    write_csv(output_root / "classification_by_n.csv", classification_all)
    write_csv(output_root / "explanation_by_n.csv", explanation_all)
    write_csv(output_root / "false_positive_explanations.csv", false_positive_all)
    report = {
        "status": "passed",
        "task": "constructed_patient_nested_" + "_".join(f"N{n}" for n in bag_sizes),
        "bag_sizes": bag_sizes,
        "positive_label": 1,
        "positive_class": "ulcer",
        "patient_score": "ulcer_logit - gastritis_logit",
        "lono_delta": "full_patient_score - score_after_removing_node",
        "checkpoint_sha256": sha(checkpoint),
        "model_script_sha256": sha(args.model_script),
        "feature_root": str(feature_root),
        "cache_audits_sha256": {f"N{n}":sha(feature_root/f"N{n}"/"COMPLETED.json") for n in bag_sizes},
        "device": str(device),
        "amp": use_amp,
        "model": model_details,
        "total_patients_per_n": {key: val["classification"]["num_patients"] for key, val in per_n_report.items()},
        "total_full_graph_forwards": sum(len_ ["classification"]["num_patients"] for len_ in per_n_report.values()),
        "total_lono_forwards": total_lono_forwards,
        "total_graph_forwards": sum(v["classification"]["num_patients"] for v in per_n_report.values()) + total_lono_forwards,
        "topk_policy": "Only K <= floor(N/2) is reported.",
        "explanation_subsets": ["all_true_ulcer", "true_positive", "false_negative"],
        "results": per_n_report,
    }
    write_json(output_root / "overall_metrics.json", report)
    print(json.dumps(json_value(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
