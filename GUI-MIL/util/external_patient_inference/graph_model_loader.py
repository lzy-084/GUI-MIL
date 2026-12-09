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

