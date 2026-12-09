

import csv
import json
import math
import time
import random
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler


# ----------------------------
# utils
# ----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_history_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "epoch",
        "train_loss",
        "train_supcon_loss",
        "train_ce_loss",
        "train_bce_loss",
        "train_bacc",
        "val_bacc",
        "elapsed_sec",
    ]

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def balanced_accuracy_from_preds(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    recalls = []
    for c in labels:
        idx = (y_true == c)
        denom = idx.sum()
        if denom == 0:
            continue
        recalls.append(((y_pred[idx] == c).sum()) / denom)
    return float(np.mean(recalls)) if recalls else 0.0


def binary_precision_recall(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> Tuple[float, float]:
    tp = int(((y_true == pos_label) & (y_pred == pos_label)).sum())
    fp = int(((y_true != pos_label) & (y_pred == pos_label)).sum())
    fn = int(((y_true == pos_label) & (y_pred != pos_label)).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return float(precision), float(recall)


def confusion_matrix_2x2(y_true: np.ndarray, y_pred: np.ndarray) -> List[List[int]]:
    cm = [[0, 0], [0, 0]]
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in (0, 1) and p in (0, 1):
            cm[t][p] += 1
    return cm

def binary_specificity_f1(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> Tuple[float, float]:
    tp = int(((y_true == pos_label) & (y_pred == pos_label)).sum())
    fp = int(((y_true != pos_label) & (y_pred == pos_label)).sum())
    fn = int(((y_true == pos_label) & (y_pred != pos_label)).sum())
    tn = int(((y_true != pos_label) & (y_pred != pos_label)).sum())

    specificity = tn / max(tn + fp, 1)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    return float(specificity), float(f1)

# ----------------------------
# dataset
# ----------------------------

@dataclass
class PatientGraphItem:
    patient_id: str
    label: int
    split: str
    x: torch.Tensor
    image_names: List[str]
    image_paths: List[str]


def load_cache(cache_root: Path) -> Dict[str, np.ndarray]:
    cache_root = cache_root.resolve()
    data = {
        "features": np.load(cache_root / "features.npy"),
        "labels": np.load(cache_root / "labels.npy"),
        "splits": np.load(cache_root / "splits.npy", allow_pickle=True),
        "patients": np.load(cache_root / "patients.npy", allow_pickle=True),
        "class_names": np.load(cache_root / "class_names.npy", allow_pickle=True),
        "image_names": np.load(cache_root / "image_names.npy", allow_pickle=True),
        "image_paths": np.load(cache_root / "image_paths.npy", allow_pickle=True),
    }
    n = data["features"].shape[0]
    for k in ["labels", "splits", "patients", "class_names", "image_names", "image_paths"]:
        if len(data[k]) != n:
            raise ValueError(f"cache length mismatch: {k} has len={len(data[k])}, features has n={n}")
    return data


def build_patient_items(cache: Dict[str, np.ndarray], split: str) -> List[PatientGraphItem]:
    features = cache["features"]
    labels = cache["labels"]
    splits = cache["splits"]
    patients = cache["patients"]
    image_names = cache["image_names"]
    image_paths = cache["image_paths"]

    groups: Dict[str, List[int]] = {}
    for i, sp in enumerate(splits.tolist()):
        if str(sp) != split:
            continue
        pid = str(patients[i])
        groups.setdefault(pid, []).append(i)

    items: List[PatientGraphItem] = []
    for pid in sorted(groups.keys()):
        idxs = groups[pid]
        y = int(labels[idxs[0]])
        x = torch.from_numpy(features[idxs].astype(np.float32))
        names = [str(image_names[i]) for i in idxs]
        paths = [str(image_paths[i]) for i in idxs]
        items.append(
            PatientGraphItem(
                patient_id=pid,
                label=y,
                split=split,
                x=x,
                image_names=names,
                image_paths=paths,
            )
        )
    return items


class PatientGraphDataset(Dataset):
    def __init__(self, items: List[PatientGraphItem]):
        self.items = items
        self.labels = [int(x.label) for x in items]
        self.patient_ids = [x.patient_id for x in items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        item = self.items[idx]
        return {
            "patient_id": item.patient_id,
            "label": item.label,
            "x": item.x,
            "image_names": item.image_names,
            "image_paths": item.image_paths,
        }

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        bsz = len(batch)
        feat_dim = int(batch[0]["x"].shape[1])
        n_max = max(int(x["x"].shape[0]) for x in batch)

        x_pad = torch.zeros(bsz, n_max, feat_dim, dtype=torch.float32)
        mask = torch.zeros(bsz, n_max, dtype=torch.bool)
        labels = torch.zeros(bsz, dtype=torch.long)
        patient_ids: List[str] = []
        image_names: List[List[str]] = []
        image_paths: List[List[str]] = []

        for i, rec in enumerate(batch):
            x = rec["x"]
            n_i = x.shape[0]
            x_pad[i, :n_i] = x
            mask[i, :n_i] = True
            labels[i] = int(rec["label"])
            patient_ids.append(rec["patient_id"])
            image_names.append(list(rec["image_names"]))
            image_paths.append(list(rec["image_paths"]))

        return {
            "x": x_pad,
            "mask": mask,
            "labels": labels,
            "patient_ids": patient_ids,
            "image_names": image_names,
            "image_paths": image_paths,
        }


# ----------------------------
# balanced batch sampler
# ----------------------------

class BalancedPatientBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        labels: Sequence[int],
        batch_size: int,
        minority_label: int = 1,
        minority_per_batch: int = 4,
        drop_last: bool = True,
        seed: int = 2026,
        epoch_reference_minority: Optional[int] = None,
    ) -> None:
        self.labels = list(labels)
        self.batch_size = int(batch_size)
        self.minority_label = int(minority_label)
        self.minority_per_batch = int(minority_per_batch)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        if self.batch_size < 4:
            raise ValueError("batch_size must be >= 4")
        if self.minority_per_batch < 2:
            raise ValueError("minority_per_batch must be >= 2")
        if self.batch_size - self.minority_per_batch < 2:
            raise ValueError("majority_per_batch must be >= 2")

        self.minority_indices = [i for i, y in enumerate(self.labels) if y == self.minority_label]
        self.majority_indices = [i for i, y in enumerate(self.labels) if y != self.minority_label]

        if len(self.minority_indices) < 2:
            raise ValueError("minority class has < 2 samples")
        if len(self.majority_indices) < 2:
            raise ValueError("majority class has < 2 samples")

        self.majority_per_batch = self.batch_size - self.minority_per_batch

        majority_for_epoch = self.majority_per_batch
        if epoch_reference_minority is not None:
            if not 2 <= epoch_reference_minority <= self.batch_size - 2:
                raise ValueError("The reference batch must contain at least two patients per class")
            majority_for_epoch = self.batch_size - epoch_reference_minority

        if self.drop_last:
            self.num_batches = len(self.majority_indices) // majority_for_epoch
        else:
            self.num_batches = math.ceil(len(self.majority_indices) / majority_for_epoch)
        self.num_batches = max(1, self.num_batches)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    @staticmethod
    def _cycle_take(pool: List[int], k: int, cursor: int, rng: random.Random) -> Tuple[List[int], int]:
        out: List[int] = []
        n = len(pool)

        while len(out) < k:
            remain = n - cursor
            need = k - len(out)
            if remain >= need:
                out.extend(pool[cursor: cursor + need])
                cursor += need
            else:
                out.extend(pool[cursor:])
                rng.shuffle(pool)
                cursor = 0

        return out, cursor

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        minority_pool = self.minority_indices.copy()
        majority_pool = self.majority_indices.copy()
        rng.shuffle(minority_pool)
        rng.shuffle(majority_pool)

        minority_cursor = 0
        majority_cursor = 0

        for _ in range(self.num_batches):
            mn, minority_cursor = self._cycle_take(minority_pool, self.minority_per_batch, minority_cursor, rng)
            mj, majority_cursor = self._cycle_take(majority_pool, self.majority_per_batch, majority_cursor, rng)

            batch = mn + mj
            rng.shuffle(batch)
            yield batch


# ----------------------------
# graph ops
# ----------------------------

def build_graph_adj(
    x: torch.Tensor,
    mask: torch.Tensor,
    graph_type: str = "full",
    edge_weight_mode: str = "weighted",
    knn_k: int = 5,
    add_self_loop: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    x_norm = F.normalize(x, p=2, dim=-1, eps=eps)
    sim = torch.bmm(x_norm, x_norm.transpose(1, 2))
    sim = torch.clamp(sim, min=0.0)

    valid = mask.float()
    valid_2d = valid.unsqueeze(1) * valid.unsqueeze(2)
    sim = sim * valid_2d

    if graph_type == "full":
        if edge_weight_mode == "binary":
            adj = (sim > 0).float() * valid_2d
        else:
            adj = sim
    elif graph_type == "knn":
        B, N, _ = sim.shape
        adj = torch.zeros_like(sim)
        for b in range(B):
            idx = torch.where(mask[b])[0]
            n_valid = int(idx.numel())
            if n_valid == 0:
                continue
            if n_valid == 1:
                sub_adj = torch.zeros((1, 1), device=sim.device, dtype=sim.dtype)
            else:
                k = min(knn_k, n_valid - 1)
                sub = sim[b][idx][:, idx].clone()
                sub.fill_diagonal_(0.0)
                top_idx = torch.topk(sub, k=k, dim=-1).indices
                sub_mask = torch.zeros_like(sub)
                sub_mask.scatter_(1, top_idx, 1.0)
                sub_mask = torch.maximum(sub_mask, sub_mask.T)
                if edge_weight_mode == "binary":
                    sub_adj = sub_mask
                else:
                    sub_adj = sim[b][idx][:, idx] * sub_mask
            adj[b][idx[:, None], idx[None, :]] = sub_adj
    else:
        raise ValueError(f"unsupported graph_type: {graph_type}")

    if add_self_loop:
        eye = torch.eye(adj.shape[1], device=adj.device, dtype=adj.dtype).unsqueeze(0)
        adj = adj + eye * valid.unsqueeze(-1)

    deg = adj.sum(dim=-1)
    deg_inv_sqrt = torch.pow(deg.clamp_min(eps), -0.5)
    a_hat = deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(-2)
    a_hat = a_hat * valid_2d
    return a_hat


# ----------------------------
# model
# ----------------------------

class DenseGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, a_hat: Optional[torch.Tensor]) -> torch.Tensor:
        if a_hat is None:
            raise ValueError("GCN layer requires adjacency")
        h = torch.bmm(a_hat, x)
        h = self.linear(h)
        h = self.dropout(h)
        return h


class DenseGINLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0, train_eps: bool = True):
        super().__init__()
        if train_eps:
            self.eps = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("eps", torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, a_hat: Optional[torch.Tensor]) -> torch.Tensor:
        if a_hat is None:
            raise ValueError("GIN layer requires adjacency")
        agg = torch.bmm(a_hat, x)
        h = self.mlp((1.0 + self.eps) * x + agg)
        h = self.dropout(h)
        return h


class DenseSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, a_hat: Optional[torch.Tensor]) -> torch.Tensor:
        if a_hat is None:
            raise ValueError("GraphSAGE layer requires adjacency")
        agg = torch.bmm(a_hat, x)
        h = torch.cat([x, agg], dim=-1)
        h = self.linear(h)
        h = self.dropout(h)
        return h


class DenseGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0, negative_slope: float = 0.2):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(out_dim))
        self.att_dst = nn.Parameter(torch.empty(out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout)
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.att_dst.unsqueeze(0))

    def forward(self, x: torch.Tensor, a_hat: Optional[torch.Tensor]) -> torch.Tensor:
        if a_hat is None:
            raise ValueError("GAT layer requires adjacency")

        h = self.lin(x)
        alpha_src = torch.matmul(h, self.att_src)
        alpha_dst = torch.matmul(h, self.att_dst)
        e = alpha_src.unsqueeze(2) + alpha_dst.unsqueeze(1)
        e = F.leaky_relu(e, negative_slope=self.negative_slope)

        edge_mask = a_hat > 0
        e = e + torch.log(a_hat.clamp_min(1e-8))
        e = e.masked_fill(~edge_mask, float("-inf"))

        attn = torch.softmax(e, dim=-1)
        attn = torch.where(edge_mask, attn, torch.zeros_like(attn))
        attn = self.dropout(attn)

        out = torch.bmm(attn, h) + self.bias
        return out


class DenseMLPLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, a_hat: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.linear(x)
        h = self.dropout(h)
        return h


class AttentionReadout(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        scores = self.proj(x).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.where(mask, attn, torch.zeros_like(attn))
        g = torch.sum(attn.unsqueeze(-1) * x, dim=1)
        if return_attn:
            return g, attn, scores
        return g


class GatedAttentionReadout(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.tanh_proj = nn.Linear(in_dim, hidden_dim)
        self.sigmoid_proj = nn.Linear(in_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        gated = torch.tanh(self.tanh_proj(x)) * torch.sigmoid(self.sigmoid_proj(x))
        scores = self.score(gated).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.where(mask, attn, torch.zeros_like(attn))
        g = torch.sum(attn.unsqueeze(-1) * x, dim=1)
        if return_attn:
            return g, attn, scores
        return g


class MeanReadout(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        valid = mask.float().unsqueeze(-1)
        s = torch.sum(x * valid, dim=1)
        c = valid.sum(dim=1).clamp_min(1.0)
        g = s / c
        if return_attn:
            pseudo_attn = mask.float() / mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            return g, pseudo_attn, None
        return g


class MaxReadout(nn.Module):
    """Element-wise maximum over valid nodes."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        valid = mask.unsqueeze(-1)
        masked_x = x.masked_fill(~valid, float("-inf"))
        g, winning_nodes = masked_x.max(dim=1)
        has_valid = mask.any(dim=1, keepdim=True)
        g = torch.where(has_valid, g, torch.zeros_like(g))
        if return_attn:
            pseudo_attn = torch.zeros(
                x.shape[0], x.shape[1], device=x.device, dtype=x.dtype
            )
            contribution = torch.full_like(
                winning_nodes,
                fill_value=1.0 / max(int(x.shape[-1]), 1),
                dtype=x.dtype,
            )
            pseudo_attn.scatter_add_(1, winning_nodes, contribution)
            pseudo_attn = torch.where(mask, pseudo_attn, torch.zeros_like(pseudo_attn))
            pseudo_attn = torch.where(
                has_valid,
                pseudo_attn,
                torch.zeros_like(pseudo_attn),
            )
            return g, pseudo_attn, None
        return g


class MaxL2Readout(nn.Module):
    """Select the single valid node with the largest L2 norm."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        scores = torch.linalg.vector_norm(x, ord=2, dim=-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        selected = scores.argmax(dim=1)
        gather_index = selected.view(-1, 1, 1).expand(-1, 1, x.shape[-1])
        g = x.gather(dim=1, index=gather_index).squeeze(1)
        has_valid = mask.any(dim=1, keepdim=True)
        g = torch.where(has_valid, g, torch.zeros_like(g))
        if return_attn:
            pseudo_attn = F.one_hot(selected, num_classes=x.shape[1]).to(x.dtype)
            pseudo_attn = torch.where(mask, pseudo_attn, torch.zeros_like(pseudo_attn))
            pseudo_attn = torch.where(
                has_valid,
                pseudo_attn,
                torch.zeros_like(pseudo_attn),
            )
            return g, pseudo_attn, scores
        return g


class PatientGraphAblationModel(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 256,
        out_dim: int = 128,
        proj_dim: int = 128,
        dropout: float = 0.1,
        readout: str = "attention",
        gnn_type: str = "gcn",
        num_layers: int = 2,
        classifier: str = "prototype",
        num_classes: int = 2,
        graph_type: str = "full",
        edge_weight_mode: str = "weighted",
        knn_k: int = 5,
    ):
        super().__init__()

        self.gnn_type = gnn_type
        self.num_layers = num_layers
        self.classifier_type = classifier
        self.num_classes = num_classes
        self.graph_type = graph_type
        self.edge_weight_mode = edge_weight_mode
        self.knn_k = knn_k

        dims = [in_dim]
        if num_layers == 1:
            dims += [out_dim]
        elif num_layers == 2:
            dims += [hidden_dim, out_dim]
        elif num_layers == 3:
            dims += [hidden_dim, hidden_dim, out_dim]
        else:
            raise ValueError(f"unsupported num_layers: {num_layers}")

        layers = []
        norms = []
        for din, dout in zip(dims[:-1], dims[1:]):
            if gnn_type == "gcn":
                layers.append(DenseGCNLayer(din, dout, dropout=dropout))
            elif gnn_type == "gin":
                layers.append(DenseGINLayer(din, dout, dropout=dropout))
            elif gnn_type == "graphsage":
                layers.append(DenseSAGELayer(din, dout, dropout=dropout))
            elif gnn_type == "gat":
                layers.append(DenseGATLayer(din, dout, dropout=dropout))
            elif gnn_type == "nograph":
                layers.append(DenseMLPLayer(din, dout, dropout=dropout))
            else:
                raise ValueError(f"unsupported gnn_type: {gnn_type}")
            norms.append(nn.LayerNorm(dout))

        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(norms)

        if readout == "attention":
            self.readout = AttentionReadout(dims[-1], hidden_dim=min(128, dims[-1]))
        elif readout == "gated_attention":
            self.readout = GatedAttentionReadout(
                dims[-1], hidden_dim=min(128, dims[-1])
            )
        elif readout == "mean":
            self.readout = MeanReadout()
        elif readout == "max":
            self.readout = MaxReadout()
        elif readout == "max_l2":
            self.readout = MaxL2Readout()
        else:
            raise ValueError(f"unsupported readout: {readout}")

        self.projector = nn.Sequential(
            nn.Linear(dims[-1], dims[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(dims[-1], proj_dim),
        )

        if classifier == "prototype":
            self.classifier_head = None
        elif classifier == "linear":
            self.classifier_head = nn.Linear(dims[-1], num_classes)
        elif classifier == "mlp":
            self.classifier_head = nn.Sequential(
                nn.Linear(dims[-1], dims[-1]),
                nn.ReLU(inplace=True),
                nn.Linear(dims[-1], num_classes),
            )
        else:
            raise ValueError(f"unsupported classifier: {classifier}")

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False) -> Dict[str, torch.Tensor]:
        if self.gnn_type in ["gcn", "gin", "graphsage", "gat"]:
            a_hat = build_graph_adj(
                x=x,
                mask=mask,
                graph_type=self.graph_type,
                edge_weight_mode=self.edge_weight_mode,
                knn_k=self.knn_k,
                add_self_loop=True,
            )
        else:
            a_hat = None

        h = x
        for layer, norm in zip(self.layers, self.norms):
            h = layer(h, a_hat)
            h = norm(h)
            h = F.relu(h, inplace=True)

        if return_attn:
            g, attn, raw_scores = self.readout(h, mask, return_attn=True)
        else:
            g = self.readout(h, mask, return_attn=False)
            attn, raw_scores = None, None

        z = self.projector(g)
        z = F.normalize(z, p=2, dim=-1)

        logits = None
        if self.classifier_head is not None:
            logits = self.classifier_head(g)

        return {
            "node_embeddings": h,
            "g": g,
            "z": z,
            "logits": logits,
            "attn": attn,
            "attn_scores": raw_scores,
        }


# ----------------------------
# loss
# ----------------------------

def supervised_contrastive_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    device = z.device
    bsz = z.shape[0]

    sim = torch.matmul(z, z.T) / temperature
    logits_mask = ~torch.eye(bsz, dtype=torch.bool, device=device)
    sim = sim.masked_fill(~logits_mask, float("-inf"))

    labels = labels.contiguous().view(-1, 1)
    pos_mask = (labels == labels.T) & logits_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    pos_count = pos_mask.sum(dim=1)
    valid_anchor = pos_count > 0
    if not valid_anchor.any():
        return torch.zeros((), device=device, dtype=z.dtype, requires_grad=True)

    mean_log_prob_pos = (
        log_prob.masked_fill(~pos_mask, 0.0).sum(dim=1) / pos_count.clamp_min(1)
    )
    loss = -mean_log_prob_pos[valid_anchor].mean()
    return loss


def classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, labels)


def weighted_bce_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight_ulcer: float) -> torch.Tensor:
    num_classes = logits.shape[1]
    targets = F.one_hot(labels, num_classes=num_classes).float()
    pos_weight = torch.ones(num_classes, device=logits.device, dtype=logits.dtype)
    if num_classes >= 2:
        pos_weight[1] = float(pos_weight_ulcer)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)


def compute_total_loss(
    out: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    loss_type: str,
    temperature: float,
    ce_weight: float,
    bce_weight: float,
    supcon_weight: float,
    bce_pos_weight: float,
) -> Dict[str, torch.Tensor]:
    total = torch.zeros((), device=labels.device)
    loss_dict: Dict[str, torch.Tensor] = {}

    if loss_type in ["supcon", "supcon_ce", "supcon_bce"]:
        supcon = supervised_contrastive_loss(out["z"], labels, temperature=temperature)
        total = total + supcon_weight * supcon
        loss_dict["supcon_loss"] = supcon.detach()

    if loss_type in ["ce", "supcon_ce"]:
        if out["logits"] is None:
            raise ValueError("classifier head is required for CE-based loss")
        ce = classification_loss(out["logits"], labels)
        total = total + ce_weight * ce
        loss_dict["ce_loss"] = ce.detach()

    if loss_type in ["bce", "supcon_bce"]:
        if out["logits"] is None:
            raise ValueError("classifier head is required for BCE-based loss")
        bce = weighted_bce_loss(out["logits"], labels, pos_weight_ulcer=bce_pos_weight)
        total = total + bce_weight * bce
        loss_dict["bce_loss"] = bce.detach()

    loss_dict["total_loss"] = total
    return loss_dict

# ----------------------------
# eval
# ----------------------------

@torch.no_grad()
def encode_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool
) -> Tuple[np.ndarray, np.ndarray, List[str], Optional[np.ndarray]]:
    model.eval()
    all_z: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_pid: List[str] = []
    all_logits: List[np.ndarray] = []

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        labels = batch["labels"].cpu().numpy()

        if use_amp:
            with torch.cuda.amp.autocast():
                out = model(x, mask)
        else:
            out = model(x, mask)

        z = out["z"].detach().float().cpu().numpy()
        all_z.append(z)
        all_y.append(labels)
        all_pid.extend(batch["patient_ids"])

        if out["logits"] is not None:
            all_logits.append(out["logits"].detach().float().cpu().numpy())

    z = np.concatenate(all_z, axis=0)
    y = np.concatenate(all_y, axis=0)
    logits = None
    if len(all_logits) > 0:
        logits = np.concatenate(all_logits, axis=0)

    return z, y, all_pid, logits


def compute_class_prototypes(z: np.ndarray, y: np.ndarray, num_classes: int = 2) -> np.ndarray:
    prots = []
    for c in range(num_classes):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            raise ValueError(f"class {c} has no samples for prototype computation")
        v = z[idx].mean(axis=0)
        v = v / max(np.linalg.norm(v), 1e-12)
        prots.append(v)
    return np.stack(prots, axis=0)


def predict_by_prototypes(z: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    sims = z @ prototypes.T
    return sims.argmax(axis=1)


def predict_by_classifier_head(logits: np.ndarray) -> np.ndarray:
    return logits.argmax(axis=1)


def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    split_name: str,
    classifier_type: str,
    prototypes: Optional[np.ndarray] = None,
) -> Dict:
    z, y_true, pids, logits = encode_dataset(model, loader, device, use_amp)

    if classifier_type == "prototype":
        if prototypes is None:
            raise ValueError("prototypes must be provided for prototype classifier")
        y_pred = predict_by_prototypes(z, prototypes)
    else:
        if logits is None:
            raise ValueError("logits must not be None for classifier head evaluation")
        y_pred = predict_by_classifier_head(logits)

    bacc = balanced_accuracy_from_preds(y_true, y_pred)
    precision, recall = binary_precision_recall(y_true, y_pred, pos_label=1)
    specificity, f1 = binary_specificity_f1(y_true, y_pred, pos_label=1)
    cm = confusion_matrix_2x2(y_true, y_pred)
    
    return {
        "split": split_name,
        "num_patients": int(len(y_true)),
        "bacc": float(bacc),
        "precision_ulcer": float(precision),
        "recall_ulcer": float(recall),
        "specificity": float(specificity),
        "f1_ulcer": float(f1),
        "confusion_matrix_2x2": cm,
    }


# ----------------------------
# train
# ----------------------------

def make_loaders(
    cache_root: Path,
    batch_size: int,
    minority_per_batch: int,
    num_workers: int,
    seed: int,
    epoch_reference_minority: Optional[int] = None,
):
    cache = load_cache(cache_root)

    train_items = build_patient_items(cache, "train")
    val_items = build_patient_items(cache, "val")
    test_items = build_patient_items(cache, "test")

    train_ds = PatientGraphDataset(train_items)
    val_ds = PatientGraphDataset(val_items)
    test_ds = PatientGraphDataset(test_items)

    batch_sampler = BalancedPatientBatchSampler(
        labels=train_ds.labels,
        batch_size=batch_size,
        minority_label=1,
        minority_per_batch=minority_per_batch,
        drop_last=True,
        seed=seed,
        epoch_reference_minority=epoch_reference_minority,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=PatientGraphDataset.collate_fn,
    )

    train_eval_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=PatientGraphDataset.collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=PatientGraphDataset.collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=PatientGraphDataset.collate_fn,
    )

    return train_ds, val_ds, test_ds, train_loader, train_eval_loader, val_loader, test_loader, batch_sampler


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    batch_sampler: BalancedPatientBatchSampler,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    temperature: float,
    use_amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    loss_type: str,
    ce_weight: float,
    bce_weight: float,
    supcon_weight: float,
    bce_pos_weight: float,
) -> Dict:
    model.train()
    batch_sampler.set_epoch(epoch)

    total_loss = 0.0
    total_batches = 0
    running_supcon = 0.0
    running_ce = 0.0
    running_bce = 0.0

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            assert scaler is not None
            with torch.cuda.amp.autocast():
                out = model(x, mask)
                loss_dict = compute_total_loss(
                    out=out,
                    labels=labels,
                    loss_type=loss_type,
                    temperature=temperature,
                    ce_weight=ce_weight,
                    bce_weight=bce_weight,
                    supcon_weight=supcon_weight,
                    bce_pos_weight=bce_pos_weight,
                )
                loss = loss_dict["total_loss"]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(x, mask)
            loss_dict = compute_total_loss(
                out=out,
                labels=labels,
                loss_type=loss_type,
                temperature=temperature,
                ce_weight=ce_weight,
                bce_weight=bce_weight,
                supcon_weight=supcon_weight,
                bce_pos_weight=bce_pos_weight,
            )
            loss = loss_dict["total_loss"]
            loss.backward()
            optimizer.step()

        total_loss += float(loss.detach().item())
        total_batches += 1

        if "supcon_loss" in loss_dict:
            running_supcon += float(loss_dict["supcon_loss"].item())
        if "ce_loss" in loss_dict:
            running_ce += float(loss_dict["ce_loss"].item())
        if "bce_loss" in loss_dict:
            running_bce += float(loss_dict["bce_loss"].item())

    return {
        "loss": total_loss / max(total_batches, 1),
        "supcon_loss": running_supcon / max(total_batches, 1),
        "ce_loss": running_ce / max(total_batches, 1),
        "bce_loss": running_bce / max(total_batches, 1),
        "num_batches": total_batches,
    }


# ----------------------------
# explainability
# ----------------------------

def forward_single_patient(
    model: nn.Module,
    item: PatientGraphItem,
    device: torch.device,
    use_amp: bool,
    return_attn: bool = False,
) -> Dict[str, torch.Tensor]:
    x = item.x.unsqueeze(0).to(device)
    mask = torch.ones((1, item.x.shape[0]), dtype=torch.bool, device=device)

    model.eval()
    with torch.no_grad():
        if use_amp:
            with torch.cuda.amp.autocast():
                out = model(x, mask, return_attn=return_attn)
        else:
            out = model(x, mask, return_attn=return_attn)
    return out


def compute_ulcer_score(
    out: Dict[str, torch.Tensor],
    classifier_type: str,
    prototypes: Optional[np.ndarray],
    device: torch.device,
) -> Tuple[float, int]:
    if classifier_type == "prototype":
        if prototypes is None:
            raise ValueError("prototypes required for prototype scoring")
        proto_t = torch.from_numpy(prototypes.astype(np.float32)).to(device)
        z = out["z"]
        sims = torch.matmul(z, proto_t.T).squeeze(0)
        score = float((sims[1] - sims[0]).item())
        pred = int(torch.argmax(sims).item())
        return score, pred
    else:
        logits = out["logits"].squeeze(0)
        score = float((logits[1] - logits[0]).item())
        pred = int(torch.argmax(logits).item())
        return score, pred


def explain_patient(
    model: nn.Module,
    item: PatientGraphItem,
    device: torch.device,
    use_amp: bool,
    classifier_type: str,
    prototypes: Optional[np.ndarray],
    topk: int,
) -> Dict:
    full_out = forward_single_patient(model, item, device, use_amp, return_attn=True)
    full_score, pred = compute_ulcer_score(full_out, classifier_type, prototypes, device)

    n = int(item.x.shape[0])

    if full_out["attn"] is not None:
        attn = full_out["attn"].squeeze(0).detach().float().cpu().numpy()
    else:
        attn = np.ones(n, dtype=np.float32) / max(n, 1)

    attn_rank = np.argsort(-attn)
    topk_attn_idx = attn_rank[:min(topk, n)]

    deltas = np.full(n, np.nan, dtype=np.float32)
    if n >= 2:
        for j in range(n):
            keep_idx = [k for k in range(n) if k != j]
            x_minus = item.x[keep_idx]
            item_minus = PatientGraphItem(
                patient_id=item.patient_id,
                label=item.label,
                split=item.split,
                x=x_minus,
                image_names=[item.image_names[k] for k in keep_idx],
                image_paths=[item.image_paths[k] for k in keep_idx],
            )
            minus_out = forward_single_patient(model, item_minus, device, use_amp, return_attn=False)
            minus_score, _ = compute_ulcer_score(minus_out, classifier_type, prototypes, device)
            deltas[j] = full_score - minus_score

    delta_rank = np.argsort(-np.nan_to_num(deltas, nan=-1e12))
    topk_delta_idx = delta_rank[:min(topk, n)]

    rows = []
    for j in range(n):
        rows.append({
            "patient_id": item.patient_id,
            "true_label": int(item.label),
            "pred_label": int(pred),
            "image_index": j,
            "image_name": item.image_names[j],
            "image_path": item.image_paths[j],
            "attention_weight": float(attn[j]),
            "leave_one_out_delta": float(deltas[j]) if not np.isnan(deltas[j]) else "",
            "attn_rank": int(np.where(attn_rank == j)[0][0]) + 1,
            "delta_rank": int(np.where(delta_rank == j)[0][0]) + 1,
        })

    summary = {
        "patient_id": item.patient_id,
        "split": item.split,
        "true_label": int(item.label),
        "pred_label": int(pred),
        "ulcer_score": float(full_score),
        "topk_by_attention": [
            {
                "rank": r + 1,
                "image_index": int(idx),
                "image_name": item.image_names[idx],
                "image_path": item.image_paths[idx],
                "attention_weight": float(attn[idx]),
            }
            for r, idx in enumerate(topk_attn_idx.tolist())
        ],
        "topk_by_leave_one_out": [
            {
                "rank": r + 1,
                "image_index": int(idx),
                "image_name": item.image_names[idx],
                "image_path": item.image_paths[idx],
                "leave_one_out_delta": float(deltas[idx]) if not np.isnan(deltas[idx]) else None,
            }
            for r, idx in enumerate(topk_delta_idx.tolist())
        ],
    }
    return {"summary": summary, "rows": rows}


def save_explanations_for_split(
    model: nn.Module,
    dataset: PatientGraphDataset,
    split_name: str,
    out_root: Path,
    device: torch.device,
    use_amp: bool,
    classifier_type: str,
    prototypes: Optional[np.ndarray],
    topk: int,
    only_pred_ulcer: bool = True,
) -> None:
    explain_root = out_root / "explain" / split_name
    ensure_dir(explain_root)

    for item in dataset.items:
        result = explain_patient(
            model=model,
            item=item,
            device=device,
            use_amp=use_amp,
            classifier_type=classifier_type,
            prototypes=prototypes,
            topk=topk,
        )
        summary = result["summary"]
        rows = result["rows"]

        if only_pred_ulcer and int(summary["pred_label"]) != 1:
            continue

        patient_dir = explain_root / str(item.patient_id)
        ensure_dir(patient_dir)

        with open(patient_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        with open(patient_dir / "node_scores.csv", "w", newline="", encoding="utf-8-sig") as f:
            fieldnames = [
                "patient_id",
                "true_label",
                "pred_label",
                "image_index",
                "image_name",
                "image_path",
                "attention_weight",
                "leave_one_out_delta",
                "attn_rank",
                "delta_rank",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)


# ----------------------------
# main
# ----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--minority-per-batch", type=int, default=4)
    parser.add_argument(
        "--epoch-reference-minority",
        type=int,
        default=None,
        help="Minority count in the reference batch used to compute batches per epoch.",
    )
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--out-dim", type=int, default=128)
    parser.add_argument("--proj-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--in-dim",
        type=int,
        default=None,
        help="输入特征维度；默认从cache-root/features.npy自动读取。",
    )

    parser.add_argument("--gnn-type", type=str, default="gcn",
                        choices=["gcn", "gin", "graphsage", "gat", "nograph"])
    parser.add_argument("--num-layers", type=int, default=2, choices=[1, 2, 3])

    parser.add_argument("--graph-type", type=str, default="full", choices=["full", "knn"])
    parser.add_argument("--edge-weight-mode", type=str, default="weighted", choices=["weighted", "binary"])
    parser.add_argument("--knn-k", type=int, default=5)

    parser.add_argument(
        "--readout",
        type=str,
        default="attention",
        choices=["mean", "max", "max_l2", "attention", "gated_attention"],
    )

    parser.add_argument("--classifier", type=str, default="prototype", choices=["prototype", "linear", "mlp"])
    parser.add_argument("--loss-type", type=str, default="supcon", choices=["supcon", "ce", "bce", "supcon_ce", "supcon_bce"])
    parser.add_argument("--bce-weight", type=float, default=10.0)
    parser.add_argument("--ce-weight", type=float, default=10.0)
    parser.add_argument("--supcon-weight", type=float, default=1.0)
    parser.add_argument("--bce-pos-weight", type=float, default=3.0)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--run-explain", action="store_true")
    parser.add_argument("--explain-splits", type=str, default="val,test")
    parser.add_argument("--explain-topk", type=int, default=5)
    parser.add_argument("--explain-all-patients", action="store_true")

    args = parser.parse_args()

    if args.classifier == "prototype" and args.loss_type != "supcon":
        raise ValueError("prototype classifier only supports loss_type='supcon'")
    if args.classifier != "prototype" and args.loss_type == "supcon":
        raise ValueError("classifier head with loss_type='supcon' is not supported; use 'ce', 'bce', 'supcon_ce' or 'supcon_bce'")
    set_seed(args.seed)

    cache_root = Path(args.cache_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    ensure_dir(out_root)

    features_path = cache_root / "features.npy"
    if not features_path.is_file():
        raise FileNotFoundError(f"features.npy not found: {features_path}")
    feature_array = np.load(features_path, mmap_mode="r")
    if feature_array.ndim != 2:
        raise ValueError(
            f"features.npy must be a 2D array, got shape={feature_array.shape}"
        )
    detected_in_dim = int(feature_array.shape[1])
    if args.in_dim is not None and int(args.in_dim) != detected_in_dim:
        raise ValueError(
            f"--in-dim={args.in_dim} does not match features.npy dimension "
            f"{detected_in_dim}"
        )
    resolved_in_dim = detected_in_dim

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    train_ds, val_ds, test_ds, train_loader, train_eval_loader, val_loader, test_loader, batch_sampler = make_loaders(
        cache_root=cache_root,
        batch_size=args.batch_size,
        minority_per_batch=args.minority_per_batch,
        num_workers=args.num_workers,
        seed=args.seed,
        epoch_reference_minority=args.epoch_reference_minority,
    )

    model = PatientGraphAblationModel(
        in_dim=resolved_in_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        readout=args.readout,
        gnn_type=args.gnn_type,
        num_layers=args.num_layers,
        classifier=args.classifier,
        num_classes=2,
        graph_type=args.graph_type,
        edge_weight_mode=args.edge_weight_mode,
        knn_k=args.knn_k,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    config = vars(args).copy()
    config["in_dim_resolved"] = resolved_in_dim
    config["num_images"] = int(feature_array.shape[0])
    config["device_resolved"] = str(device)
    config["use_amp"] = use_amp
    config["majority_per_batch"] = batch_sampler.majority_per_batch
    config["train_batches_per_epoch"] = len(train_loader)
    config["train_num_patients"] = len(train_ds)
    config["val_num_patients"] = len(val_ds)
    config["test_num_patients"] = len(test_ds)
    with open(out_root / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    best_val_bacc = -1.0
    best_epoch = -1
    best_state = None
    history: List[Dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            batch_sampler=batch_sampler,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            temperature=args.temperature,
            use_amp=use_amp,
            scaler=scaler,
            loss_type=args.loss_type,
            ce_weight=args.ce_weight,
            bce_weight=args.bce_weight,
            supcon_weight=args.supcon_weight,
            bce_pos_weight=args.bce_pos_weight,
        )

        if args.classifier == "prototype":
            train_z, train_y, _, _ = encode_dataset(model, train_eval_loader, device, use_amp)
            prototypes = compute_class_prototypes(train_z, train_y, num_classes=2)
        else:
            prototypes = None

        train_eval = evaluate_split(
            model=model,
            loader=train_eval_loader,
            device=device,
            use_amp=use_amp,
            split_name="train",
            classifier_type=args.classifier,
            prototypes=prototypes,
        )
        val_eval = evaluate_split(
            model=model,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
            split_name="val",
            classifier_type=args.classifier,
            prototypes=prototypes,
        )
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_supcon_loss": train_stats.get("supcon_loss", 0.0),
            "train_ce_loss": train_stats.get("ce_loss", 0.0),
            "train_bce_loss": train_stats.get("bce_loss", 0.0),
            "train_bacc": train_eval["bacc"],
            "val_bacc": val_eval["bacc"],
            "elapsed_sec": elapsed,
        }
        
        history.append(row)

        print(
            f"[epoch {epoch:03d}] "
            f"loss={train_stats['loss']:.4f} | "
            f"supcon={train_stats.get('supcon_loss', 0.0):.4f} | "
            f"ce={train_stats.get('ce_loss', 0.0):.4f} | "
            f"bce={train_stats.get('bce_loss', 0.0):.4f} | "
            f"train_bacc={train_eval['bacc']:.4f} | "
            f"val_bacc={val_eval['bacc']:.4f} | "
            f"val_prec={val_eval['precision_ulcer']:.4f} | "
            f"val_rec={val_eval['recall_ulcer']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        if val_eval["bacc"] > best_val_bacc:
            best_val_bacc = val_eval["bacc"]
            best_epoch = epoch
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.state_dict().items()
            }
                
        write_history_csv(out_root / "history.csv", history)

    if best_state is None:
        raise RuntimeError("No best model state was recorded")

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    if args.classifier == "prototype":
        train_z, train_y, _, _ = encode_dataset(model, train_eval_loader, device, use_amp)
        best_prototypes = compute_class_prototypes(train_z, train_y, num_classes=2)
    else:
        best_prototypes = None

    best_train_eval = evaluate_split(
        model=model,
        loader=train_eval_loader,
        device=device,
        use_amp=use_amp,
        split_name="train",
        classifier_type=args.classifier,
        prototypes=best_prototypes,
    )
    best_val_eval = evaluate_split(
        model=model,
        loader=val_loader,
        device=device,
        use_amp=use_amp,
        split_name="val",
        classifier_type=args.classifier,
        prototypes=best_prototypes,
    )
    test_eval = evaluate_split(
        model=model,
        loader=test_loader,
        device=device,
        use_amp=use_amp,
        split_name="test",
        classifier_type=args.classifier,
        prototypes=best_prototypes,
    )

    with open(out_root / "best_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "best_epoch": best_epoch,
                "best_val_bacc": best_val_bacc,
                "train_eval": best_train_eval,
                "val_eval": best_val_eval,
                "test_eval": test_eval,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    if args.run_explain:
        prototypes = best_prototypes

        explain_splits = [x.strip() for x in args.explain_splits.split(",") if x.strip()]
        for split_name in explain_splits:
            if split_name == "val":
                ds = val_ds
            elif split_name == "test":
                ds = test_ds
            elif split_name == "train":
                ds = train_ds
            else:
                continue

            save_explanations_for_split(
                model=model,
                dataset=ds,
                split_name=split_name,
                out_root=out_root,
                device=device,
                use_amp=use_amp,
                classifier_type=args.classifier,
                prototypes=prototypes,
                topk=args.explain_topk,
                only_pred_ulcer=(not args.explain_all_patients),
            )

    print(
        f"[done] best_epoch={best_epoch}, "
        f"best_val_bacc={best_val_bacc:.4f}, "
        f"test_bacc={test_eval['bacc']:.4f}"
    )
    print(f"[saved] {out_root}")

    del best_state
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
