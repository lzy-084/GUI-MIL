from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_graph_adj(
    x: torch.Tensor,
    mask: torch.Tensor,
    graph_type: str = "knn",
    edge_weight_mode: str = "weighted",
    knn_k: int = 5,
    add_self_loop: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    x_norm = F.normalize(x, p=2, dim=-1, eps=eps)
    sim = torch.bmm(x_norm, x_norm.transpose(1, 2)).clamp_min(0.0)
    valid = mask.float()
    valid_2d = valid.unsqueeze(1) * valid.unsqueeze(2)
    sim = sim * valid_2d

    if graph_type == "full":
        adj = (sim > 0).float() * valid_2d if edge_weight_mode == "binary" else sim
    elif graph_type == "knn":
        batch_size, _, _ = sim.shape
        adj = torch.zeros_like(sim)
        for batch_index in range(batch_size):
            indices = torch.where(mask[batch_index])[0]
            num_valid = int(indices.numel())
            if num_valid == 0:
                continue
            if num_valid == 1:
                sub_adj = torch.zeros((1, 1), device=sim.device, dtype=sim.dtype)
            else:
                effective_k = min(int(knn_k), num_valid - 1)
                sub = sim[batch_index][indices][:, indices].clone()
                sub.fill_diagonal_(0.0)
                top_indices = torch.topk(sub, k=effective_k, dim=-1).indices
                sub_mask = torch.zeros_like(sub)
                sub_mask.scatter_(1, top_indices, 1.0)
                sub_mask = torch.maximum(sub_mask, sub_mask.T)
                if edge_weight_mode == "binary":
                    sub_adj = sub_mask
                elif edge_weight_mode == "weighted":
                    sub_adj = sim[batch_index][indices][:, indices] * sub_mask
                else:
                    raise ValueError(f"Unsupported edge_weight_mode: {edge_weight_mode}")
            adj[batch_index][indices[:, None], indices[None, :]] = sub_adj
    else:
        raise ValueError(f"Unsupported graph_type: {graph_type}")

    if add_self_loop:
        eye = torch.eye(adj.shape[1], device=adj.device, dtype=adj.dtype).unsqueeze(0)
        adj = adj + eye * valid.unsqueeze(-1)
    degree = adj.sum(dim=-1)
    degree_inv_sqrt = degree.clamp_min(eps).pow(-0.5)
    normalized = degree_inv_sqrt.unsqueeze(-1) * adj * degree_inv_sqrt.unsqueeze(-2)
    return normalized * valid_2d


class DenseSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        aggregate = torch.bmm(adjacency, x)
        return self.dropout(self.linear(torch.cat([x, aggregate], dim=-1)))


class AttentionReadout(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        raw_scores = self.proj(x).squeeze(-1)
        raw_scores = raw_scores.masked_fill(~mask, float("-inf"))
        attention = torch.softmax(raw_scores, dim=-1)
        attention = torch.where(mask, attention, torch.zeros_like(attention))
        patient_embedding = torch.sum(attention.unsqueeze(-1) * x, dim=1)
        if return_attn:
            return patient_embedding, attention, raw_scores
        return patient_embedding


class PatientGraphModel(nn.Module):
    """State-dict-compatible GraphSAGE-L3 + attention + MLP model."""

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 256,
        out_dim: int = 128,
        proj_dim: int = 128,
        dropout: float = 0.1,
        num_layers: int = 3,
        graph_type: str = "knn",
        edge_weight_mode: str = "weighted",
        knn_k: int = 5,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        if num_layers not in (1, 2, 3):
            raise ValueError(f"Unsupported num_layers: {num_layers}")
        dims = [in_dim]
        if num_layers == 1:
            dims += [out_dim]
        elif num_layers == 2:
            dims += [hidden_dim, out_dim]
        else:
            dims += [hidden_dim, hidden_dim, out_dim]

        self.graph_type = graph_type
        self.edge_weight_mode = edge_weight_mode
        self.knn_k = int(knn_k)
        self.layers = nn.ModuleList(
            DenseSAGELayer(din, dout, dropout=dropout)
            for din, dout in zip(dims[:-1], dims[1:])
        )
        self.norms = nn.ModuleList(nn.LayerNorm(dout) for dout in dims[1:])
        self.readout = AttentionReadout(dims[-1], hidden_dim=min(128, dims[-1]))
        self.projector = nn.Sequential(
            nn.Linear(dims[-1], dims[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(dims[-1], proj_dim),
        )
        self.classifier_head = nn.Sequential(
            nn.Linear(dims[-1], dims[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(dims[-1], num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_attn: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        adjacency = build_graph_adj(
            x=x,
            mask=mask,
            graph_type=self.graph_type,
            edge_weight_mode=self.edge_weight_mode,
            knn_k=self.knn_k,
            add_self_loop=True,
        )
        hidden = x
        for layer, norm in zip(self.layers, self.norms):
            hidden = F.relu(norm(layer(hidden, adjacency)), inplace=True)

        if return_attn:
            patient_embedding, attention, attention_scores = self.readout(
                hidden, mask, return_attn=True
            )
        else:
            patient_embedding = self.readout(hidden, mask, return_attn=False)
            attention = None
            attention_scores = None
        projection = F.normalize(self.projector(patient_embedding), p=2, dim=-1)
        logits = self.classifier_head(patient_embedding)
        return {
            "node_embeddings": hidden,
            "g": patient_embedding,
            "z": projection,
            "logits": logits,
            "attn": attention,
            "attn_scores": attention_scores,
        }
