#!/usr/bin/env python3
"""Joint USFM and best-architecture GraphSAGE fine-tuning from a frozen-model checkpoint.
Requires the original USFM repository and PyTorch >= 2.0; no MILLI dependency.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random, sys, time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional, Union
from collections import Counter
from contextlib import nullcontext
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.checkpoint import checkpoint

@dataclass
class PatientImageItem:
    patient_id: str
    label: int
    split: str
    image_names: List[str]
    image_paths: List[str]


def load_cache_meta(cache_root: Path) -> Dict[str, np.ndarray]:
    cache_root = cache_root.resolve()
    data = {
        "labels": np.load(cache_root / "labels.npy"),
        "splits": np.load(cache_root / "splits.npy", allow_pickle=True),
        "patients": np.load(cache_root / "patients.npy", allow_pickle=True),
        "image_names": np.load(cache_root / "image_names.npy", allow_pickle=True),
        "image_paths": np.load(cache_root / "image_paths.npy", allow_pickle=True),
    }
    n = len(data["labels"])
    for k in ["splits", "patients", "image_names", "image_paths"]:
        if len(data[k]) != n:
            raise ValueError(f"cache length mismatch: {k} has len={len(data[k])}, labels has n={n}")
    return data


def build_patient_image_items(cache: Dict[str, np.ndarray], split: str) -> List[PatientImageItem]:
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

    items: List[PatientImageItem] = []
    for pid in sorted(groups.keys()):
        idxs = groups[pid]
        y = int(labels[idxs[0]])
        names = [str(image_names[i]) for i in idxs]
        paths = [str(image_paths[i]) for i in idxs]
        items.append(
            PatientImageItem(
                patient_id=pid,
                label=y,
                split=split,
                image_names=names,
                image_paths=paths,
            )
        )
    return items


class PatientImageGraphDataset(Dataset):
    def __init__(
        self,
        items: List[PatientImageItem],
        transform,
        max_images_per_patient: int = 0,
        train_mode: bool = False,
    ):
        self.items = items
        self.labels = [int(x.label) for x in items]
        self.patient_ids = [x.patient_id for x in items]
        self.transform = transform
        self.max_images_per_patient = int(max_images_per_patient)
        self.train_mode = bool(train_mode)

    def __len__(self) -> int:
        return len(self.items)

    def _load_one_image(self, path: str) -> torch.Tensor:
        with Image.open(path) as source:
            img = source.convert("RGB")
        return self.transform(img)

    def _select_indices(self, n: int, force_eval: bool = False) -> List[int]:
        if self.max_images_per_patient <= 0 or n <= self.max_images_per_patient:
            return list(range(n))

        if self.train_mode and not force_eval:
            idx = np.random.choice(n, size=self.max_images_per_patient, replace=False)
            return sorted(idx.tolist())

        step = n / self.max_images_per_patient
        idx = [min(int(i * step), n - 1) for i in range(self.max_images_per_patient)]
        uniq = []
        seen = set()
        for x in idx:
            if x not in seen:
                uniq.append(x)
                seen.add(x)
        cur = 0
        while len(uniq) < self.max_images_per_patient:
            if cur not in seen:
                uniq.append(cur)
                seen.add(cur)
            cur += 1
        return sorted(uniq[: self.max_images_per_patient])

    def materialize_item(
        self,
        item_or_idx: Union[int, PatientImageItem],
        force_eval: bool = False,
        selected_indices: Optional[List[int]] = None,
    ) -> Dict:
        item = self.items[item_or_idx] if isinstance(item_or_idx, int) else item_or_idx

        if selected_indices is None:
            keep = self._select_indices(len(item.image_paths), force_eval=force_eval)
        else:
            keep = list(selected_indices)

        image_names = [item.image_names[k] for k in keep]
        image_paths = [item.image_paths[k] for k in keep]
        images = torch.stack([self._load_one_image(p) for p in image_paths], dim=0)

        return {
            "patient_id": item.patient_id,
            "label": item.label,
            "images": images,
            "image_names": image_names,
            "image_paths": image_paths,
        }

    def __getitem__(self, idx: int) -> Dict:
        return self.materialize_item(idx, force_eval=False)

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        bsz = len(batch)
        c, h, w = batch[0]["images"].shape[1:]
        n_max = max(int(x["images"].shape[0]) for x in batch)

        images_pad = torch.zeros(bsz, n_max, c, h, w, dtype=torch.float32)
        mask = torch.zeros(bsz, n_max, dtype=torch.bool)
        labels = torch.zeros(bsz, dtype=torch.long)
        patient_ids: List[str] = []
        image_names: List[List[str]] = []
        image_paths: List[List[str]] = []

        for i, rec in enumerate(batch):
            imgs = rec["images"]
            n_i = imgs.shape[0]
            images_pad[i, :n_i] = imgs
            mask[i, :n_i] = True
            labels[i] = int(rec["label"])
            patient_ids.append(rec["patient_id"])
            image_names.append(list(rec["image_names"]))
            image_paths.append(list(rec["image_paths"]))

        return {
            "images": images_pad,   # [B, N, C, H, W]
            "mask": mask,           # [B, N]
            "labels": labels,       # [B]
            "patient_ids": patient_ids,
            "image_names": image_names,
            "image_paths": image_paths,
        }


class BalancedPatientBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        labels: Sequence[int],
        batch_size: int,
        minority_label: int = 1,
        minority_per_batch: int = 4,
        drop_last: bool = True,
        seed: int = 2026,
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

        if self.drop_last:
            self.num_batches = len(self.majority_indices) // self.majority_per_batch
        else:
            self.num_batches = math.ceil(len(self.majority_indices) / self.majority_per_batch)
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
                out.extend(pool[cursor : cursor + need])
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


class PatientGraphHead(nn.Module):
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
            if gnn_type != "graphsage":
                raise ValueError("Only GraphSAGE is supported")
            layers.append(DenseSAGELayer(din, dout, dropout=dropout))
            norms.append(nn.LayerNorm(dout))

        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(norms)

        if readout != "attention" or classifier != "mlp":
            raise ValueError("Only attention readout and MLP classifier are supported")
        self.readout = AttentionReadout(dims[-1], hidden_dim=min(128, dims[-1]))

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
            with torch.autocast(device_type=x.device.type, enabled=False):
                a_hat = build_graph_adj(
                    x=x.float(),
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
    from omegaconf import open_dict
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(version_base="1.2", config_dir=str(configs_dir)):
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
    interp = interp_map.get(str(interpolation).lower(), transforms.InterpolationMode.BICUBIC)

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=interp),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def save_checkpoint(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def load_checkpoint(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed); random.seed(seed)


def audited_items(cache_root):
    cache = load_cache_meta(cache_root)
    if not len(cache['labels']):
        raise ValueError('Empty dataset')
    patients = {}
    path_splits = {}
    for y, sp, pid, path in zip(cache['labels'], cache['splits'], cache['patients'], cache['image_paths']):
        y, sp, pid = int(y), str(sp), str(pid)
        if y not in (0, 1) or sp not in ('train', 'val', 'test') or not pid:
            raise ValueError(f'Invalid label/split/patient: {y}, {sp}, {pid}')
        if pid in patients and patients[pid] != (sp, y):
            raise ValueError(f'Patient label/split inconsistency: {pid}')
        patients[pid] = (sp, y)
        path = str(Path(str(path)).expanduser().resolve())
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        if path in path_splits and path_splits[path] != sp:
            raise ValueError(f'Image path crosses splits: {path}')
        path_splits[path] = sp
    # Preserve row order and all images, including any duplicates already in the official split.
    cache['image_paths'] = np.asarray([str(Path(str(p)).expanduser().resolve()) for p in cache['image_paths']])
    items = {sp: build_patient_image_items(cache, sp) for sp in ('train', 'val', 'test')}
    audit = {}
    for sp, bags in items.items():
        counts = Counter(b.label for b in bags)
        if set(counts) != {0, 1}:
            raise ValueError(f'{sp} must contain both classes')
        audit[sp] = dict(num_patients=len(bags), gastritis_patients=counts[0], ulcer_patients=counts[1],
                         num_images=sum(len(b.image_paths) for b in bags))
    audit['metadata_sha256'] = {n: digest(cache_root/n) for n in
        ('labels.npy', 'splits.npy', 'patients.npy', 'image_names.npy', 'image_paths.npy')}
    return items, audit


def build_graph(checkpoint_path, config_path=None):
    payload = load_checkpoint(checkpoint_path)
    if not isinstance(payload, dict):
        raise TypeError('GNN checkpoint must be a mapping')
    config = {}
    sidecar = checkpoint_path.parent.parent/'config.json'
    if sidecar.is_file():
        config.update(json.loads(sidecar.read_text()))
    embedded = payload.get('config', {})
    if isinstance(embedded, dict):
        config.update(embedded)
    if config_path:
        config.update(json.loads(config_path.read_text()))
    required = ('gnn_type','num_layers','graph_type','edge_weight_mode','knn_k','readout','classifier','loss_type')
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(f'Missing original configuration {missing}; supply --graph-config-json with the original config.json')
    expected = dict(gnn_type='graphsage', num_layers=3, graph_type='knn', edge_weight_mode='weighted',
                    knn_k=5, readout='attention', classifier='mlp')
    for k, value in expected.items():
        if config[k] != value:
            raise ValueError(f'Expected {k}={value}, got {config[k]}')
    if config['loss_type'] not in ('ce','supcon_ce'):
        raise ValueError('This experiment supports CE or SupCon+CE, matching the original checkpoint')
    for key in ('ce_weight', 'supcon_weight', 'temperature'):
        if (key == 'ce_weight' or config['loss_type']=='supcon_ce') and key not in config:
            raise ValueError(f'Missing original {key}; supply the original config.json')
    state = payload
    for key in ('model', 'state_dict', 'model_state_dict', 'net', 'weights'):
        if key in payload:
            state = payload[key]; break
    state = {str(k).removeprefix('module.'): v for k,v in state.items()}
    kwargs = dict(expected, in_dim=int(config.get('in_dim_resolved') or config.get('in_dim') or 768),
                  hidden_dim=int(config.get('hidden_dim',256)), out_dim=int(config.get('out_dim',128)),
                  proj_dim=int(config.get('proj_dim',128)), dropout=float(config.get('dropout',0.1)))
    head = PatientGraphHead(**kwargs)
    head.load_state_dict(state, strict=True)
    return head, config, kwargs


class JointModel(nn.Module):
    def __init__(self, backbone, head, chunk_size=8, gradient_checkpointing=True):
        super().__init__()
        self.backbone = backbone
        self.graph_head = head
        self.chunk_size = chunk_size
        self.gradient_checkpointing = gradient_checkpointing

    def forward(self, images, mask):
        b, n, c, h, w = images.shape
        valid = images.reshape(b*n,c,h,w)[mask.reshape(-1)]
        feats = []
        for chunk in valid.split(self.chunk_size):
            if self.training and self.gradient_checkpointing:
                feat = checkpoint(self.backbone.forward_features, chunk, use_reentrant=False, preserve_rng_state=True)
            else:
                feat = self.backbone.forward_features(chunk)
            if not torch.is_tensor(feat) or feat.ndim != 2:
                raise ValueError('USFM forward_features must return [images, features], matching the offline extractor')
            if feat.shape[1] != self.graph_head.layers[0].linear.in_features//2:
                raise ValueError(f'USFM feature dimension mismatch: {tuple(feat.shape)}')
            feats.append(feat)
        valid_features = torch.cat(feats)
        padded = valid_features.new_zeros(b*n, valid_features.shape[-1])
        padded[mask.reshape(-1)] = valid_features
        return self.graph_head(padded.reshape(b,n,-1), mask)


def amp_context(device, enabled):
    return torch.autocast(device_type='cuda', dtype=torch.float16) if enabled else nullcontext()


def loss_for(out, labels, config):
    ce = F.cross_entropy(out['logits'].float(), labels)
    supcon = out['logits'].new_zeros((), dtype=torch.float32)
    if config['loss_type'] == 'supcon_ce':
        supcon = supervised_contrastive_loss(out['z'].float(), labels, float(config['temperature']))
    loss = float(config['ce_weight'])*ce + float(config.get('supcon_weight',1))*supcon
    return loss, ce, supcon


def roc_auc(labels, scores):
    pairs = sorted(zip(scores, labels)); rank_sum = 0.; i = 0
    while i < len(pairs):
        j = i+1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += sum(y for _, y in pairs[i:j])*(i+1+j)/2
        i = j
    p = sum(labels); q = len(labels)-p
    return (rank_sum-p*(p+1)/2)/(p*q)


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval(); rows=[]
    for batch in loader:
        images=batch['images'].to(device, non_blocking=True); mask=batch['mask'].to(device, non_blocking=True)
        with amp_context(device, amp):
            logits = model(images, mask)['logits'].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite evaluation logits')
        probs=logits.softmax(-1)[:,1].cpu().tolist()
        margins=(logits[:,1]-logits[:,0]).cpu().tolist()
        predictions=logits.argmax(-1).cpu().tolist()
        for pid,y,p,s,prob in zip(batch['patient_ids'],batch['labels'].tolist(),predictions,margins,probs):
            rows.append(dict(patient_id=pid,true_label=y,pred_label=p,ulcer_score=s,ulcer_probability=prob))
    tp=sum(r['true_label']==1 and r['pred_label']==1 for r in rows)
    fn=sum(r['true_label']==1 and r['pred_label']==0 for r in rows)
    tn=sum(r['true_label']==0 and r['pred_label']==0 for r in rows)
    fp=sum(r['true_label']==0 and r['pred_label']==1 for r in rows)
    recall=tp/(tp+fn); spec=tn/(tn+fp)
    metrics=dict(num_patients=len(rows),TP=tp,FN=fn,FP=fp,TN=tn,bacc=(recall+spec)/2,
                 recall_ulcer=recall,specificity=spec,precision_ulcer=tp/max(tp+fp,1),
                 f1_ulcer=2*tp/max(2*tp+fp+fn,1),accuracy=(tp+tn)/len(rows),
                 roc_auc=roc_auc([r['true_label'] for r in rows],[r['ulcer_score'] for r in rows]),
                 confusion_matrix_2x2=[[tn,fp],[fn,tp]])
    return metrics, rows


def write_rows(path, rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


class EarlyStopping:
    def __init__(self, min_epochs=200, patience=20):
        self.min_epochs=min_epochs; self.patience=patience; self.best=-float('inf'); self.bad=0
    def step(self, epoch, score):
        improved=score>self.best
        if improved:
            self.best=score
        if epoch<=self.min_epochs or improved:
            self.bad=0
        else:
            self.bad+=1
        return improved, epoch>self.min_epochs and self.bad>=self.patience


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--usfm-repo-root',type=Path,required=True)
    p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--out-root',type=Path,required=True)
    p.add_argument('--ckpt',type=Path,required=True,help='USFM pretrained weights')
    p.add_argument('--graph-checkpoint',type=Path,required=True)
    p.add_argument('--graph-config-json',type=Path)
    p.add_argument('--model-cfg',default='Cls/vit')
    p.add_argument('--min-epochs',type=int,default=200)
    p.add_argument('--patience',type=int,default=20)
    p.add_argument('--max-epochs',type=int,default=0,help='0: no cap; otherwise must be at least min-epochs+patience')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--minority-per-batch',type=int,default=4)
    p.add_argument('--eval-batch-size',type=int,default=1)
    p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--backbone-lr',type=float,default=1e-5)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--encoder-chunk-size',type=int,default=8)
    p.add_argument('--no-gradient-checkpointing',action='store_true')
    p.add_argument('--img-size',type=int,default=224)
    p.add_argument('--interpolation',default='bicubic')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--amp',action='store_true')
    p.add_argument('--seed',type=int,default=777)
    p.add_argument('--check-only',action='store_true',help='Load data and models and verify training gradients; do not train or inspect test performance')
    a=p.parse_args()
    if a.min_epochs<200 or a.patience<1 or a.encoder_chunk_size<1 or a.eval_batch_size<1:
        p.error('min-epochs >= 200; patience/chunk size/eval batch size must be positive')
    if a.max_epochs and a.max_epochs<a.min_epochs+a.patience:
        p.error('max-epochs must be 0 or >= min-epochs+patience')
    if min(a.backbone_lr,a.lr)<=0:
        p.error('Learning rates must be positive')
    repo=a.usfm_repo_root.expanduser().resolve(); root=a.cache_root.expanduser().resolve()
    ckpt=a.ckpt.expanduser().resolve(); graph_ckpt=a.graph_checkpoint.expanduser().resolve()
    out=a.out_root.expanduser().resolve()
    for path in (ckpt,graph_ckpt):
        if not path.is_file():raise FileNotFoundError(path)
    if not (repo/'configs').is_dir():raise FileNotFoundError(repo/'configs')
    if out.exists():raise FileExistsError(f'Use a new output directory: {out}')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('Requested CUDA unavailable')
    seed_everything(a.seed)
    items,audit=audited_items(root)
    print('Dataset audit:',json.dumps(audit,ensure_ascii=False),flush=True)
    head,original_config,graph_kwargs=build_graph(graph_ckpt,a.graph_config_json)
    print('Original model/loss:',json.dumps(dict(graph_kwargs,loss_type=original_config['loss_type'],
        ce_weight=original_config['ce_weight'],supcon_weight=original_config.get('supcon_weight')),ensure_ascii=False),flush=True)
    sys.path.insert(0,str(repo))
    from usdsgen.models.build import build_model
    cfg=compose_cfg(repo/'configs',a.model_cfg,str(ckpt),a.img_size,a.interpolation)
    backbone=build_model(cfg,SimpleLogger())
    backbone.requires_grad_(True)
    if not hasattr(backbone,'forward_features'):raise AttributeError('USFM forward_features missing')
    # ViT checkpoint recomputation assumes no running-stat updates.
    if not a.no_gradient_checkpointing and any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in backbone.modules()):
        raise ValueError('BatchNorm found; use --no-gradient-checkpointing to avoid repeated running-stat updates')
    model=JointModel(backbone,head,a.encoder_chunk_size,not a.no_gradient_checkpointing).to(device)
    transform=build_transform(a.img_size,a.interpolation)
    datasets={sp:PatientImageGraphDataset(bags,transform,max_images_per_patient=0,train_mode=(sp=='train'))
              for sp,bags in items.items()}
    sampler=BalancedPatientBatchSampler(datasets['train'].labels,a.batch_size,minority_per_batch=a.minority_per_batch,seed=a.seed)
    generator=torch.Generator().manual_seed(a.seed)
    train_loader=DataLoader(datasets['train'],batch_sampler=sampler,num_workers=a.num_workers,
        pin_memory=device.type=='cuda',collate_fn=PatientImageGraphDataset.collate_fn,
        worker_init_fn=seed_worker,generator=generator)
    eval_loaders={sp:DataLoader(ds,batch_size=a.eval_batch_size,shuffle=False,num_workers=a.num_workers,
        pin_memory=device.type=='cuda',collate_fn=PatientImageGraphDataset.collate_fn,
        worker_init_fn=seed_worker) for sp,ds in datasets.items() if sp!='train'}
    optimizer=torch.optim.AdamW([dict(params=model.backbone.parameters(),lr=a.backbone_lr),
        dict(params=model.graph_head.parameters(),lr=a.lr)],weight_decay=a.weight_decay)
    amp=a.amp and device.type=='cuda'
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    # One training-patient dry pass validates actual gradients, including pretrained model internals.
    seed_everything(a.seed)
    probe=datasets['train'].materialize_item(0)
    probe_batch=PatientImageGraphDataset.collate_fn([probe])
    model.train(); optimizer.zero_grad(set_to_none=True)
    with amp_context(device,amp):
        result=model(probe_batch['images'].to(device),probe_batch['mask'].to(device))
        probe_loss=F.cross_entropy(result['logits'].float(),probe_batch['labels'].to(device))
    probe_loss.backward()
    grad_params=[(name,param) for name,param in backbone.named_parameters() if param.grad is not None]
    if not grad_params or not all(torch.isfinite(param.grad).all() for _,param in grad_params):
        raise RuntimeError('USFM gradients missing or nonfinite')
    if not any(torch.count_nonzero(param.grad).item()>0 for _,param in grad_params):
        raise RuntimeError('All USFM gradients are zero')
    print(f'USFM gradient check passed: {len(grad_params)} parameter tensors receive gradients',flush=True)
    optimizer.zero_grad(set_to_none=True)
    del result,probe_loss,probe_batch,probe
    if a.check_only:
        print('Check-only completed; no output directory created and no optimizer step performed',flush=True)
        return
    seed_everything(a.seed)
    out.mkdir(parents=True);(out/'checkpoint').mkdir()
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(original_graph_config=original_config,graph_kwargs=graph_kwargs,
        original_graph_checkpoint_sha256=digest(graph_ckpt),usfm_checkpoint_sha256=digest(ckpt),
        script_sha256=digest(__file__),sampling='4 GU + 12 gastritis per batch at default settings',
        all_patient_images_used=True,initialization='USFM pretrained + previously trained frozen-USFM graph head')
    save_json(out/'config.json',config);save_json(out/'data_audit.json',audit)
    stopper=EarlyStopping(a.min_epochs,a.patience)
    def persist(epoch,val):
        save_checkpoint(out/'checkpoint'/'best.pt',dict(epoch=epoch,model=model.state_dict(),
            optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),config=config,val_eval=val))
    initial,_=evaluate(model,eval_loaders['val'],device,amp)
    stopper.step(0,initial['bacc']);persist(0,initial)
    save_json(out/'initial_validation_metrics.json',initial)
    print(f'[epoch 000] initial_val_bacc={initial["bacc"]:.6f}',flush=True)
    history=[];epoch=0;best_epoch=0
    while True:
        epoch+=1;t0=time.time();model.train();sampler.set_epoch(epoch)
        totals=np.zeros(3,dtype=float); batches=0
        for batch in train_loader:
            images=batch['images'].to(device,non_blocking=True);mask=batch['mask'].to(device,non_blocking=True)
            labels=batch['labels'].to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device,amp):
                prediction=model(images,mask)
                loss,ce,supcon=loss_for(prediction,labels,original_config)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grads=[param.grad for param in model.parameters() if param.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                if not amp:raise FloatingPointError('Nonfinite gradients')
                print(f'[epoch {epoch}] AMP skipped optimizer step due to nonfinite gradients',flush=True)
            scaler.step(optimizer);scaler.update()
            totals+=np.array([loss.item(),ce.item(),supcon.item()]);batches+=1
            del prediction,loss,ce,supcon,images,mask,labels,grads
        if not batches:raise RuntimeError('No training batches')
        val,_=evaluate(model,eval_loaders['val'],device,amp)
        improved,stop=stopper.step(epoch,val['bacc'])
        if improved:
            best_epoch=epoch;persist(epoch,val)
        row=dict(epoch=epoch,train_loss=totals[0]/batches,train_ce_loss=totals[1]/batches,
                 train_supcon_loss=totals[2]/batches,val_bacc=val['bacc'],val_recall=val['recall_ulcer'],
                 val_specificity=val['specificity'],best_epoch=best_epoch,early_stop_bad_epochs=stopper.bad,
                 elapsed_sec=time.time()-t0)
        history.append(row);write_rows(out/'history.csv',history)
        print(f'[epoch {epoch:03d}] loss={row["train_loss"]:.6f} val_bacc={val["bacc"]:.6f} '
              f'best_epoch={best_epoch} patience={stopper.bad}/{a.patience} time={row["elapsed_sec"]:.1f}s',flush=True)
        # last.pt supports audit/recovery; best.pt alone determines final test evaluation.
        save_checkpoint(out/'checkpoint'/'last.pt',dict(epoch=epoch,model=model.state_dict(),
            optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),config=config,
            best_epoch=best_epoch,best_val_bacc=stopper.best,early_stop_bad_epochs=stopper.bad))
        if stop or (a.max_epochs and epoch>=a.max_epochs):break
    best=load_checkpoint(out/'checkpoint'/'best.pt')
    model.load_state_dict(best['model'],strict=True)
    best_epoch=int(best['epoch']); del best
    val,val_rows=evaluate(model,eval_loaders['val'],device,amp)
    test,test_rows=evaluate(model,eval_loaders['test'],device,amp)
    write_rows(out/'validation_predictions.csv',val_rows);write_rows(out/'test_predictions.csv',test_rows)
    save_json(out/'best_metrics.json',dict(seed=a.seed,best_epoch=best_epoch,epochs_trained=epoch,
        best_val_bacc=val['bacc'],val_eval=val,test_eval=test,
        selected_initial_model=best_epoch==0,test_evaluated_after_model_selection=True))
    print(f'[done] best_epoch={best_epoch}, val_bacc={val["bacc"]:.6f}, test_bacc={test["bacc"]:.6f}',flush=True)
    print(f'[saved] {out}',flush=True)


if __name__=='__main__':
    main()
