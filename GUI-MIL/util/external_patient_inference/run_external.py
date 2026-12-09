#!/usr/bin/env python3
"""Frozen USFM extraction and patient-graph inference on external ultrasound images."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SOURCES = ("external_cropped", "external_positive", "internal_test_positive")


def patient_rows(root, source, prefix):
    if not root.is_dir():
        raise NotADirectoryError(root)
    rows = []
    bag_number = 0
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        images = sorted(p for p in folder.rglob("*")
                        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            continue
        bag_number += 1
        bag_id = f"{prefix}_{bag_number:05d}"
        for index, path in enumerate(images, 1):
            rows.append(dict(
                bag_id=bag_id, source=source,
                image_id=f"image_{index:04d}{path.suffix.lower()}",
                image_path=str(path.resolve()), mask_path="",
            ))
    if not rows:
        raise ValueError(f"No images found in patient subfolders: {root}")
    return rows


def make_manifest(a):
    if bool(a.positive_root) != bool(a.positive_source):
        raise ValueError("Use --positive-root and --positive-source together")
    external = a.external_root.resolve()
    rows = patient_rows(external, "external_cropped", "ext")
    if a.positive_root:
        positive = a.positive_root.resolve()
        if external == positive or external in positive.parents or positive in external.parents:
            raise ValueError("External and positive roots must be separate directories")
        source = "external_positive" if a.positive_source == "external" else "internal_test_positive"
        rows.extend(patient_rows(positive, source, "pos"))

    paths = {row["image_path"] for row in rows}
    if len(paths) != len(rows):
        raise ValueError("An input image path occurs more than once")
    out = fresh(a.output_root)
    write_csv(out / "manifest.csv", rows)
    for source in sorted({row["source"] for row in rows}):
        selected = [row for row in rows if row["source"] == source]
        num_bags = len({row["bag_id"] for row in selected})
        print(f"{source}: {num_bags} bags, {len(selected)} images")
    print(out / "manifest.csv")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fresh(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Use a new, empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_manifest(path):
    path = Path(path).resolve()
    rows = read_csv(path)
    if not rows:
        raise ValueError("Empty manifest")
    required = {"bag_id", "image_id", "image_path", "source"}
    if required - rows[0].keys():
        raise ValueError(f"Missing columns: {required - rows[0].keys()}")
    seen = set()
    paths = set()
    bag_sources = {}
    for r in rows:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", r["bag_id"]):
            raise ValueError(f"Invalid bag ID: {r['bag_id']}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", r["image_id"]):
            raise ValueError(f"Invalid image ID: {r['image_id']}")
        if r["source"] not in SOURCES:
            raise ValueError(f"Unrecognized source: {r['source']}")
        if bag_sources.setdefault(r["bag_id"], r["source"]) != r["source"]:
            raise ValueError(f"Bag contains multiple sources: {r['bag_id']}")
        key = (r["bag_id"], r["image_id"])
        if key in seen:
            raise ValueError(f"Duplicate manifest row: {key}")
        seen.add(key)
        for field in ("image_path", "mask_path"):
            value = r.get(field, "")
            if field == "mask_path" and not value:
                r[field] = ""
                continue
            if not value:
                raise ValueError(f"Missing {field} for {key}")
            p = Path(value).expanduser()
            if not p.is_absolute():
                p = path.parent / p
            p = p.resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
            r[field] = str(p)
        if r["image_path"] in paths:
            raise ValueError("An input image occurs in more than one row")
        paths.add(r["image_path"])
    return rows


def extract(a):
    import torch
    from PIL import Image
    repo = a.usfm_repo_root.resolve()
    sys.path.insert(0, str(repo))
    from legacy_extract_source_features import (
        compose_cfg, build_transform, SimpleLogger, build_model,
    )
    rows = read_manifest(a.manifest)
    if a.batch_size < 1:
        raise ValueError("batch-size must be positive")
    out = fresh(a.output_root)
    ckpt = a.ckpt.resolve()
    cfg = compose_cfg(repo / "configs", a.model_cfg, str(ckpt),
                      a.img_size, a.interpolation)
    model = build_model(cfg, SimpleLogger()).to(a.device).eval()
    model.requires_grad_(False)
    transform = build_transform(a.img_size, a.interpolation)
    batches = []
    for r in rows:
        r["image_sha256"] = sha(r["image_path"])
        r["mask_sha256"] = sha(r["mask_path"]) if r["mask_path"] else ""
    with torch.inference_mode():
        for start in range(0, len(rows), a.batch_size):
            images = []
            for r in rows[start:start + a.batch_size]:
                with Image.open(r["image_path"]) as im:
                    images.append(transform(im.convert("RGB")))
            x = torch.stack(images).to(a.device)
            # Match the previous extractor's pooled forward_features output.
            features = model.forward_features(x)
            if not torch.is_tensor(features) or features.ndim != 2:
                raise ValueError("USFM forward_features must return [B, D]")
            if features.shape != (len(images), a.expected_dim):
                raise ValueError(f"Unexpected feature shape: {tuple(features.shape)}")
            features = features.float().cpu().numpy()
            if not np.isfinite(features).all():
                raise ValueError("Nonfinite features")
            batches.append(features)
            print(f"[extract] {min(start+a.batch_size, len(rows))}/{len(rows)}", flush=True)
    np.save(out / "features.npy", np.concatenate(batches), allow_pickle=False)
    write_csv(out / "manifest.csv", rows)
    write_json(out / "COMPLETED.json", {
        "num_images": len(rows), "num_bags": len({r['bag_id'] for r in rows}),
        "feature_dim": a.expected_dim, "source_manifest_sha256": sha(a.manifest),
        "manifest_sha256": sha(out / "manifest.csv"),
        "features_sha256": sha(out / "features.npy"),
        "usfm_checkpoint": str(ckpt), "usfm_checkpoint_sha256": sha(ckpt),
        "model_cfg": a.model_cfg, "img_size": a.img_size,
        "interpolation": a.interpolation,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "precision": "float32", "encoder_frozen": True,
        "script_sha256": sha(__file__),
        "legacy_extractor_sha256": sha(Path(__file__).with_name('legacy_extract_source_features.py')),
    })


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    result = [0] * len(order)
    for rank, i in enumerate(order, 1):
        result[i] = rank
    return result


def predict(a):
    import torch
    from graph_model_loader import (
        load_project_module, load_checkpoint, build_model_from_checkpoint,
    )
    cache = a.feature_root.resolve()
    audit = json.loads((cache / "COMPLETED.json").read_text())
    for name in ("manifest.csv", "features.npy"):
        if sha(cache / name) != audit[name.split('.')[0] + '_sha256']:
            raise ValueError(f"Cache changed: {name}")
    rows = read_manifest(cache / "manifest.csv")
    for r in rows:
        for kind in ("image", "mask"):
            path = r[kind + "_path"]
            if path and sha(path) != r[kind + "_sha256"]:
                raise ValueError(f"Input {kind} changed: {r['image_id']}")
    features = np.load(cache / "features.npy", allow_pickle=False)
    if features.shape != (len(rows), audit['feature_dim']) or not np.isfinite(features).all():
        raise ValueError("Invalid feature cache")
    if not 0 <= a.threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    sys.path.insert(0, str(a.model_script.resolve().parent))
    if a.project_root:
        sys.path.insert(0, str(a.project_root.resolve()))
    project = load_project_module(a.model_script)
    payload = load_checkpoint(a.checkpoint, "cpu")
    config = json.loads(a.model_config_json.read_text()) if a.model_config_json else None
    model, classifier, _, kwargs = build_model_from_checkpoint(
        project, payload, features.shape[1], a.device, config)
    if classifier == "prototype":
        raise ValueError("This runner requires the existing linear/MLP logit classifier")
    out = fresh(a.output_root)
    checkpoint_hash = sha(a.checkpoint)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['bag_id']].append(i)

    def forward(x, attention=False):
        x = torch.as_tensor(x, dtype=torch.float32, device=a.device).unsqueeze(0)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=a.device)
        with torch.inference_mode():
            result = model(x, mask, return_attn=attention)
        logits = result['logits'].squeeze(0).float().cpu()
        if tuple(logits.shape) != (2,) or not torch.isfinite(logits).all():
            raise ValueError("Expected finite binary logits")
        score = float(logits[1] - logits[0])
        probability = float(torch.sigmoid(logits[1] - logits[0]))
        attn = result.get('attn')
        if attention and attn is not None:
            attn = attn.detach().float().cpu().reshape(-1).tolist()
            if len(attn) != x.shape[1] or not np.isfinite(attn).all():
                raise ValueError("Invalid attention weights")
        else:
            attn = None
        return logits.tolist(), score, probability, attn

    patients, nodes, review = [], [], []
    for bag_id, indices in sorted(groups.items()):
        x = features[indices]
        n = len(indices)
        source = rows[indices[0]]["source"]
        logits, score, probability, attn = forward(x, True)
        # Default matches legacy argmax: ties are class 0 at threshold=0.5.
        pred = int(logits[1] > logits[0]) if a.threshold == 0.5 else int(probability > a.threshold)
        minus_scores, minus_probs, deltas = [], [], []
        if n > 1:
            for i in range(n):
                _, s, p, _ = forward(np.delete(x, i, axis=0))
                minus_scores.append(s)
                minus_probs.append(p)
                deltas.append(score - s)
        lr = ranks(deltas) if n > 1 else [None]
        ar = ranks(attn) if attn is not None else [None] * n
        status = "ok" if n > 1 else "not_applicable_single_image"
        patients.append(dict(bag_id=bag_id, source=source, num_images=n, true_label="",
            pred_label=pred, predicted_class="ulcer" if pred else "gastritis",
            gastritis_logit=logits[0], ulcer_logit=logits[1], ulcer_score=score,
            ulcer_probability=probability, threshold=a.threshold, lono_status=status,
            checkpoint_sha256=checkpoint_hash))
        review.append(dict(bag_id=bag_id, num_images=n, label="",
                           interpretable="", reference_basis="", notes=""))
        for i, idx in enumerate(indices):
            r = rows[idx]
            nodes.append(dict(bag_id=bag_id, source=source, num_images=n, image_id=r['image_id'],
                image_path=r['image_path'], mask_path=r['mask_path'],
                attention_weight=attn[i] if attn is not None else None,
                attention_rank=ar[i], full_ulcer_score=score,
                full_ulcer_probability=probability,
                leave_one_out_score=minus_scores[i] if n > 1 else None,
                leave_one_out_probability=minus_probs[i] if n > 1 else None,
                leave_one_out_delta=deltas[i] if n > 1 else None,
                probability_delta=probability-minus_probs[i] if n > 1 else None,
                leave_one_out_rank=lr[i], lono_status=status))
            image_dst = out / 'review_images' / bag_id / r['image_id']
            image_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r['image_path'], image_dst)
            if r['mask_path']:
                mask_src = Path(r['mask_path'])
                mask_dst = out / 'stomach_masks' / bag_id / (Path(r['image_id']).stem + mask_src.suffix)
                mask_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(mask_src, mask_dst)
        print(f"[predict] {bag_id}: n={n}, p={probability:.6f}", flush=True)
    write_csv(out / 'patient_predictions.csv', patients)
    write_csv(out / 'lono_scores.csv', nodes)
    write_csv(out / 'doctor_review.csv', review)
    write_csv(out / 'input_manifest.csv', rows)
    write_json(out / 'run_config.json', dict(
        checkpoint=str(a.checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
        model_script=str(a.model_script.resolve()), model_script_sha256=sha(a.model_script),
        resolved_model_kwargs=kwargs, threshold=a.threshold,
        lono_definition='(logit_1-logit_0)_full - (logit_1-logit_0)_removed',
        ranking='descending logit-margin delta; stable manifest-order tie break',
        graph_recomputed_on_every_removal=True, precision='float32',
        label_status='unlabeled; predictions are not reference diagnoses',
        extraction=audit, script_sha256=sha(__file__),
        graph_loader_sha256=sha(Path(__file__).with_name('graph_model_loader.py'))))
    by_source = {}
    for p in patients:
        counts = by_source.setdefault(p['source'], dict(num_bags=0, num_images=0, predicted_ulcer_count=0))
        counts['num_bags'] += 1
        counts['num_images'] += p['num_images']
        counts['predicted_ulcer_count'] += p['pred_label']
    write_json(out / 'summary.json', dict(num_bags=len(patients), num_images=len(rows),
        num_single_image_bags=sum(p['num_images'] == 1 for p in patients),
        predicted_ulcer_count=sum(p['pred_label'] for p in patients),
        by_source=by_source,
        classification_metrics=None, reason='No independent reference labels supplied'))


def evaluate(a):
    predictions = read_csv(a.predictions)
    refs = read_csv(a.labels)
    lookup = {}
    for r in refs:
        pid = r['bag_id'].strip()
        if pid in lookup:
            raise ValueError(f"Duplicate reference ID: {pid}")
        label = r.get('label', '').strip()
        if label not in ('', '0', '1'):
            raise ValueError(f"Use 0/1 or blank reference labels: {pid}")
        lookup[pid] = label
    known = {r['bag_id'] for r in predictions}
    if len(known) != len(predictions) or set(lookup) - known:
        raise ValueError("Duplicate prediction IDs or unmatched reference IDs")
    if a.source:
        predictions = [p for p in predictions if p['source'] in a.source]
    elif len({p['source'] for p in predictions}) > 1:
        raise ValueError("Select the cohort for this evaluation with --source")
    paired = []
    for p in predictions:
        label = lookup.get(p['bag_id'], '')
        if label != '':
            paired.append(dict(p, true_label=int(label)))
    if not paired:
        raise ValueError('No 0/1 reference labels; no metrics computed')
    tp = sum(r['true_label'] == 1 and int(r['pred_label']) == 1 for r in paired)
    tn = sum(r['true_label'] == 0 and int(r['pred_label']) == 0 for r in paired)
    fp = sum(r['true_label'] == 0 and int(r['pred_label']) == 1 for r in paired)
    fn = sum(r['true_label'] == 1 and int(r['pred_label']) == 0 for r in paired)
    div = lambda x, y: x / y if y else None
    sens, spec = div(tp, tp+fn), div(tn, tn+fp)
    pos = [float(r['ulcer_score']) for r in paired if r['true_label'] == 1]
    neg = [float(r['ulcer_score']) for r in paired if r['true_label'] == 0]
    auc = (sum((x > y) + 0.5*(x == y) for x in pos for y in neg)
           / (len(pos)*len(neg))) if pos and neg else None
    result = dict(reference_basis=a.reference_basis, sources=a.source,
        num_predictions=len(predictions), num_evaluated=len(paired),
        num_unlabeled=len(predictions)-len(paired), TP=tp, TN=tn, FP=fp, FN=fn,
        accuracy=div(tp+tn, len(paired)), sensitivity=sens, specificity=spec,
        precision=div(tp, tp+fp), f1=div(2*tp, 2*tp+fp+fn), roc_auc=auc,
        balanced_accuracy=(sens+spec)/2 if sens is not None and spec is not None else None,
        predictions_sha256=sha(a.predictions), labels_sha256=sha(a.labels))
    out = fresh(a.output_root)
    write_json(out / 'metrics.json', result)
    write_csv(out / 'evaluated_patients.csv', paired)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    m = sub.add_parser('manifest', help='Read one patient bag per immediate subfolder')
    m.add_argument('--external-root', type=Path, required=True)
    m.add_argument('--positive-root', type=Path)
    m.add_argument('--positive-source', choices=('external', 'internal-test'))
    m.add_argument('--output-root', type=Path, required=True)
    m.set_defaults(func=make_manifest)
    e = sub.add_parser('extract')
    e.add_argument('--manifest', type=Path, required=True)
    e.add_argument('--usfm-repo-root', type=Path, required=True)
    e.add_argument('--ckpt', type=Path, required=True)
    e.add_argument('--output-root', type=Path, required=True)
    e.add_argument('--model-cfg', default='Cls/vit')
    e.add_argument('--img-size', type=int, default=224)
    e.add_argument('--expected-dim', type=int, default=768)
    e.add_argument('--interpolation', default='bicubic')
    e.add_argument('--batch-size', type=int, default=32)
    e.add_argument('--device', default='cuda:0')
    e.set_defaults(func=extract)
    i = sub.add_parser('predict')
    i.add_argument('--feature-root', type=Path, required=True)
    i.add_argument('--model-script', type=Path, required=True)
    i.add_argument('--project-root', type=Path)
    i.add_argument('--checkpoint', type=Path, required=True)
    i.add_argument('--model-config-json', type=Path)
    i.add_argument('--output-root', type=Path, required=True)
    i.add_argument('--device', default='cuda:0')
    i.add_argument('--threshold', type=float, default=0.5)
    i.set_defaults(func=predict)
    v = sub.add_parser('evaluate')
    v.add_argument('--predictions', type=Path, required=True)
    v.add_argument('--labels', type=Path, required=True)
    v.add_argument('--output-root', type=Path, required=True)
    v.add_argument('--reference-basis', required=True,
                   help='Describe ultrasound-reader judgment or clinical diagnosis')
    v.add_argument('--source', choices=SOURCES, action='append',
                   help='Restrict evaluation to this source (repeat to include multiple sources)')
    v.set_defaults(func=evaluate)
    a = p.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()
