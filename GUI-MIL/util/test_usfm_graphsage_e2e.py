#!/usr/bin/env python3
"""Read-only checkpoint evaluation on the clinical patient test split."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--train-script', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--cache-root', type=Path)
    p.add_argument('--usfm-repo-root', type=Path)
    p.add_argument('--usfm-ckpt', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--encoder-chunk-size', type=int, default=8)
    p.add_argument('--amp', action='store_true')
    a = p.parse_args()
    if a.batch_size < 1 or a.encoder_chunk_size < 1 or a.num_workers < 0:
        p.error('Invalid batch size, chunk size or workers')
    checkpoint = a.checkpoint.expanduser().resolve()
    script = a.train_script.expanduser().resolve()
    output = a.output_root.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Use a new result directory: {output}')
    if not checkpoint.is_file() or not script.is_file():
        raise FileNotFoundError('Checkpoint or training script is missing')
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location('usfm_e2e_training', script)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    import torch
    from torch.utils.data import DataLoader
    before = m.digest(checkpoint)
    payload = m.load_checkpoint(checkpoint)
    config = payload.get('config', {})
    if 'model' not in payload or 'graph_kwargs' not in config:
        raise ValueError('Expected a joint USFM/GNN checkpoint with config.graph_kwargs')
    def path_arg(value, key):
        value = value if value is not None else config.get(key)
        if not value:
            raise ValueError(f'Missing path for {key}')
        return Path(value).expanduser().resolve()
    repo = path_arg(a.usfm_repo_root, 'usfm_repo_root')
    cache = path_arg(a.cache_root, 'cache_root')
    pretrained = path_arg(a.usfm_ckpt, 'ckpt')
    device = torch.device(a.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        torch.cuda.set_device(device)
    m.seed_everything(int(config.get('seed', 777)))
    items, audit = m.audited_items(cache)
    audit_path = checkpoint.parent.parent / 'data_audit.json'
    if audit_path.is_file() and json.loads(audit_path.read_text()) != audit:
        raise ValueError('Dataset audit differs from the training run')
    sys.path.insert(0, str(repo))
    from usdsgen.models.build import build_model
    cfg = m.compose_cfg(repo / 'configs', config.get('model_cfg', 'Cls/vit'),
                        str(pretrained), int(config.get('img_size', 224)),
                        config.get('interpolation', 'bicubic'))
    backbone = build_model(cfg, m.SimpleLogger())
    head = m.PatientGraphHead(**config['graph_kwargs'])
    model = m.JointModel(backbone, head, a.encoder_chunk_size, False)
    model.load_state_dict(payload['model'], strict=True)
    epoch = payload.get('epoch')
    del payload
    model.to(device).eval().requires_grad_(False)
    transform = m.build_transform(int(config.get('img_size', 224)),
                                  config.get('interpolation', 'bicubic'))
    dataset = m.PatientImageGraphDataset(items['test'], transform,
                                        max_images_per_patient=0, train_mode=False)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False,
                        num_workers=a.num_workers, pin_memory=device.type == 'cuda',
                        collate_fn=m.PatientImageGraphDataset.collate_fn)
    print(f'Testing checkpoint epoch={epoch}; patients={len(dataset)}', flush=True)
    with torch.inference_mode():
        metrics, rows = m.evaluate(model, loader, device, a.amp and device.type == 'cuda')
    if m.digest(checkpoint) != before:
        raise RuntimeError('Checkpoint changed during evaluation; discard this result')
    output.mkdir(parents=True, exist_ok=False)
    m.write_rows(output / 'test_predictions.csv', rows)
    m.save_json(output / 'test_metrics.json', dict(
        checkpoint=str(checkpoint), checkpoint_sha256=before, epoch=epoch,
        seed=config.get('seed'), split='test', test_eval=metrics,
        amp=a.amp and device.type == 'cuda', data_audit=audit,
        note='Fixed checkpoint evaluation; no training or checkpoint selection performed.'))
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f'Saved results: {output}\nCheckpoint preserved: {checkpoint}', flush=True)


if __name__ == '__main__':
    main()
