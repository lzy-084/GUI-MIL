#!/usr/bin/env python3
"""Five reproducible, nested attribution cohorts. Requires Pillow.
Only original diagnostic images belong in the two source directories.
Instance labels identify source image category, not pixel-level lesion masks.
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path
from PIL import Image, ImageOps

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
FIELDS = ['split', 'class_name', 'label', 'patient_id', 'base_case_id',
          'bag_size', 'ulcer_count', 'gastritis_count', 'image_index',
          'instance_type', 'instance_label', 'image_path', 'source_path',
          'construction_seed', 'cohort', 'pixel_sha256']


def derived_seed(*items):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, items)).encode()).digest()[:8], 'big')


def dump_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def scan(root, label):
    if not root.is_dir():
        raise ValueError(f'Source directory not found: {root}')
    records, hidden, invalid = [], [], []
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        if any(part.startswith('.') for part in p.relative_to(root).parts):
            hidden.append(str(p))
            continue
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                im.load()
                digest = hashlib.sha256(f'{im.width},{im.height}:RGB:'.encode() + im.tobytes()).hexdigest()
            records.append({'source_path': str(p.resolve()), 'label': label, 'pixel_sha256': digest})
        except Exception as exc:
            invalid.append({'path': str(p), 'error': str(exc)})
    return records, hidden, invalid


def build(args):
    out = args.output_root.expanduser().resolve()
    # Refuse to mix new cohorts with existing results.
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output directory must be empty: {out}')
    roots = [args.ulcer_source.expanduser().resolve(), args.gastritis_source.expanduser().resolve()]
    if roots[0] == roots[1] or any(r in out.parents or out in r.parents for r in roots):
        raise ValueError('Use distinct source folders and an output folder outside both source trees.')
    out.mkdir(parents=True, exist_ok=True)
    ulcer, hidden_u, invalid_u = scan(roots[0], 1)
    gas, hidden_g, invalid_g = scan(roots[1], 0)
    groups = {}
    for rec in ulcer + gas:
        groups.setdefault(rec['pixel_sha256'], []).append(rec)
    duplicates = [v for v in groups.values() if len(v) > 1]
    audit = {'ulcer_source': str(roots[0]), 'gastritis_source': str(roots[1]),
             'valid_ulcer_images': len(ulcer), 'valid_gastritis_images': len(gas),
             'excluded_hidden_images': hidden_u + hidden_g,
             'invalid_images': invalid_u + invalid_g, 'duplicate_pixel_groups': duplicates,
             'duplicate_detection_scope': 'Exact decoded RGB pixels after EXIF orientation; not near-duplicate or patient identity detection.'}
    dump_json(out / 'source_audit.json', audit)
    errors = []
    if invalid_u or invalid_g:
        errors.append('Unreadable images found.')
    if duplicates:
        errors.append('Duplicate image content found; resolve source duplicates before construction.')
    if args.expected_ulcer_count and len(ulcer) != args.expected_ulcer_count:
        errors.append(f'Expected {args.expected_ulcer_count} valid GU originals, found {len(ulcer)}.')
    if args.expected_gastritis_count and len(gas) != args.expected_gastritis_count:
        errors.append(f'Expected {args.expected_gastritis_count} valid gastritis originals, found {len(gas)}.')
    max_n = max(args.bag_sizes)
    required_gas = args.num_positive * (max_n - 1) + args.num_negative * max_n
    if len(ulcer) < args.num_positive or len(gas) < required_gas:
        errors.append(f'Insufficient images: need {args.num_positive} GU and {required_gas} gastritis.')
    if errors:
        raise ValueError(' '.join(errors) + f' See {out / "source_audit.json"}. Use a new empty output directory after correcting inputs.')
    write_csv(out / 'source_inventory.csv', ulcer + gas, ['source_path', 'label', 'pixel_sha256'])
    # Optional reference manifests are checked by image content, not merely path.
    excluded_hashes = set()
    for manifest in args.exclude_manifest:
        with manifest.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                name = row.get('source_path') or row.get('image_path')
                if not name:
                    raise ValueError(f'No source_path/image_path in {manifest}')
                p = Path(name).expanduser()
                if not p.is_absolute():
                    p = manifest.resolve().parent / p
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    excluded_hashes.add(hashlib.sha256(f'{im.width},{im.height}:RGB:'.encode() + im.tobytes()).hexdigest())
    overlap = [r for r in ulcer + gas if r['pixel_sha256'] in excluded_hashes]
    dump_json(out / 'overlap_audit.json', {'reference_manifests': [str(p.resolve()) for p in args.exclude_manifest], 'overlapping_images': overlap,
              'checked': bool(args.exclude_manifest)})
    if overlap:
        raise ValueError('Source images overlap reference manifests. See overlap_audit.json; construction stopped.')
    summaries = []
    for seed in args.seeds:
        rng = random.Random(seed)
        u, g = ulcer.copy(), gas.copy()
        rng.shuffle(u)
        rng.shuffle(g)
        cases, cursor = [], 0
        for label, count, prefix in [(1, args.num_positive, 'ulcer'), (0, args.num_negative, 'gastritis')]:
            for i in range(count):
                n_background = max_n - label
                backgrounds = g[cursor:cursor+n_background]
                cursor += n_background
                case_id = f'{prefix}_{i+1:04d}'
                # A single random priority per image gives a consistent nested order.
                candidates = ([u[i]] if label else []) + backgrounds
                order_rng = random.Random(derived_seed(seed, case_id, 'order'))
                permutation = list(range(len(candidates)))
                order_rng.shuffle(permutation)
                priorities = {idx: pos for pos, idx in enumerate(permutation)}
                cases.append((case_id, label, candidates, priorities))
        for n in args.bag_sizes:
            folder = out / f'seed_{seed}' / 'cohorts' / f'N{n}'
            folder.mkdir(parents=True)
            rows, seen_hashes = [], set()
            for case_id, label, candidates, priorities in cases:
                patient_id = case_id
                # First candidate is GU for positive bags; background prefixes are nested.
                selected = list(range(n))
                selected.sort(key=lambda idx: priorities[idx])
                for image_index, idx in enumerate(selected, 1):
                    rec = candidates[idx]
                    source = Path(rec['source_path'])
                    image_path = source
                    if args.copy_images:
                        target = folder / 'images' / case_id / f'{image_index:02d}_{rec["pixel_sha256"][:12]}{source.suffix.lower()}'
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
                        image_path = target
                    assert rec['pixel_sha256'] not in seen_hashes, 'Unexpected within-cohort reuse'
                    seen_hashes.add(rec['pixel_sha256'])
                    rows.append(dict(split='external_test', class_name='ulcer' if label else 'gastritis',
                        label=label, patient_id=patient_id, base_case_id=case_id, bag_size=n,
                        ulcer_count=label, gastritis_count=n-label, image_index=image_index,
                        instance_type='ulcer' if rec['label'] else 'gastritis', instance_label=rec['label'],
                        image_path=str(image_path), source_path=rec['source_path'],
                        construction_seed=seed, cohort=f'seed_{seed}_N{n}', pixel_sha256=rec['pixel_sha256']))
            assert len(rows) == (args.num_positive + args.num_negative) * n
            for case_id, label, _, _ in cases:
                subset = [r for r in rows if r['patient_id'] == case_id]
                assert len(subset) == n and sum(r['instance_label'] for r in subset) == label
            write_csv(folder / 'images.csv', rows, FIELDS)
            write_csv(folder / 'patient_manifest.csv', rows, FIELDS)
            manifest_hash = hashlib.sha256((folder / 'patient_manifest.csv').read_bytes()).hexdigest()
            summary = dict(construction_seed=seed, bag_size=n, positive_patients=args.num_positive,
                negative_patients=args.num_negative, total_images=len(rows),
                used_ulcer_images=args.num_positive, used_gastritis_images=len(rows)-args.num_positive,
                within_cohort_image_reuse=False, positive_images_per_bag=1,
                manifest_sha256=manifest_hash, manifest=str(folder / 'patient_manifest.csv'))
            dump_json(folder / 'audit.json', summary)
            summaries.append(summary)
            print(f'seed={seed} N={n}: patients={args.num_positive+args.num_negative}, images={len(rows)}, GU={args.num_positive}')
    dump_json(out / 'construction_summary.json', {'seeds': args.seeds, 'bag_sizes': args.bag_sizes,
        'nested_by_patient': True, 'randomized_image_order': True,
        'source_reuse_across_seeds': True, 'model_training_involved': False,
        'reference_overlap_checked': bool(args.exclude_manifest), 'cohorts': summaries})
    (out / 'README.txt').write_text(
        'Each seed is an independently constructed cohort, not a model-training seed.\n'
        'One GU source image per positive bag; no source-content reuse within each cohort.\n'
        'N values share patients and nested image subsets. Image order is randomized with stable relative ordering.\n'
        'Different seeds may reuse images. Patients are artificial bags, not genuine clinical patient identities.\n'
        'Use the SAME manifest, feature cache, checkpoint, preprocessing and prediction target for all explainers.\n'
        'Original predictions and TP/FN membership must match across explainers before attribution comparison.\n'
        'Control explainer sampling seeds separately. Report metrics per cohort, then mean and sample SD over construction seeds.\n'
        'No annotation-companion detection is inferred from filenames. Sources must contain originals only.\n'
        'Hidden folders are excluded; exact decoded-pixel duplicates cause failure. Near duplicates require separate review.\n'
        'Absence of clinical-data overlap is verified only if reference manifests are supplied.\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ulcer-source', type=Path, required=True)
    p.add_argument('--gastritis-source', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028, 2029, 2030])
    p.add_argument('--bag-sizes', type=int, nargs='+', default=[2, 4, 6])
    p.add_argument('--num-positive', type=int)
    p.add_argument('--num-negative', type=int)
    p.add_argument('--expected-ulcer-count', type=int, default=70, help='0 disables count check')
    p.add_argument('--expected-gastritis-count', type=int, default=1583, help='0 disables count check')
    p.add_argument('--copy-images', action='store_true', help='Copy images; default manifests point to original source files')
    p.add_argument('--exclude-manifest', type=Path, action='append', default=[], help='Optional clinical reference CSV, repeatable; overlapping exact pixels cause failure')
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error('Seeds must be unique')
    args.bag_sizes = sorted(set(args.bag_sizes))
    if not args.bag_sizes or min(args.bag_sizes) < 2 or min(args.num_positive, args.num_negative) < 1:
        p.error('Bag sizes must be >=2 and patient counts positive')
    try:
        build(args)
    except (ValueError, OSError) as exc:
        p.exit(1, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
