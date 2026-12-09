#!/usr/bin/env python3
"""Independent seed x ratio cohorts, one GU image per positive bag.
All GU images are used once per cohort; gastritis images are shuffled in
passes and may repeat across bags, never within one bag. Seeds do not train
models. No requirement or guarantee that recall differs across ratios.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps

EXTS = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()

def pixel_hash(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB'); im.load()
        return hashlib.sha256(f'{im.width},{im.height}:RGB:'.encode()+im.tobytes()).hexdigest()

def scan(folder, label):
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir(): raise ValueError(f'Missing source directory: {folder}')
    records = []
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.suffix.lower() in EXTS and not any(x.startswith('.') for x in p.relative_to(folder).parts):
            records.append(dict(source_path=str(p.resolve()), instance_label=label,
                pixel_sha256=pixel_hash(p), file_sha256=sha(p)))
    return records

def group_rows(rows):
    groups = defaultdict(list)
    for r in rows: groups[r['patient_id']].append(r)
    return groups

def validate_rows(rows, positives, ratio, bag_size=8):
    if bag_size < 1: raise ValueError("bag_size must be positive")
    groups = group_rows(rows); counts = Counter()
    for pid, bag in groups.items():
        labels = {int(r['label']) for r in bag}
        if len(bag)!=bag_size or len(labels)!=1 or not labels<={0,1}: raise ValueError(f'Invalid patient: {pid}')
        if any(int(r['bag_size']) != bag_size for r in bag): raise ValueError(f'Bag-size metadata mismatch: {pid}')
        label = next(iter(labels)); counts[label]+=1
        if sum(int(r['instance_label']) for r in bag)!=label: raise ValueError(f'Invalid GU count: {pid}')
        if len({r['pixel_sha256'] for r in bag})!=bag_size: raise ValueError(f'Within-bag duplicate: {pid}')
        if sorted(int(r['image_index']) for r in bag)!=list(range(1,bag_size+1)): raise ValueError(f'Invalid image order: {pid}')
    if counts != Counter({1:positives,0:positives*ratio}): raise ValueError(f'Class counts: {dict(counts)}')
    return groups

def cohort_seed(seed, ratio, bag_size=8):
    value=f'independent_N{bag_size}|{seed}|{ratio}'
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8],'big')

class GastritisSampler:
    def __init__(self, records, rng):
        self.records=list(records);self.rng=rng;self.deck=[]
    def draw(self, count):
        if len(self.records)<count:raise ValueError('Not enough distinct images for a bag')
        selected=[];held=[];seen=set()
        while len(selected)<count:
            if not self.deck:
                self.deck=self.records.copy();self.rng.shuffle(self.deck)
            rec=self.deck.pop()
            if rec['pixel_sha256'] in seen:held.append(rec)
            else:
                selected.append(rec);seen.add(rec['pixel_sha256'])
        self.deck.extend(held)
        return selected

def build_cohort(ulcer,gas,seed,ratio,bag_size=8):
    derived=cohort_seed(seed,ratio,bag_size)
    rng=random.Random(derived);order_rng=random.Random(derived+1)
    u=ulcer.copy()  # Stable source order; only backgrounds/order depend on seed x ratio.
    sampler=GastritisSampler(gas,rng);rows=[];count=len(u)
    for label,num,prefix in [(1,count,'ulcer'),(0,count*ratio,'gastritis')]:
        for i in range(num):
            # Names are local to this cohort; they are not clinical patient IDs.
            pid=f'{prefix}_{i+1:04d}'
            selected=([u[i]] if label else [])+sampler.draw(bag_size-label)
            order_rng.shuffle(selected)
            for j,rec in enumerate(selected,1):
                path=rec['source_path']
                rows.append(dict(split='external_test',class_name='ulcer' if label else 'gastritis',
                    label=label,patient_id=pid,base_case_id=pid,bag_size=bag_size,ulcer_count=label,
                    gastritis_count=bag_size-label,image_index=j,instance_type='ulcer' if rec['instance_label'] else 'gastritis',
                    instance_label=rec['instance_label'],image_path=path,source_path=path,
                    construction_seed=seed,cohort_seed=derived,cohort=f'seed_{seed}_ratio_1_{ratio}',
                    class_ratio=f'1:{ratio}',pixel_sha256=rec['pixel_sha256'],file_sha256=rec['file_sha256'],
                    image_id=hashlib.sha256(path.encode()).hexdigest()))
    validate_rows(rows,count,ratio,bag_size)
    usage=Counter(r['source_path'] for r in rows);seen=Counter()
    for r in rows:
        path=r['source_path'];seen[path]+=1
        r.update(source_usage_count=usage[path],source_reuse_index=seen[path],is_reused=int(usage[path]>1))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,default=Path('/root/autodl-tmp/胃炎胃溃疡数据汇总/胃炎胃溃疡二分类/二分类'))
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--ulcer-source',type=Path)
    p.add_argument('--gastritis-source',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(2026,2031)))
    p.add_argument('--ratios',type=int,nargs='+',default=[5,10,15])
    p.add_argument('--bag-size','--num-images',dest='bag_size',type=int,default=6,help='Images per patient bag (default: 6)')
    p.add_argument('--num-positive',type=int,default=70)
    p.add_argument('--expected-gastritis-count',type=int,default=1583)
    a=p.parse_args();out=a.output_root.expanduser().resolve();src=a.source_root.expanduser().resolve()
    if out.exists():raise FileExistsError(f'Use a new output directory: {out}')
    if not a.seeds or len(set(a.seeds))!=len(a.seeds) or not a.ratios or min(a.ratios)<1 or len(set(a.ratios))!=len(a.ratios):
        p.error('Seeds/ratios must be nonempty and unique, ratios positive')
    if a.bag_size<1:p.error('bag-size must be positive')
    if a.num_positive<1:p.error('num-positive must be positive')
    ulcer_dir=(a.ulcer_source or src/'胃溃疡').expanduser().resolve()
    gas_dir=(a.gastritis_source or src/'胃炎').expanduser().resolve()
    for folder in (ulcer_dir,gas_dir):
        if folder==out or folder in out.parents or out in folder.parents:raise ValueError('Output must be outside source trees')
    ulcer=scan(ulcer_dir,1);gas=scan(gas_dir,0);sources=ulcer+gas
    if len(ulcer)!=a.num_positive:raise ValueError(f'Expected {a.num_positive} GU originals, found {len(ulcer)}')
    if a.expected_gastritis_count and len(gas)!=a.expected_gastritis_count:raise ValueError(f'Gastritis count mismatch: {len(gas)}')
    if len(gas)<a.bag_size:raise ValueError(f'At least {a.bag_size} gastritis images required')
    if len({r['pixel_sha256'] for r in sources})!=len(sources):raise ValueError('Exact duplicate pixels found in source collection')
    out.mkdir(parents=True);write_csv(out/'source_images.csv',sources)
    write_csv(out/'gu_patient_mapping.csv', [dict(patient_id=f'ulcer_{i+1:04d}',
        source_path=r['source_path'],pixel_sha256=r['pixel_sha256'],file_sha256=r['file_sha256'])
        for i,r in enumerate(ulcer)])
    signatures=[]
    for seed in a.seeds:
        for ratio in sorted(a.ratios):
            rows=build_cohort(ulcer,gas,seed,ratio,a.bag_size)
            folder=out/f'seed_{seed}'/'cohorts'/f'ratio_1_{ratio}'
            write_csv(folder/'images.csv',rows);write_csv(folder/'patient_manifest.csv',rows)
            usage=Counter(r['source_path'] for r in rows)
            write_csv(folder/'source_reuse_summary.csv',[dict(source_path=k,usage_count=v) for k,v in sorted(usage.items())])
            # Hash only GU source/background assignments, not seed metadata.
            gu=[(r['patient_id'],r['source_path']) for r in rows if int(r['label'])==1]
            signature=hashlib.sha256(json.dumps(gu).encode()).hexdigest();signatures.append(signature)
            write_json(folder/'audit.json',dict(status='passed',seed=seed,ratio=ratio,cohort_seed=cohort_seed(seed,ratio,a.bag_size),bag_size=a.bag_size,
                num_positive=len(ulcer),num_negative=len(ulcer)*ratio,num_images=len(rows),
                unique_sources=len(usage),duplicate_instances=len(rows)-len(usage),max_source_usage=max(usage.values()),
                manifest_sha256=sha(folder/'patient_manifest.csv'),positive_bags_signature=signature))
            print(f'seed={seed} ratio=1:{ratio}: patients={len(rows)//a.bag_size}, images={len(rows)}',flush=True)
    write_json(out/'construction_audit.json',dict(status='passed',seeds=a.seeds,ratios=sorted(a.ratios),
        num_positive=len(ulcer),bag_size=a.bag_size,source_manifest_sha256=sha(out/'source_images.csv'),
        gu_identity_fixed_across_seeds_and_ratios=True,
        gu_mapping_sha256=sha(out/'gu_patient_mapping.csv'),cohort_sampling_unit='seed_x_ratio',positive_bags_fixed_within_seed=False,negative_patients_nested=False,
        each_seed_ratio_independently_sampled=True,source_reuse_across_bags=True,within_bag_reuse=False,
        positive_constructions_distinct=len(set(signatures))==len(signatures),
        negative_sampling_pool='all audited gastritis images, shuffled passes shared with GU backgrounds',
        note='Different cohorts share source images and are not independent clinical datasets. Recall can coincide by chance.'))

if __name__=='__main__':main()
