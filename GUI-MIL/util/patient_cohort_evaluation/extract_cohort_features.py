#!/usr/bin/env python3
"""Extract each audited source once, then expand into exact cohort row order."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from construct_patient_cohorts import read_csv,write_csv,write_json,sha,pixel_hash,validate_rows

def expand(root, audit, unique, features):
    if features.ndim!=2 or len(features)!=len(unique) or not np.isfinite(features).all():
        raise ValueError('Invalid source features')
    lookup={r['source_path']:i for i,r in enumerate(unique)}
    for seed in audit['seeds']:
        for ratio in audit['ratios']:
            source=root/f'seed_{seed}'/'cohorts'/f'ratio_1_{ratio}'/'patient_manifest.csv'
            rows=read_csv(source);validate_rows(rows,audit['num_positive'],ratio,int(audit['bag_size']))
            target=root/f'seed_{seed}'/'features'/f'ratio_1_{ratio}'
            target.mkdir(parents=True,exist_ok=False)
            write_csv(target/'manifest.csv',rows)
            arrays=dict(features=features[[lookup[r['source_path']] for r in rows]].astype(np.float32),
                patients=np.array([r['patient_id'] for r in rows],dtype=str),
                labels=np.array([int(r['label']) for r in rows],dtype=np.int64),
                source_paths=np.array([r['source_path'] for r in rows],dtype=str),
                instance_labels=np.array([int(r['instance_label']) for r in rows],dtype=np.int64))
            for name,value in arrays.items():np.save(target/(name+'.npy'),value,allow_pickle=False)
            write_json(target/'COMPLETED.json',dict(source_manifest_sha256=sha(source),
                manifest_sha256=sha(target/'manifest.csv'),
                arrays_sha256={name+'.npy':sha(target/(name+'.npy')) for name in arrays},
                extraction_provenance_sha256=sha(root/'source_features'/'provenance.json')))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root',type=Path,required=True)
    p.add_argument('--usfm-repo-root',type=Path,required=True)
    p.add_argument('--ckpt',type=Path,required=True)
    p.add_argument('--model-cfg',default='Cls/vit');p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--num-workers',type=int,default=8)
    p.add_argument('--img-size',type=int,default=224);p.add_argument('--interpolation',default='bicubic')
    p.add_argument('--amp',action='store_true');a=p.parse_args()
    root=a.work_root.resolve();repo=a.usfm_repo_root.resolve();ckpt=a.ckpt.resolve()
    audit=json.loads((root/'construction_audit.json').read_text())
    source_csv=root/'source_images.csv'
    if sha(source_csv)!=audit['source_manifest_sha256']:raise ValueError('Source inventory changed')
    unique=read_csv(source_csv)
    for r in unique:
        if sha(r['source_path'])!=r['file_sha256'] or pixel_hash(r['source_path'])!=r['pixel_sha256']:
            raise ValueError('Source image changed: '+r['source_path'])
    cache=root/'source_features'
    if cache.exists():raise FileExistsError(f'Use a fresh construction directory: {cache}')
    cache.mkdir()
    rows=[dict(image_path=r['source_path'],source_path=r['source_path'],class_name='ulcer' if int(r['instance_label']) else 'gastritis',
        label=r['instance_label'],instance_label=r['instance_label'],patient_id=f'source_{i:05d}',split='external_test') for i,r in enumerate(unique)]
    input_csv=cache/'source_input.csv';write_csv(input_csv,rows)
    script=Path(__file__).with_name('extract_source_features.py')
    command=[sys.executable,str(script),'--images-csv',str(input_csv),'--out-root',str(cache),
        '--usfm-repo-root',str(repo),'--ckpt',str(ckpt),'--model-cfg',a.model_cfg,
        '--device',a.device,'--batch-size',str(a.batch_size),'--num-workers',str(a.num_workers),
        '--img-size',str(a.img_size),'--interpolation',a.interpolation]
    if a.amp:command.append('--amp')
    env=os.environ.copy();env['PYTHONPATH']=str(repo)+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run(command,cwd=repo,env=env,check=True)
    write_json(cache/'provenance.json',dict(command=command,checkpoint_sha256=sha(ckpt),
        extractor_sha256=sha(script),source_manifest_sha256=sha(source_csv),
        features_sha256=sha(cache/'features.npy'),note='Frozen eval-mode features reused by source identity; every cohort is inferred separately.'))
    expand(root,audit,unique,np.load(cache/'features.npy',allow_pickle=False))
    print('All cohort caches completed',flush=True)
if __name__=='__main__':main()
