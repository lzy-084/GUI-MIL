#!/usr/bin/env python3
"""Standalone classification evaluation of constructed patient cohorts.
Only NumPy, PyTorch, the supplied model definition and existing caches are required.
No MILLI, construction or summary script imports. Trusted checkpoints only.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import sys
from typing import Any, Mapping, Optional, Dict, Tuple
import json
import math
import statistics
from collections import Counter,defaultdict
from contextlib import nullcontext
from pathlib import Path
import numpy as np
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
    print("Loaded model configuration:", json.dumps(model_kwargs, ensure_ascii=False), flush=True)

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






def auc(labels,scores):
    # Mann-Whitney rank sum with average ranks for ties.
    order=sorted(zip(scores,labels),key=lambda pair:pair[0]); rank_sum=0.;i=0
    while i<len(order):
        j=i+1
        while j<len(order) and order[j][0]==order[i][0]:j+=1
        rank_sum+=sum(y for _,y in order[i:j])*(i+1+j)/2
        i=j
    positive=sum(labels);negative=len(labels)-positive
    return (rank_sum-positive*(positive+1)/2)/(positive*negative) if positive and negative else None

def metrics(rows,seed,ratio,bag_size=8):
    counts=Counter(r['outcome_type'] for r in rows)
    tp,fn,fp,tn=(counts[k] for k in ('TP','FN','FP','TN'))
    u=tp+fn;g=tn+fp
    if not u or g!=u*ratio:raise ValueError('Prediction class counts do not match ratio')
    recall=tp/u;specificity=tn/g;precision=tp/(tp+fp) if tp+fp else 0.
    return dict(seed=seed,class_ratio=f'1:{ratio}',num_images_per_patient=bag_size,num_patients=len(rows),
        ulcer_patients=u,gastritis_patients=g,TP=tp,FN=fn,FP=fp,TN=tn,
        TP_out_of_ulcer_patients=f'{tp}/{u}',FN_out_of_ulcer_patients=f'{fn}/{u}',
        FP_out_of_gastritis_patients=f'{fp}/{g}',TN_out_of_gastritis_patients=f'{tn}/{g}',
        predicted_ulcer_count=tp+fp,predicted_gastritis_count=tn+fn,
        accuracy=(tp+tn)/len(rows),sensitivity=recall,recall=recall,false_positive_rate=fp/g,
        specificity=specificity,precision=precision,balanced_accuracy=(recall+specificity)/2,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        roc_auc=auc([r['true_label'] for r in rows],[r['ulcer_score'] for r in rows]))

def load_ratio(root,seed,ratio,count,bag_size=8):
    folder=root/f'seed_{seed}'/'features'/f'ratio_1_{ratio}'
    done=json.loads((folder/'COMPLETED.json').read_text())
    for name,digest in done['arrays_sha256'].items():
        if sha(folder/name)!=digest:raise ValueError(f'Changed cache array: {folder/name}')
    if sha(folder/'manifest.csv')!=done['manifest_sha256']:raise ValueError('Changed cache manifest')
    source=root/f'seed_{seed}'/'cohorts'/f'ratio_1_{ratio}'/'patient_manifest.csv'
    if sha(source)!=done['source_manifest_sha256']:raise ValueError('Cohort changed after extraction')
    rows=read_csv(folder/'manifest.csv');groups=validate_rows(rows,count,ratio,bag_size)
    arrays={name:np.load(folder/(name+'.npy'),allow_pickle=False) for name in ['features','patients','labels','source_paths','instance_labels']}
    x=arrays['features']
    if x.ndim!=2 or len(x)!=len(rows) or not np.isfinite(x).all():raise ValueError('Invalid feature cache')
    if not all(len(v)==len(rows) for v in arrays.values()):raise ValueError('Cache lengths differ')
    for name,key in [('patients','patient_id'),('source_paths','source_path'),('labels','label'),('instance_labels','instance_label')]:
        expected=np.array([r[key] for r in rows],dtype=arrays[name].dtype)
        if not np.array_equal(arrays[name],expected):raise ValueError(f'Cache row misalignment: {name}')
    indices=defaultdict(list)
    for i,r in enumerate(rows):indices[r['patient_id']].append(i)
    return {pid:dict(label=int(bag[0]['label']),
        sources=tuple(r['source_path'] for r in bag),x=x[indices[pid]]) for pid,bag in groups.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root',type=Path,required=True)
    p.add_argument('--model-script',type=Path,required=True)
    p.add_argument('--checkpoint','--graph-checkpoint',dest='checkpoint',type=Path,required=True)
    p.add_argument('--model-config-json',type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--amp',action='store_true')
    a=p.parse_args()
    root=a.work_root.expanduser().resolve();out=root/'classification_results'
    if out.exists():raise FileExistsError(f'Results already exist: {out}')
    audit=json.loads((root/'construction_audit.json').read_text())
    bag_size=int(audit['bag_size'])
    if bag_size<1:raise ValueError('Invalid bag_size in construction audit')
    if not audit.get('gu_identity_fixed_across_seeds_and_ratios'):
        raise ValueError('Reconstruct cohorts with the fixed-GU mapping constructor')
    if sha(root/'gu_patient_mapping.csv') != audit['gu_mapping_sha256']:
        raise ValueError('GU mapping changed')
    global torch
    import torch
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('Requested CUDA is unavailable')
    project=load_project_module(a.model_script.expanduser().resolve())
    checkpoint=a.checkpoint.expanduser().resolve()
    payload=load_checkpoint(checkpoint,torch.device('cpu'))
    external=json.loads(a.model_config_json.read_text()) if a.model_config_json else None
    if not audit.get('each_seed_ratio_independently_sampled'):
        raise ValueError('This evaluator requires independently constructed seed x ratio cohorts')
    all_metrics=[];model=None;model_details=None;classifier=None;inferred_patients=0
    for seed in audit['seeds']:
        seed_metrics=[]
        for ratio in sorted(audit['ratios']):
            items=load_ratio(root,seed,ratio,audit['num_positive'],bag_size)
            if model is None:
                dim=next(iter(items.values()))['x'].shape[1]
                model,classifier,prototypes,model_details=build_model_from_checkpoint(project,payload,dim,device,external)
                if classifier!='mlp':raise ValueError('This experiment expects the MLP classification head')
                model.eval().requires_grad_(False)
            predictions={}
            for index,(pid,item) in enumerate(sorted(items.items()),1):
                x=torch.from_numpy(item['x'].astype(np.float32)).unsqueeze(0).to(device)
                mask=torch.ones((1,bag_size),dtype=torch.bool,device=device)
                context=torch.autocast('cuda',dtype=torch.float16) if a.amp and device.type=='cuda' else nullcontext()
                with torch.inference_mode(),context: logits=model(x,mask,return_attn=False)['logits']
                values=logits[0].float().cpu().numpy()
                if values.shape!=(2,) or not np.isfinite(values).all():raise ValueError('Invalid binary logits')
                score=float(values[1]-values[0]);pred=int(np.argmax(values));label=item['label']
                probability=math.exp(-np.logaddexp(0.,-score))
                outcome={(1,1):'TP',(1,0):'FN',(0,1):'FP',(0,0):'TN'}[(label,pred)]
                predictions[pid]=dict(patient_id=pid,true_label=label,pred_label=pred,outcome_type=outcome,
                    gastritis_logit=float(values[0]),ulcer_logit=float(values[1]),ulcer_score=score,ulcer_probability=probability)
                if index%100==0 or index==len(items):print(f'seed={seed} ratio=1:{ratio}: {index}/{len(items)} patients',flush=True)
            rows=[dict(predictions[pid],seed=seed,class_ratio=f'1:{ratio}') for pid in sorted(items)]
            m=metrics(rows,seed,ratio,bag_size)
            folder=out/f'seed_{seed}'/f'ratio_1_{ratio}'
            write_csv(folder/'patient_predictions.csv',rows)
            write_json(folder/'classification_metrics.json',m)
            all_metrics.append(m);seed_metrics.append(m);inferred_patients+=len(items)
        write_csv(out/f'seed_{seed}'/'classification_by_ratio.csv',seed_metrics)
    write_csv(out/'classification_by_ratio_and_seed.csv',all_metrics)
    names=['TP','FN','FP','TN','accuracy','sensitivity','recall','false_positive_rate','specificity','precision','balanced_accuracy','f1','roc_auc']
    summaries=[]
    for ratio in sorted(audit['ratios']):
        rr=[r for r in all_metrics if r['class_ratio']==f'1:{ratio}'];record=dict(class_ratio=f'1:{ratio}',num_images_per_patient=bag_size,num_rounds=len(rr))
        for name in names:
            vals=[r[name] for r in rr if r[name] is not None]
            record[name+'_mean']=statistics.mean(vals) if vals else None
            record[name+'_std']=statistics.stdev(vals) if len(vals)>1 else None
        summaries.append(record)
    write_csv(out/'classification_mean_std.csv',summaries)
    write_json(out/'evaluation_provenance.json',dict(status='passed',model_script=str(a.model_script.resolve()),
        model_script_sha256=sha(a.model_script),checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        bag_size=bag_size,evaluator_script_sha256=sha(Path(__file__)),model_kwargs=model_details,amp=a.amp,
        construction_audit_sha256=sha(root/'construction_audit.json'),seeds=audit['seeds'],ratios=audit['ratios'],
        prediction_rule='argmax two logits, ties -> class 0',patient_score='ulcer_logit - gastritis_logit',
        actual_patient_bags_inferred=inferred_patients,std_ddof=1,
        inference='every seed x ratio cohort inferred separately; no cross-ratio prediction reuse'))
    print(f'Saved classification results: {out}',flush=True)

if __name__=='__main__':main()
