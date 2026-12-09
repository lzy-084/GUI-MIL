#!/usr/bin/env python3
"""Summarize per-cohort metrics, then mean and sample SD across construction seeds.
Empty TP/FN subsets are missing observations, never zeros. Not a stability ranking.
"""
import argparse,csv,json,math,statistics
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows:raise ValueError('No summary rows')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def finite_value(v):
    if v is None or v=='':return None
    value=float(v)
    return value if math.isfinite(value) else None


def aggregate(rows,keys,metrics,expected_seeds):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    output=[]
    for key,rr in sorted(groups.items()):
        if len(rr)!=len(expected_seeds) or {int(r['construction_seed']) for r in rr}!=set(expected_seeds):
            raise ValueError(f'Missing/duplicate seeds for {key}')
        record=dict(zip(keys,key));record['num_rounds']=len(rr)
        for metric in metrics:
            values=[finite_value(r.get(metric)) for r in rr];values=[v for v in values if v is not None]
            record[metric+'_mean']=statistics.mean(values) if values else None
            record[metric+'_std']=statistics.stdev(values) if len(values)>1 else None
            record[metric+'_valid_rounds']=len(values)
        output.append(record)
    return output


def summarize(root,output):
    construction=json.loads((root/'construction_summary.json').read_text())
    seeds = construction.get('seeds')
    sizes = construction.get('bag_sizes')
    
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError('Seeds must contain distinct integers')
    
    if (
        not isinstance(sizes, list)
        or not sizes
        or any(type(n) is not int or n < 2 for n in sizes)
        or len(set(sizes)) != len(sizes)
    ):
        raise ValueError('Bag sizes must contain distinct integers >= 2')
    
    sizes = sorted(sizes)
    classification=[];explanation=[];identities=set();inference_modes=set()
    for seed in seeds:
        folder=root/f'seed_{seed}'/'results'
        report=json.loads((folder/'overall_metrics.json').read_text())
        if report.get('status')!='passed':raise ValueError(f'Incomplete seed {seed}')
        identities.add((report['checkpoint_sha256'],report['model_script_sha256'],json.dumps(report['model'],sort_keys=True)))
        inference_modes.add(report['amp'])
        cr=read_csv(folder/'classification_by_n.csv');er=read_csv(folder/'explanation_by_n.csv')
        if len(cr)!=len(sizes) or sorted(int(r['num_images']) for r in cr)!=sizes:raise ValueError(f'Incomplete classification: {seed}')
        expected={(n,subset,method) for n in sizes for subset in ('all_true_ulcer','true_positive','false_negative') for method in ('attention','lono')}
        actual={(int(r['num_images']),r['subset'],r['method']) for r in er}
        if actual!=expected or len(er)!=len(expected):raise ValueError(f'Incomplete explanation: {seed}')
        for r in cr:
            n=int(r['num_images']);cohort=next(x for x in construction['cohorts'] if int(x['construction_seed'])==seed and int(x['bag_size'])==n)
            if int(r['num_patients'])!=int(cohort['positive_patients'])+int(cohort['negative_patients']):raise ValueError('Patient count mismatch')
            if int(r['TP'])+int(r['FN'])!=int(cohort['positive_patients']):raise ValueError('GU count mismatch')
            if int(r['TN'])+int(r['FP'])!=int(cohort['negative_patients']):raise ValueError('Gastritis count mismatch')
            r['construction_seed']=seed;classification.append(r)
        for r in er:
            r['construction_seed']=seed
            if int(r['num_patients'])==0:
                for k in list(r):
                    if k not in ('num_images','subset','method','num_patients','construction_seed'):r[k]=''
            explanation.append(r)
    if len(identities)!=1 or len(inference_modes)!=1:raise ValueError('Checkpoint/model/precision differ across seeds')
    output=Path(output)
    if output.exists():raise FileExistsError(f'Use a new summary directory: {output}')
    output.mkdir(parents=True)
    cm=['TP','FN','FP','TN','accuracy','sensitivity','specificity','precision','balanced_accuracy','f1','roc_auc']
    em=['num_patients','mean_best_ulcer_rank','median_best_ulcer_rank','mean_normalized_rank','median_normalized_rank',
        'mean_reciprocal_rank','top1_hit_rate','top2_hit_rate','top3_hit_rate','top4_hit_rate']
    write_csv(output/'classification_by_n_and_seed.csv',classification)
    write_csv(output/'explanation_by_n_and_seed.csv',explanation)
    write_csv(output/'classification_mean_std.csv',aggregate(classification,['num_images'],cm,seeds))
    write_csv(output/'explanation_mean_std.csv',aggregate(explanation,['num_images','subset','method'],em,seeds))
    payload=dict(status='passed',seeds=seeds,bag_sizes=sizes,num_rounds=len(seeds),std_ddof=1,
        aggregation='Compute each cohort metric first, then unweighted mean/sample SD across seeds; no pooling across seeds',
        empty_subset_policy='Missing metrics; valid_rounds reports available cohorts. Not zero.',
        topk_policy='K <= floor(N/2); unavailable K is empty',
        patient_score='ulcer_logit - gastritis_logit',
        note='Construction seeds reuse source images; cohorts are not independent clinical datasets.')
    (output/'summary_audit.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved summary: {output}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work-root',type=Path,required=True)
    p.add_argument('--output-root',type=Path);a=p.parse_args();root=a.work_root.expanduser().resolve()
    summarize(root,a.output_root or root/'summary')


if __name__=='__main__':main()
