#!/usr/bin/env bash
set -euo pipefail
python "/root/autodl-tmp/USFM/util/image_classification_experiment/image_classifier.py" prepare \
  --ulcer-dir "/root/autodl-tmp/USFM/patient_cohort_experiment/sources/胃溃疡" \
  --gastritis-dir "/root/autodl-tmp/胃炎胃溃疡数据汇总/胃炎胃溃疡二分类/二分类/胃炎" \
  --normal-dir "/root/autodl-tmp/胃炎胃溃疡数据汇总/正常胃" \
  --test-manifest "/root/autodl-tmp/USFM/data/usfm_datasets/Cls/gastric_ulcer_graph_split/features/manifest.csv" \
  --output-root "/root/autodl-tmp/USFM/image_classification_experiment_outputs"

python "/root/autodl-tmp/USFM/util/image_classification_experiment/image_classifier.py" train \
  --work-root "/root/autodl-tmp/USFM/image_classification_experiment_outputs" \
  --architectures resnet50 densenet121 \
  --balances weighted_ce sampler \
  --seeds 2026 --epochs 100 --patience 20 \
  --device cuda:0 --batch-size 32 --workers 4

python "/root/autodl-tmp/USFM/util/image_classification_experiment/image_classifier.py" evaluate \
  --work-root "/root/autodl-tmp/USFM/image_classification_experiment_outputs" \
  --device cuda:0 --batch-size 32 --workers 4
