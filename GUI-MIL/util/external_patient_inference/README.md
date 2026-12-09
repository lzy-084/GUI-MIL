# 胃充盈造影外部推理

每个一级子目录对应一个患者袋，其下的图片会递归读取。读取 PNG、JPEG、BMP、TIFF 和 WebP。患者袋保留现有图像数量。胃部 mask 为可选输入，生成的清单默认留空。所有输出目录都应使用新目录或空目录。

## AutoDL 上运行

将本包解压到 `/root/autodl-tmp/`，进入既有 USFM Python 环境。在下列命令中替换裁剪目录和患者分类权重路径。使用论文主结果对应的 `best.pt`、原模型定义和原预测阈值。

```bash
cd /root/autodl-tmp/USFM
PIPELINE=/root/autodl-tmp/external_patient_inference/run_external.py
CROPPED_ROOT='/root/autodl-tmp/胃充盈造影_cropped'
RUN_ROOT='/root/autodl-tmp/gastric_external_run1'
GRAPH_CKPT='/替换为论文主模型的实际路径/best.pt'

python "$PIPELINE" manifest \
  --external-root "$CROPPED_ROOT" \
  --output-root "$RUN_ROOT/input"

python "$PIPELINE" extract \
  --manifest "$RUN_ROOT/input/manifest.csv" \
  --usfm-repo-root "$PWD" \
  --ckpt "$PWD/assets/FMweight/USFM_latest.pth" \
  --output-root "$RUN_ROOT/features" \
  --device cuda:0 --batch-size 32

python "$PIPELINE" predict \
  --feature-root "$RUN_ROOT/features" \
  --project-root "$PWD" \
  --model-script "$PWD/util/run_graph_ablation.py" \
  --checkpoint "$GRAPH_CKPT" \
  --output-root "$RUN_ROOT/results" \
  --device cuda:0 --threshold 0.5
```

## 混入完整的阳性患者袋

将已确认阳性的患者文件夹放在一个独立目录下。阳性图像沿用训练时的图像预处理。外部阳性来源选 `external`。原数据中从未参与训练、验证或调参的阳性测试患者选 `internal-test`。混合运行时为 `RUN_ROOT` 使用新路径，用下面的命令替换第一条 `manifest` 命令，然后运行同样的 `extract` 和 `predict`。

```bash
python "$PIPELINE" manifest \
  --external-root "$CROPPED_ROOT" \
  --positive-root /root/autodl-tmp/positive_patient_bags \
  --positive-source internal-test \
  --output-root "$RUN_ROOT/input"
```

模型独立预测每个患者袋。来源字段用于导出和评估。混入的内部阳性袋可用于核对流程和阳性响应，外部评估时按来源排除这些袋。若新增阳性来自外部，报告时保留它的来源和病例选择方式。

## 输出

- `patient_predictions.csv` 包含每袋来源、图像数、溃疡 logit margin、溃疡概率和预测类别。
- `lono_scores.csv` 包含逐图删点后的 logit margin 降幅和排名。单图袋的 LONO 留空。
- `summary.json` 含各来源的袋数、图像数及预测阳性数量。外部真值未知时，可查看预测分布。
- `doctor_review.csv` 为无预测结果的阅片表。依据独立参考标签填 `label` 列，胃溃疡填 `1`，符合阴性参考定义填 `0`，不确定的留空。
- `review_images/` 按导出的患者袋编号保存实际输入图像。原始对应路径见 `input_manifest.csv`。
- `run_config.json` 记录模型配置、权重校验值、预处理和阈值。

取得参考标签后，按来源评估原始外部患者。例如：

```bash
python "$PIPELINE" evaluate \
  --predictions "$RUN_ROOT/results/patient_predictions.csv" \
  --labels "$RUN_ROOT/results/doctor_review.csv" \
  --source external_cropped \
  --reference-basis '填写实际参考依据' \
  --output-root "$RUN_ROOT/evaluation_external"
```

`--source` 可重复传入，例如加上 `--source external_positive` 以合并两个外部来源。评估只使用具有明确参考标签的病例。查看 `metrics.json` 中的标签覆盖数和混淆矩阵。
