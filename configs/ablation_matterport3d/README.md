# Matterport3D Ablation Experiments

This directory contains Matterport3D ablation configs, paper preset rows, and table-building commands.

Run all commands on the remote server from the project root:

```bash
cd /workspace/ywz/pano360D
```

Current rules:

- `Ours` is not retrained for ablation tables. Its metrics are read from `/workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt`.
- Local ablation rows disable `eval_align` and RGB-guided `guided_upsample`.
- Params and latency are rendered only in the fusion-module table. They stay as `-` placeholders unless an optional cost CSV is explicitly passed.
- Encoder, branch-number, and decoder ablation tables contain only `Abs Rel`, `Sq Rel`, `RMSE`, `delta1`, `delta2`, and `delta3`.

Execution order:

1. Prepare configs.
2. Train local ablation rows.
3. Evaluate local ablation rows.
4. Build final tables.

## 1. Prepare

Generate or refresh configs:

```bash
python3 scripts/create_matterport_ablation_configs.py
```

Check whether the server's `timm` version contains the encoder names used in the configs:

```bash
python3 - <<'PY'
import timm
for pattern in ["*efficientvit*", "*pvt*", "*mobileone*"]:
    print(pattern, timm.list_models(pattern)[:30])
PY
```

If a name is missing, edit `cnn_model` or `vit_model` in the corresponding YAML before training.

On the current server, `efficientvit_b0` and `mobileone_s0` are available in `timm`. The second transformer ablation uses `pvt_v2_b0`; verify it with the command above before training.

## 2. Train Local Rows

All local experiment folders use this naming rule:

```text
/workspace/ywz/pano360D/tmp/ablation_matterport3d_${name}/best
```

Encoder table rows:

```bash
for name in \
  encoder_convnext_efficientvit \
  encoder_convnext_pvt \
  encoder_resnet_vit \
  encoder_mobileone_vit
do
  python3 train.py \
    --config configs/ablation_matterport3d/${name}.yaml \
    --name ablation_matterport3d_${name} \
    --gpu 2,3
done
```

Branch-number table rows:

```bash
for name in \
  branch_cnn_only \
  branch_vit_only
do
  python3 train.py \
    --config configs/ablation_matterport3d/${name}.yaml \
    --name ablation_matterport3d_${name} \
    --gpu 2,3
done
```

Fusion table rows that need local training:

```bash
for name in \
  fusion_add_conv \
  fusion_cat_conv
do
  python3 train.py \
    --config configs/ablation_matterport3d/${name}.yaml \
    --name ablation_matterport3d_${name} \
    --gpu 2,3
done
```

Decoder table row that needs local training:

```bash
for name in \
  decoder_regular_mhsa
do
  python3 train.py \
    --config configs/ablation_matterport3d/${name}.yaml \
    --name ablation_matterport3d_${name} \
    --gpu 2,3
done
```

## 3. Evaluate Local Rows

Evaluate all locally trained rows in table order:

```bash
for name in \
  encoder_convnext_efficientvit \
  encoder_convnext_pvt \
  encoder_resnet_vit \
  encoder_mobileone_vit \
  branch_cnn_only \
  branch_vit_only \
  fusion_add_conv \
  fusion_cat_conv \
  decoder_regular_mhsa
do
  python3 scripts/create_eval_config_from_train.py \
    --train-config configs/ablation_matterport3d/${name}.yaml \
    --weights /workspace/ywz/pano360D/tmp/ablation_matterport3d_${name}/best \
    --output /workspace/ywz/pano360D/tmp/eval_configs/${name}.yaml \
    --split test \
    --save-dir /workspace/ywz/pano360D/tmp/eval_${name}

  python3 evaluate.py \
    --config /workspace/ywz/pano360D/tmp/eval_configs/${name}.yaml \
    --gpu 2
done
```

Each row writes accuracy metrics to:

```text
/workspace/ywz/pano360D/tmp/eval_${name}/result.txt
```

`Ours` should already have been evaluated separately at:

```text
/workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt
```

For a fair ablation table, regenerate this `Ours` result with `eval_align.enabled: false` and `postprocess.guided_upsample.enabled: false` as well. Do not mix an older aligned/post-processed `Ours` result with the local ablation rows.

## 4. Build Final Tables

Measure module-level Params/Latency for the rows that need cost numbers:

```bash
python3 scripts/measure_matterport_ablation_costs.py \
  --gpu 2 \
  --height 512 \
  --width 1024 \
  --fusion-channels 64 \
  --fusion-feature-scale 4 \
  --attention-channels 512 \
  --attention-heads 16 \
  --attention-feature-scale 32 \
  --warmup 30 \
  --iters 100 \
  --build-table \
  --output /workspace/ywz/pano360D/tmp/model_cost/matterport_ablation_module_costs.csv \
  --table-output /workspace/ywz/pano360D/tmp/matterport_ablation_tables.tex
```

This measures only the compared operators, not the whole model.
For the feature-fusion table, it benchmarks one fusion operator per row with matched feature inputs at default `C=64` and `H/4 x W/4` resolution.
For the decoder table, it benchmarks one attention / CRF-attention operator per row with matched feature inputs at default `C=512` and `H/32 x W/32` resolution.
Encoders, four-scale wrappers, repeated decoder layers, FFNs, depth heads, and unrelated upsampling layers are excluded from these cost numbers.
For `360CRF`, SWT/rotation window construction is also excluded because this cost is strictly for the attention calculation operator.
`Elite360D` uses a direct B2F implementation from the paper equations with default `C=64` and `N=80`; the official Elite360D source code is not included in this checkout.

Before local training finishes, this prints preset paper rows, the existing `Ours` row if `/workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt` exists, and `-` placeholders for rows that still need local training:

```bash
python3 scripts/build_matterport_ablation_tables.py \
  --ours-result /workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt \
  --format latex \
  --output /workspace/ywz/pano360D/tmp/matterport_ablation_tables.tex
```

After local evaluation, build final tables:

```bash
python3 scripts/build_matterport_ablation_tables.py \
  --ours-result /workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt \
  --cost-csv /workspace/ywz/pano360D/tmp/model_cost/matterport_ablation_module_costs.csv \
  --result encoder_convnext_efficientvit=/workspace/ywz/pano360D/tmp/eval_encoder_convnext_efficientvit/result.txt \
  --result encoder_convnext_pvt=/workspace/ywz/pano360D/tmp/eval_encoder_convnext_pvt/result.txt \
  --result encoder_resnet_vit=/workspace/ywz/pano360D/tmp/eval_encoder_resnet_vit/result.txt \
  --result encoder_mobileone_vit=/workspace/ywz/pano360D/tmp/eval_encoder_mobileone_vit/result.txt \
  --result branch_cnn_only=/workspace/ywz/pano360D/tmp/eval_branch_cnn_only/result.txt \
  --result branch_vit_only=/workspace/ywz/pano360D/tmp/eval_branch_vit_only/result.txt \
  --result fusion_add_conv=/workspace/ywz/pano360D/tmp/eval_fusion_add_conv/result.txt \
  --result fusion_cat_conv=/workspace/ywz/pano360D/tmp/eval_fusion_cat_conv/result.txt \
  --result decoder_regular_mhsa=/workspace/ywz/pano360D/tmp/eval_decoder_regular_mhsa/result.txt \
  --format latex \
  --output /workspace/ywz/pano360D/tmp/matterport_ablation_tables.tex
```

Alternative: manually fill the local rows in one CSV and build tables from it:

```bash
python3 scripts/build_matterport_ablation_tables.py \
  --ours-result /workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt \
  --cost-csv /workspace/ywz/pano360D/tmp/model_cost/matterport_ablation_module_costs.csv \
  --trained-csv configs/ablation_matterport3d/trained_results_template.csv \
  --format latex \
  --output /workspace/ywz/pano360D/tmp/matterport_ablation_tables.tex
```

The final table columns are:

```text
Encoder/Branch-number tables:
Setting | CNN Branch | Transformer Branch | Abs Rel | Sq Rel | RMSE | delta1 | delta2 | delta3

Fusion table:
Method | Params (M) | Latency (ms) | Abs Rel | Sq Rel | RMSE | delta1 | delta2 | delta3

Decoder table:
Method | Params (M) | Latency (ms) | Abs Rel | Sq Rel | RMSE | delta1 | delta2 | delta3
```

## Preset Paper Rows

These rows are not locally trained:

- Fusion table: `BiFuse`, `UniFuse`, `GLPanoDepth`, and `Distortion-Aware`.
- Decoder table: `NeWCRFs`, `PanoFormer`, `Elite360D`, and `360CRF`.
- All tables: `Ours`, loaded from `/workspace/ywz/pano360D/tmp/eval_matterport3d/result.txt`.
- `Ours` is separated from comparison rows by a horizontal rule in the generated LaTeX tables.

`Distortion-Aware` is intentionally filled with the PanoFormer Matterport3D row, following the current experiment plan. Missing paper metrics, Params, or latency are rendered as `-`.
