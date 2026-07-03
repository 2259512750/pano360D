# Baseline Run Commands

Assumed server layout:

```bash
export ROOT=/workspace/ywz/pano360D
export BASE=$ROOT/baseline

export M3D_ROOT=/workspace/datasets/Matterport3D_panorama
export S2D3D_ROOT=/workspace/datasets/stanford2d3d/compat
export HOLICITY_ROOT=/workspace/datasets/holicity

export SPLIT=$ROOT/datasets
export M3D_TRAIN=$SPLIT/matterport3d_train.txt
export M3D_EVAL=$SPLIT/matterport3d_val.txt
export S2D3D_TRAIN=$SPLIT/stanford2d3d_train.txt
export S2D3D_EVAL=$SPLIT/stanford2d3d_test.txt
export HOLICITY_TRAIN=$SPLIT/holicity_train.txt
export HOLICITY_EVAL=$SPLIT/holicity_val.txt
```

GPU convention used below:

- Training and in-training validation: `CUDA_VISIBLE_DEVICES=2,3`, batch size `8`, dataloader workers/threads `8`.
- Standalone test/evaluation: `CUDA_VISIBLE_DEVICES=2`.

Evaluation outputs:

- Metrics are saved automatically to `baseline/result/<model>-<dataset>/result.txt`.
- Add `--save_preds` to standalone evaluation commands when you need qualitative visualization later.
- `--save_preds` writes raw floating-point depth predictions in meters to `baseline/result/<model>-<dataset>/preds/*.npy`.
- The saved `.npy` files are not colorized. Keep colorization for the later visualization script so all models share the same `vmin/vmax` and colormap.

Qualitative visualization:

- Use `scripts/rank_qualitative_samples.py` from the project root to rank samples where Ours has the clearest local-region advantage over baseline predictions.
- The ranker now writes `patch_boxes` into the candidates CSV. These boxes are selected by sliding-window local improvement, so they are much better for qualitative figures than whole-image average ranking.
- Use `scripts/make_qualitative_figure.py --layout paper` from the project root to render paper-style RGB / prediction / GT columns with red/yellow zoomed patches.

```bash
cd "$ROOT"

python3 scripts/rank_qualitative_samples.py \
  --dataset matterport3d \
  --data-root "$M3D_ROOT" \
  --list "$M3D_EVAL" \
  --output-dir tmp/qualitative/matterport3d \
  --top-k 50 \
  --rank-by patch \
  --num-patches 2 \
  --patch-width 180 \
  --patch-height 120 \
  --patch-stride 8

python3 scripts/make_qualitative_figure.py \
  --dataset matterport3d \
  --data-root "$M3D_ROOT" \
  --samples tmp/qualitative/matterport3d/matterport3d_candidates.csv \
  --output-dir tmp/qualitative/matterport3d/figures \
  --max-samples 8 \
  --layout paper \
  --paper-preset compact \
  --gt-position after-ours \
  --zoom-resample bilinear \
  --invalid-fill nearest \
  --smooth-depth-sigma 0.8 \
  --methods "BiFuse,OmniFusion,PanoFormer,CRF360D,Ours" \
  --num-crops 2
```

Checkpoint convention:

- Commands labelled `Train` are followed by the matching `Test after training` command.
- For best-checkpoint tests, run training first and then use the generated path shown in the paired test command.
- If a training run uses a different `--name`, `--model_name`, or `--save_path`, update the paired test path accordingly.

Cost measurement:

- Use `baseline/measure_model_cost.py` for pure-forward params, MACs/FLOPs, latency, and FPS measurement.
- The cost script uses random input tensors and excludes dataloader, metrics, alignment, TTA, and file saving.
- FLOPs are profiled with `thop`. `macs_g` is the raw THOP MACs count; `flops_g` is reported as `2 * macs_g`.
- FLOPs and latency are measured with separate model instances to avoid cached sampling grids crossing devices.
- If a model has unsupported custom ops, `thop` is unavailable, or CUDA memory is not enough, add `--skip_flops` or `--skip_latency` and measure the remaining item separately.
- Default output is `baseline/result/model_cost/<model>-<dataset>.csv`.

## Status

| Model | Local weights found | Runnable datasets |
| --- | --- | --- |
| BiFuse | `save/BiFuse_Pretrained.pkl` | test all three with the added pano360D split evaluator |
| CRF360D | Matterport3D, Stanford2D3D | test Matterport3D/Stanford2D3D; train Holicity |
| OmniFusion | Stanford2D3D | test Stanford2D3D; train Matterport3D/Holicity |
| PanoFormer | Stanford2D3D | test Stanford2D3D; train Matterport3D/Holicity |
| NeWCRFs | none | train all three, pano360D loader support added |
| distortion-aware RGBW | Holicity | test Holicity; train Matterport3D/Stanford2D3D/Holicity |

## BiFuse

`main.py` is the original demo/inference entrypoint. Use the added `evaluate.py` below for quantitative comparison.

```bash
cd "$BASE/BiFuse"
CUDA_VISIBLE_DEVICES=2 python evaluate.py --dataset matterport3d --data_path "$M3D_ROOT" --list_path "$M3D_EVAL" --checkpoint_dir save --max_depth 10 --align_mode median_scale --save_preds
CUDA_VISIBLE_DEVICES=2 python evaluate.py --dataset stanford2d3d --data_path "$S2D3D_ROOT" --list_path "$S2D3D_EVAL" --checkpoint_dir save --max_depth 8 --align_mode median_scale --save_preds
CUDA_VISIBLE_DEVICES=2 python evaluate.py --dataset holicity --data_path "$HOLICITY_ROOT" --list_path "$HOLICITY_EVAL" --checkpoint_dir save --height 512 --width 1024 --max_depth 80 --align_mode median_scale --save_preds
```

## CRF360D

```bash
cd "$BASE/CRF360D"

# Test downloaded Matterport3D / Stanford2D3D weights.
CUDA_VISIBLE_DEVICES=2 python evaluate.py --config configs/test_matterport3d/panocrf_b5.yaml --load_weights_dir tmp/matterport3d --save_preds
CUDA_VISIBLE_DEVICES=2 python evaluate.py --config configs/test_stanford2d3d/panocrf_b5.yaml --load_weights_file tmp/stanford2d3d/model_s.pth --save_preds

# Train Holicity.
CUDA_VISIBLE_DEVICES=2,3 python train.py --config configs/train_holicity/b5_holicity.yaml --name b5_holicity --gpu 2,3

# Test after Holicity training.
CUDA_VISIBLE_DEVICES=2 python evaluate.py --config configs/test_holicity/panocrf_b5.yaml --load_weights_dir tmp/b5_holicity/best --save_preds
```

## OmniFusion

```bash
cd "$BASE/OmniFusion"

# Train Matterport3D.
CUDA_VISIBLE_DEVICES=2,3 python train_erp_depth.py --dataset matterport3d --input_dir "$M3D_ROOT" --trainfile "$M3D_TRAIN" --testfile "$M3D_EVAL" --save_path results/train_matterport3d --epochs 100 --batch 48 --patchsize 128,128

# Test after Matterport3D training.
CUDA_VISIBLE_DEVICES=2 python test.py --dataset matterport3d --input_dir "$M3D_ROOT" --trainfile "$M3D_TRAIN" --testfile "$M3D_EVAL" --checkpoint results/train_matterport3d/checkpoints/checkpoint_best.pth --patchsize 128,128 --save_preds --batch 24

# Test downloaded Stanford2D3D weights.
CUDA_VISIBLE_DEVICES=2 python test.py --dataset stanford2d3d --input_dir "$S2D3D_ROOT" --trainfile "$S2D3D_TRAIN" --testfile "$S2D3D_EVAL" --checkpoint checkpoint/Stanford_2iter.pth --save_preds --batch 24

# Train Holicity.
CUDA_VISIBLE_DEVICES=2,3 python train_erp_depth.py --dataset holicity --input_dir "$HOLICITY_ROOT" --trainfile "$HOLICITY_TRAIN" --testfile "$HOLICITY_EVAL" --save_path results/train_holicity --epochs 100 --batch 48 --patchsize 128,128

# Test after Holicity training.
CUDA_VISIBLE_DEVICES=2 python test.py --dataset holicity --input_dir "$HOLICITY_ROOT" --trainfile "$HOLICITY_TRAIN" --testfile "$HOLICITY_EVAL" --checkpoint results/train_holicity/checkpoints/checkpoint_best.pth --patchsize 128,128 --save_preds --batch 24
```

## PanoFormer

Use `evaluate.py` for the downloaded Stanford2D3D weights. `trains2d3d.py` in this checkout is validation-oriented, so do not use it as the main training command.

```bash
cd "$BASE/PanoFormer/PanoFormer"

# Train Matterport3D.
CUDA_VISIBLE_DEVICES=2,3 python train.py --dataset matterport3d --data_path "$M3D_ROOT" --train_list "$M3D_TRAIN" --val_list "$M3D_EVAL" --height 512 --width 1024 --batch_size 8 --num_workers 8 --num_epochs 200 --model_name matterport3d_train

# Test after Matterport3D training.
CUDA_VISIBLE_DEVICES=2 python evaluate.py --dataset matterport3d --data_path "$M3D_ROOT" --list_path "$M3D_EVAL" --height 512 --width 1024 --load_weights_dir tmp/matterport3d_train/models/weights_150/model.pth --batch_size 1 --num_workers 4 --save_preds

# Test downloaded Stanford2D3D weights.
CUDA_VISIBLE_DEVICES=2 python evaluate.py --dataset stanford2d3d --data_path "$S2D3D_ROOT" --list_path "$S2D3D_EVAL" --height 512 --width 1024 --load_weights_dir tmp_s2d3d/panodepth/models --batch_size 1 --num_workers 4 --save_preds

# Train Holicity.
CUDA_VISIBLE_DEVICES=2,3 python train.py --dataset holicity --data_path "$HOLICITY_ROOT" --train_list "$HOLICITY_TRAIN" --val_list "$HOLICITY_EVAL" --height 256 --width 512 --batch_size 8 --num_workers 8 --num_epochs 200 --model_name holicity_train

# Test after Holicity training.
CUDA_VISIBLE_DEVICES=2 python evaluate.py --dataset holicity --data_path "$HOLICITY_ROOT" --list_path "$HOLICITY_EVAL" --height 256 --width 512 --load_weights_dir tmp/holicity_train --batch_size 1 --num_workers 4 --save_preds
```

## NeWCRFs

No downloaded pano checkpoint was found. Set the Swin pretrained encoder path first:

```bash
export SWIN_LARGE_22K=/path/to/swin_large_patch4_window7_224_22k.pth
```

```bash
cd "$BASE/NeWCRFs"

# Train Matterport3D.
CUDA_VISIBLE_DEVICES=2,3 python newcrfs/train.py --dataset pano360d --pano_dataset matterport3d --data_path "$M3D_ROOT" --gt_path "$M3D_ROOT" --filenames_file "$M3D_TRAIN" --data_path_eval "$M3D_ROOT" --gt_path_eval "$M3D_ROOT" --filenames_file_eval "$M3D_EVAL" --input_height 512 --input_width 1024 --pretrain "$SWIN_LARGE_22K" --do_online_eval --batch_size 8 --num_threads 8 --model_name newcrfs_matterport3d --log_directory results

# Train Stanford2D3D.
CUDA_VISIBLE_DEVICES=2,3 python newcrfs/train.py --dataset pano360d --pano_dataset stanford2d3d --data_path "$S2D3D_ROOT" --gt_path "$S2D3D_ROOT" --filenames_file "$S2D3D_TRAIN" --data_path_eval "$S2D3D_ROOT" --gt_path_eval "$S2D3D_ROOT" --filenames_file_eval "$S2D3D_EVAL" --input_height 512 --input_width 1024 --pretrain "$SWIN_LARGE_22K" --do_online_eval --batch_size 8 --num_threads 8 --model_name newcrfs_stanford2d3d --log_directory results

# Train Holicity.
CUDA_VISIBLE_DEVICES=2,3 python newcrfs/train.py --dataset pano360d --pano_dataset holicity --data_path "$HOLICITY_ROOT" --gt_path "$HOLICITY_ROOT" --filenames_file "$HOLICITY_TRAIN" --data_path_eval "$HOLICITY_ROOT" --gt_path_eval "$HOLICITY_ROOT" --filenames_file_eval "$HOLICITY_EVAL" --input_height 512 --input_width 1024 --pretrain "$SWIN_LARGE_22K" --do_online_eval --batch_size 8 --num_threads 8 --model_name newcrfs_holicity --log_directory results
```

After training, use `eval.py` for standalone metric export and prediction saving. The online-eval best checkpoint filename contains the metric name and value, so pick the desired file under `results/<model_name>/`; for table reporting, `best_abs_rel` is usually the first choice.

```bash
cd "$BASE/NeWCRFs"

# Test after Matterport3D training.
CUDA_VISIBLE_DEVICES=2 python newcrfs/eval.py --dataset pano360d --pano_dataset matterport3d --data_path_eval "$M3D_ROOT" --gt_path_eval "$M3D_ROOT" --filenames_file_eval "$M3D_EVAL" --input_height 512 --input_width 1024 --checkpoint_path "$(ls -t results/newcrfs_matterport3d/model-*-best_abs_rel_* | head -n 1)" --save_preds

# Test after Stanford2D3D training.
CUDA_VISIBLE_DEVICES=2 python newcrfs/eval.py --dataset pano360d --pano_dataset stanford2d3d --data_path_eval "$S2D3D_ROOT" --gt_path_eval "$S2D3D_ROOT" --filenames_file_eval "$S2D3D_EVAL" --input_height 512 --input_width 1024 --checkpoint_path "$(ls -t results/newcrfs_stanford2d3d/model-*-best_abs_rel_* | head -n 1)" --save_preds

# Test after Holicity training.
CUDA_VISIBLE_DEVICES=2 python newcrfs/eval.py --dataset pano360d --pano_dataset holicity --data_path_eval "$HOLICITY_ROOT" --gt_path_eval "$HOLICITY_ROOT" --filenames_file_eval "$HOLICITY_EVAL" --input_height 512 --input_width 1024 --checkpoint_path "$(ls -t results/newcrfs_holicity/model-*-best_abs_rel_* | head -n 1)" --save_preds
```

## Distortion-Aware RGBW

Only a Holicity checkpoint is downloaded by default. Matterport3D and Stanford2D3D training now use pano360D split files. The new training setting uses `height=512,width=1024`, AMP, effective batch size `16`, micro-batch size `2`, 60 epochs, and physical GPUs 2/3 via `CUDA_VISIBLE_DEVICES=2,3`.

```bash
cd "$BASE/distortion-aware/panoformer_ho_rgbw/PanoFormer"

# Train Matterport3D.
CUDA_VISIBLE_DEVICES=2,3 python train.py --data matterport3d --data_path "$M3D_ROOT" --train_list "$M3D_TRAIN" --val_list "$M3D_EVAL" --height 512 --width 1024 --batch_size 16 --micro_batch_size 2 --num_workers 8 --epochs 60 --gpu_devices 0 1 --amp --model_name matterport3d_train

# Test after Matterport3D training. Adjust checkpoint index if epochs/save_frequency changed.
CUDA_VISIBLE_DEVICES=2 python train.py --data matterport3d --data_path "$M3D_ROOT" --list_path "$M3D_EVAL" --height 512 --width 1024 --batch_size 1 --num_workers 4 --gpu_devices 0 --amp --evaluate results/matterport3d.arch=transmodel2.epoch=60.bs=16.input=rgbw/checkpoint-59.pth.tar --save_preds

# Train Stanford2D3D.
CUDA_VISIBLE_DEVICES=2,3 python train.py --data stanford2d3d --data_path "$S2D3D_ROOT" --train_list "$S2D3D_TRAIN" --val_list "$S2D3D_EVAL" --height 512 --width 1024 --batch_size 16 --micro_batch_size 2 --num_workers 8 --epochs 60 --gpu_devices 0 1 --amp --model_name stanford2d3d_train

# Test after Stanford2D3D training. Adjust checkpoint index if epochs/save_frequency changed.
CUDA_VISIBLE_DEVICES=2 python train.py --data stanford2d3d --data_path "$S2D3D_ROOT" --list_path "$S2D3D_EVAL" --height 512 --width 1024 --batch_size 1 --num_workers 4 --gpu_devices 0 --amp --evaluate results/stanford2d3d.arch=transmodel2.epoch=60.bs=16.input=rgbw/checkpoint-59.pth.tar --save_preds

# Test downloaded Holicity weights.
CUDA_VISIBLE_DEVICES=2 python train.py --data holicity --data_path "$HOLICITY_ROOT" --list_path "$HOLICITY_EVAL" --height 256 --width 512 --batch_size 1 --num_workers 4 --evaluate network/binetwork/results/holi_bi_rgbw_cheak16/checkpoint-22.pth.tar --save_preds
```

## Params, FLOPs, And Latency

Examples below use batch size `1`, FP32, 30 warmup iterations, and 100 measured iterations. The CSV includes `params_m`, `macs_g`, `flops_g`, `latency_ms`, and `fps`.

```bash
cd "$BASE"

CUDA_VISIBLE_DEVICES=2 python measure_model_cost.py --model bifuse --dataset matterport3d --height 512 --width 1024
CUDA_VISIBLE_DEVICES=2 python measure_model_cost.py --model crf360d --dataset matterport3d --config CRF360D/configs/test_matterport3d/panocrf_b5.yaml --height 512 --width 1024
CUDA_VISIBLE_DEVICES=2 python measure_model_cost.py --model panoformer --dataset stanford2d3d --height 512 --width 1024
CUDA_VISIBLE_DEVICES=2 python measure_model_cost.py --model omnifusion --dataset stanford2d3d --height 512 --width 1024 --iter 2 --patchsize 128,128 --nrows 4 --fov 80,80
CUDA_VISIBLE_DEVICES=2 python measure_model_cost.py --model newcrfs --dataset holicity --height 512 --width 1024 --encoder large07

# Distortion-Aware restores the serialized model from the Matterport3D checkpoint.
CUDA_VISIBLE_DEVICES=2 python measure_model_cost.py --model distortion-aware --dataset matterport3d --height 512 --width 1024 --checkpoint "distortion-aware/panoformer_ho_rgbw/PanoFormer/results/matterport3d.arch=transmodel2.epoch=60.bs=16.input=rgbw/checkpoint-59.pth.tar"

# Rebuild the merged cost table after running the commands above.
python ../scripts/summarize_model_cost.py --root .. --output ../tmp/model_cost/model_cost_summary.md
python ../scripts/summarize_model_cost.py --root .. --format csv --output ../tmp/model_cost/model_cost_summary.csv
```
