export OMP_NUM_THREADS=8

DATA_ROOT=${DATA_ROOT:-/workspace/datasets/Matterport3D_panorama}
EVAL_LIST=${EVAL_LIST:-/workspace/ywz/pano360D/datasets/matterport3d_val.txt}
OUT_DIR=${OUT_DIR:-eval/matterport3d}
CONFIG=${CONFIG:-config/local_matterport3d.yaml}
CKPT=${CKPT:?set CKPT to the S2net checkpoint path}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python3 run_sp_monodepth_infer_eval.py --eval_depth_map \
-d "$DATA_ROOT" \
-i "$EVAL_LIST" \
-o "$OUT_DIR" \
-c "$CONFIG" \
-m "$CKPT"
