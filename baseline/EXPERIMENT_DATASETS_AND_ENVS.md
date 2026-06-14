# Panorama Depth Experiment Control

This workspace treats `pano360D` as the reference model and uses its split files for the three comparison datasets.

## Shared Dataset Paths

| Dataset | Root path | Split files |
| --- | --- | --- |
| Matterport3D | `/workspace/datasets/Matterport3D_panorama/` | `/workspace/ywz/pano360D/datasets/matterport3d_{train,val,test}.txt` |
| Stanford2D3D | `/workspace/datasets/stanford2d3d/compat` | `/workspace/ywz/pano360D/datasets/stanford2d3d_{train,val,test}.txt` |
| Holicity | `/workspace/datasets/holicity/` | `/workspace/ywz/pano360D/datasets/holicity_{train,val,test}.txt` |

These defaults intentionally mirror the server-side `pano360D` configuration. If you run a quick local smoke test on this Mac, override `--data_path`, `--split_path`, `--train_list`, `--val_list`, or the yaml root/list fields at runtime.

For all baselines, the evaluation depth cap is fixed in meters: Matterport3D = `10.0`, Stanford2D3D = `8.0`, Holicity = `40.0`. Holicity data/model masks keep valid depths up to `80.0` m, while metrics are computed independently on `0.1`-`40.0` m.

For runnable per-model/per-dataset commands, see `BASELINE_RUN_COMMANDS.md`.

## Adapted Model Entrypoints

| Model | Adaptation | Example |
| --- | --- | --- |
| `CRF360D` | Added `datasets/holicity.py`, registered `holicity`, and rewired train/test yaml files to pano360D split paths. | `python3 train.py --config configs/train_holicity/b5_holicity.yaml` |
| `UniFuse` | Added `datasets/holicity.py`, added `--split_path`/`--list_path`, and registered `holicity` for train/eval. | `python3 train.py --dataset holicity --data_path /workspace/datasets/holicity/` |
| `PanoFormer` | Added `holicity.py`; `train.py`/`trains2d3d.py` accept dataset path/list/size args; added standalone `evaluate.py`. | `python3 evaluate.py --dataset holicity --data_path /workspace/datasets/holicity --list_path /workspace/ywz/pano360D/datasets/holicity_val.txt --height 256 --width 512 --load_weights_dir /path/to/weights` |
| `S2net` | Added `HolicityDatasetAug` and local dataset configs. | `python3 -m torch.distributed.launch --nproc_per_node=1 run_sp_monodepth_train.py -d /workspace/datasets/holicity -i /workspace/ywz/pano360D/datasets/holicity_train.txt -v /workspace/ywz/pano360D/datasets/holicity_val.txt -o train/holicity -c config/local_holicity.yaml` |
| `HoHoNet` | Added `PanoPairDepthDataset` and local configs for all three datasets. | `python3 train.py --cfg config/local_depth/HOHO_holicity.yaml` |
| `HRDFuse` | Added `data_loader_pano360d.py`; `train_fusion.py` now accepts `--dataset`, `--eval_only`, and checkpoint file/folder paths. | `python3 train_fusion.py --eval_only --dataset holicity --input_dir /workspace/datasets/holicity --trainfile /workspace/ywz/pano360D/datasets/holicity_train.txt --testfile /workspace/ywz/pano360D/datasets/holicity_val.txt --max_val 40` |
| `OmniFusion` | Added `data_loader_pano360d.py`; `train_erp_depth.py` and `test.py` now accept `--dataset`, server split paths, and checkpoint override. | `python3 test.py --dataset holicity --input_dir /workspace/datasets/holicity --testfile /workspace/ywz/pano360D/datasets/holicity_val.txt --checkpoint /path/to/checkpoint_best.pth` |
| `BiFuse` | `main.py` now accepts `--dataset`, `--data_path`, and `--list_path`, then reads the RGB paths from pano360D split rows for inference. | `python3 main.py --dataset holicity --data_path /workspace/datasets/holicity --list_path /workspace/ywz/pano360D/datasets/holicity_val.txt --checkpoint_dir /path/to/save --output_dir results/eval_holicity` |
| `EGformer` | Added `Pano360D_loader`; `evaluate_main.py --eval_data Pano360D` now consumes the same RGB/depth split pairs and unified depth caps. | `python3 evaluate_main.py --method EGformer --eval_data Pano360D --dataset holicity --data_path /workspace/datasets/holicity --list_path /workspace/ywz/pano360D/datasets/holicity_val.txt --max_depth 40 --checkpoint_path /path/to/checkpoint.pth --gpu 0 --rank 0` |
| `NeWCRFs` | `eval.py --dataset pano360d` now routes to a pano360D split adapter selected by `--pano_dataset`. | `python3 eval.py --dataset pano360d --pano_dataset holicity --data_path_eval /workspace/datasets/holicity --filenames_file_eval /workspace/ywz/pano360D/datasets/holicity_val.txt --checkpoint_path /path/to/checkpoint.pth --input_height 512 --input_width 1024` |
| `holicity_our_rgbw` | `train.py`/`Tester.py` now accept `--data_path`, `--list_path`, dataset names, and unified depth caps for the three pano360D split datasets. | `python3 train.py --data holicity --data_path /workspace/datasets/holicity --list_path /workspace/ywz/pano360D/datasets/holicity_val.txt --max_depth 80 --evaluate /path/to/checkpoint.pth.tar` |

## Environment Dependencies

| Model | Recommended environment |
| --- | --- |
| `pano360D`, `CRF360D` | Python 3.8+, PyTorch/torchvision with CUDA matching your GPU, `numpy`, `opencv-python`, `scipy`, `Pillow`, `tensorboardX`, `tqdm`, `matplotlib`, `open3d`, `pyyaml`, `timm`, `einops`, optional `thop`. |
| `UniFuse` | Original repo pins `torch==1.4.0`, `torchvision==0.5.0`; also needs `numpy`, `opencv-python`, `scipy`, `Pillow`, `tensorboardX`, `tqdm`, `matplotlib`, `open3d`. |
| `PanoFormer` | Original requirements: `pytorch==1.7.1`, `torchvision==0.8.2`, `tensorboardX==2.2`, `pyyaml`, `timm`, `tqdm`, `scipy`, `numpy`, `opencv-python-headless`; this checkout also imports `einops`, `open3d`, `SimpleITK`, `MedPy`, `Pillow`. |
| `S2net` | Python 3.7, PyTorch 1.8.2, CUDA 10.2 or CUDA 11.1 Docker path; needs `apex`, `MappedConvolutions`, `healpy`, `yacs`, `timm`, `einops`, `open3d`, `opencv-python`, `tensorboardX`, `pyquaternion`, `pyrender`, `plyfile`, `openexr`, `numba`, `h5py`. |
| `HoHoNet` | PyTorch/torchvision, `numpy`, `scipy`, `imageio`, `opencv-python`, `Pillow`, `yacs`, `natsort`, `scikit-learn`, `shapely`, optional `open3d`/`thop`. |
| `HRDFuse` | PyTorch/torchvision, `pytorch3d`, `mmcv`, `mmsegmentation`, `timm`, `einops`, `numpy`, `opencv-python`, `scipy`, `scikit-learn`, `tensorboard`, `matplotlib`. |
| `OmniFusion` | `OmniFusion/requirements.txt`: `matplotlib`, `mmcv`, `mmsegmentation`, `numpy`, `OpenEXR`, `scikit-learn`, `scipy`, `tensorboard`, `thop`, `timm`, `torch`, `torchvision`, `tqdm`; also imports `scikit-image`. |
| `BiFuse` | `pyyaml`, `tqdm`, `numpy`, `matplotlib`, `opencv-python`, `scipy`, `attrdict`, `tensorboardX==1.5`, `termcolor`, `scikit-image`, plus PyTorch/torchvision and `vispy` for visualization tools. |
| `EGformer` | Use `EGformer/depth_1.8.yaml`: Python 3.7, PyTorch 1.8.0 CUDA 11.1, torchvision 0.9.0, `fvcore`, `iopath`, `timm`, `einops`, `openexr`, `opencv-python`, `Pillow`, `scikit-image`, `shapely`, `toolz`, `visdom`, `pandas`, `open3d`. |
| `NeWCRFs` | Python 3.8, PyTorch 1.10.0 + torchvision + CUDA 11.1, `matplotlib`, `tqdm`, `tensorboardX`, `timm`, `mmcv`, `Pillow`, `scikit-image`. |
| `holicity_our_rgbw` | PyTorch/torchvision, `numpy`, `opencv-python`, `Pillow`, `scikit-image`, `tensorboardX`, `tqdm`, `matplotlib`, plus the original PanoFormer/RGBW model dependencies. |
