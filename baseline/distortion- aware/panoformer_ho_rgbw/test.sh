export CUDA_VISIBLE_DEVICES=0,1,2
export CUDA_LAUNCH_BLOCKING=1

torchrun --nproc_per_node=1 ./PanoFormer/main_test.py \
         --evaluate /home/qy/PycharmProject/panorformer/PanoFormer/result/YESholi_trasmodel2_rgbw_4090/model_best.pth.tar