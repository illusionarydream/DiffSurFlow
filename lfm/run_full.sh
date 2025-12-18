CUDA_VISIBLE_DEVICES=3 python main_pfm.py \
    --exp_name difflfm_full2D \
    --use_fast_recover \
    --diy1 1 \
    --file_path /mnt/data/quanyuhao/ho-particle-flow-maps/lfm/logs/difflfm_full2D_1000/checkpoints/ckpt_99.npz

# CUDA_VISIBLE_DEVICES=3 python main_pfm.py \
#     --exp_name difflfm_full2D_diff1 \
#     --use_fast_recover \
#     --diy1 4 \
#     # --file_path None

# CUDA_VISIBLE_DEVICES=3 python main_pfm.py \
#     --exp_name difflfm_full2D_diff2 \
#     --use_fast_recover \
#     --diy1 2 \
#     --file_path logs/difflfm_full2D_diff1/checkpoints/ckpt_49.npz

# CUDA_VISIBLE_DEVICES=3 python main_pfm.py \
#     --exp_name difflfm_full2D_diff4 \
#     --use_fast_recover \
#     --diy1 1 \
#     --file_path logs/difflfm_full2D_diff2/checkpoints/ckpt_49.npz