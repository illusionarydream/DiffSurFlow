CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_test3D_diff \
    --use_trick \
    --use_fast_recover \
    --diy1 1 
    # --file_path None

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_test3D_diff1 \
#     --use_trick \
#     --use_fast_recover \
#     --diy1 1 
#     # --file_path None

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_test3D_diff2 \
#     --use_trick \
#     --use_fast_recover \
#     --diy1 2 \
#     --file_path logs/difflfm_test3D_diff1/checkpoints/ckpt_99.npz

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_test3D_diff3 \
#     --use_trick \
#     --use_fast_recover \
#     --diy1 3 \
#     --file_path logs/difflfm_test3D_diff2/checkpoints/ckpt_99.npz

# for random_seed in 12 13 5 19
# do
#     CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#         --exp_name "difflfm_test3D_${random_seed}" \
#         --use_trick \
#         --use_fast_recover \
#         --diy1 ${random_seed}
# done