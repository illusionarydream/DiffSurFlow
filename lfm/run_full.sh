# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_full3D_diff \
#     --use_fast_recover \
#     --diy1 1 \
#     --file_path logs/log0/12082013/difflfm_test3D_diff4/checkpoints/ckpt_49.npz

CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_test3D_diff \
    --use_fast_recover \
    --use_trick \
    --diy1 1 \
    --file_path logs/log0/12082013/difflfm_test3D_diff4/checkpoints/ckpt_49.npz

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_full3D_diff1 \
#     --use_fast_recover \
#     --diy2 1e-3 \
#     --diy1 4 
    # --file_path None

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_full3D_diff2 \
#     --use_fast_recover \
#     --diy2 5e-4 \
#     --diy1 2 \
#     --file_path logs/difflfm_full3D_diff1/checkpoints/ckpt_49.npz

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_full3D_diff4 \
#     --use_fast_recover \
#     --diy2 2e-4 \
#     --diy1 1 \
#     --file_path logs/difflfm_full3D_diff2/checkpoints/ckpt_49.npz

# for random_seed in 2.28 5.14
# do
#     CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
#         --exp_name "difflfm_full3D_${random_seed}" \
#         --use_fast_recover \
#         --diy1 ${random_seed}
# done