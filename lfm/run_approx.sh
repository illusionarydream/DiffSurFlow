CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
    --exp_name difflfm_test2D_diff \
    --use_trick \
    --use_fast_recover \
    --diy1 1 \
    --file_path logs/logs1/12112137/difflfm_test2D_diff_1024/checkpoints/ckpt_49.npz

# CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
#     --exp_name difflfm_test2D_diff1 \
#     --use_trick \
#     --use_fast_recover \
#     --diy1 4 \
#     # --file_path None

# CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
#     --exp_name difflfm_test2D_diff2 \
#     --use_trick \
#     --use_fast_recover \
#     --diy1 2 \
#     --file_path logs/difflfm_test2D_diff1/checkpoints/ckpt_49.npz

# CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
#     --exp_name difflfm_test2D_diff4 \
#     --use_trick \
#     --use_fast_recover \
#     --diy1 1 \
#     --file_path logs/difflfm_test2D_diff2/checkpoints/ckpt_49.npz

# for random_seed in 12 13 5 19
# do
#     CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
#         --exp_name "difflfm_test2D_${random_seed}" \
#         --use_trick \
#         --use_fast_recover \
#         --diy1 ${random_seed}
# done