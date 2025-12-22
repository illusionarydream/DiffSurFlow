CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_test2D_diff64 \
    --use_trick \
    --use_fast_recover \
    --diy1 64 \
    --diy2 1e-2
    # --file_path None

CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_test2D_diff16 \
    --use_trick \
    --use_fast_recover \
    --diy1 16 \
    --diy2 1e-2 \
    --file_path logs/difflfm_test2D_diff64/checkpoints/ckpt_49.npz

CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_test2D_diff4 \
    --use_trick \
    --use_fast_recover \
    --diy1 4 \
    --diy2 2e-3 \
    --file_path logs/difflfm_test2D_diff16/checkpoints/ckpt_49.npz


CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_test2D_diff1 \
    --use_trick \
    --use_fast_recover \
    --diy1 1 \
    --diy2 2e-4 \
    --file_path logs/difflfm_test2D_diff4/checkpoints/ckpt_49.npz

# for random_seed in 12 13 5 19
# do
#     CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
#         --exp_name "difflfm_test2D_${random_seed}" \
#         --use_trick \
#         --use_fast_recover \
#         --diy1 ${random_seed}
# done