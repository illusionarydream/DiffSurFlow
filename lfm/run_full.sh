CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_full3D_diff \
    --use_fast_recover \
    --diy1 1.57
    # --file_path logs/difflfm_full3D_32res/checkpoints/ckpt_29.npz

# for random_seed in 2.28 5.14
# do
#     CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
#         --exp_name "difflfm_full3D_${random_seed}" \
#         --use_fast_recover \
#         --diy1 ${random_seed}
# done