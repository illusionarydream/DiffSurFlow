CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
    --exp_name difflfm_test3D \
    --use_trick \
    --use_fast_recover \
    --diy1 0.7
    # --file_path logs/difflfm_test3D_1.57/checkpoints/ckpt_99.npz

# for theta in 0.0 1.57
# do
#     CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
#         --exp_name "difflfm_test3D_${theta}" \
#         --use_trick \
#         --use_fast_recover \
#         --diy1 ${theta}
# done