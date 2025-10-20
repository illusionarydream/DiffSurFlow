CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
    --exp_name difflfm_test3D \
    --use_trick \
    --use_fast_recover \
    --diy1 0.7
#     --file_path logs/difflfm_test3D/checkpoints/ckpt_49.npz

# for theta in 0.4 -0.4
# do
#     CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#         --exp_name "difflfm_test3D_${theta}" \
#         --use_trick \
#         --use_fast_recover \
#         --diy1 ${theta}
# done