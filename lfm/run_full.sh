CUDA_VISIBLE_DEVICES=3 python main_pfm.py \
    --exp_name difflfm_full2D \
    --use_fast_recover \
    --diy1 1
    # --file_path logs/difflfm_full3D_32res/checkpoints/ckpt_29.npz

# for diy1 in 1 5 10 20 50
# do
#     CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
#         --exp_name "difflfm_full2D_${diy1}_forward_11272119" \
#         --use_fast_recover \
#         --diy1 ${diy1}
# done