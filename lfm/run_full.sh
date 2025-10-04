# CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
#     --exp_name difflfm_full3D \
#     --use_fast_recover 
    # --file_path logs/difflfm_full3D_32res/checkpoints/ckpt_29.npz

for theta in 0 0.7853981634 1.5707963268 2.3561944902
do
    CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
        --exp_name "difflfm_full3D_theta${theta}" \
        --use_fast_recover \
        --diy1 ${theta}
done