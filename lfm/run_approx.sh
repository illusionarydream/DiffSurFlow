# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_test3D \
#     --use_trick \
#     --use_fast_recover 
#     --file_path logs/difflfm_test3D/checkpoints/ckpt_49.npz

for theta in 0 0.7853981634 1.5707963268 2.3561944902 
do
    CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
        --exp_name "difflfm_test3D_theta${theta}" \
        --use_trick \
        --use_fast_recover \
        --diy1 ${theta}
done