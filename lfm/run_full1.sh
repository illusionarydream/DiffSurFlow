# CUDA_VISIBLE_DEVICES=1 python main_pfm.py \
#     --exp_name difflfm_full3D \
#     --use_fast_recover 
    # --file_path logs/difflfm_full3D_32res/checkpoints/ckpt_29.npz

for theta in 3.1415926536 3.9269908170 4.7123889804 5.4977871438
do
    CUDA_VISIBLE_DEVICES=3 python main_pfm.py \
        --exp_name "difflfm_full3D_theta${theta}" \
        --use_fast_recover \
        --diy1 ${theta}
done