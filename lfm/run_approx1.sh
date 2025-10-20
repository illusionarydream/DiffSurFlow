# CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
#     --exp_name difflfm_test3D \
#     --use_trick \
#     --use_fast_recover 
#     --file_path logs/difflfm_test3D/checkpoints/ckpt_49.npz

for theta in 3.1415926536 3.9269908170 4.7123889804 5.4977871438
do
    CUDA_VISIBLE_DEVICES=2 python main_pfm.py \
        --exp_name "difflfm_test3D_theta${theta}" \
        --use_trick \
        --use_fast_recover \
        --diy1 ${theta}
done