export CUDA_VISIBLE_DEVICES=2

# res_list=(64 16 4 1)
# lr_list=(1e-2 1e-3 5e-4 1e-4)

# prev_ckpt=None

# for i in "${!res_list[@]}"; do
#     res=${res_list[$i]}
#     lr=${lr_list[$i]}
#     exp_name="difflfm_full2D_diff${res}"
    
#     echo "Running experiment: $exp_name with res=$res and lr=$lr"
    
#     python main_pfm.py \
#         --exp_name $exp_name \
#         --use_fast_recover \
#         --diy1 $res \
#         --diy2 $lr \
#         $( [ "$prev_ckpt" != "None" ] && echo "--file_path $prev_ckpt" )
    
#     prev_ckpt="logs/${exp_name}/checkpoints/ckpt_99.npz"
# done

python main_pfm.py \
        --exp_name difflfm_viz0 \
        --use_fast_recover \
        --diy1 1 \
        --diy2 1e-2 \
        --file_path /mnt/data/quanyuhao/ho-particle-flow-maps/lfm/logs/logs1/12311749/difflfm_full2D_diff1/checkpoints/ckpt_99.npz