export CUDA_VISIBLE_DEVICES=0

# Vortex Control 2D
# # res_list=(64 16 4 1)
# # lr_list=(1e-2 1e-3 5e-4 1e-4)
# res_list=(64)
# lr_list=(1e-2)

# prev_ckpt=None

# for i in "${!res_list[@]}"; do
#     res=${res_list[$i]}
#     lr=${lr_list[$i]}
#     exp_name="DiffSurFlow_Vortex_Control2D_${res}"
    
#     echo "Running experiment: $exp_name with res=$res and lr=$lr"
    
#     python main_pfm.py \
#         --exp_name $exp_name \
#         --use_fast_recover \
#         --use_trick \
#         --diy1 $res \
#         --diy2 $lr \
#         $( [ "$prev_ckpt" != "None" ] && echo "--file_path $prev_ckpt" )
    
#     prev_ckpt="logs/${exp_name}/checkpoints/ckpt_99.npz"
# done

# * Shape Optimization
# Amplifier 2D
python main_pfm.py \
    --exp_name DiffSurFlow_Amplifier2D \
    --use_fast_recover \
    --use_trick