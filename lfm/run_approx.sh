export CUDA_VISIBLE_DEVICES=0

res_list=(16 4 1)
lr_list=(5e-3 1e-3 2e-4)

prev_ckpt=logs/difflfm_test2D_diff64/checkpoints/ckpt_99.npz

for i in "${!res_list[@]}"; do
    res=${res_list[$i]}
    lr=${lr_list[$i]}
    exp_name="difflfm_test2D_diff${res}"
    
    echo "Running experiment: $exp_name with res=$res and lr=$lr"
    
    python main_pfm.py \
        --exp_name $exp_name \
        --use_fast_recover \
        --use_trick \
        --diy1 $res \
        --diy2 $lr \
        $( [ "$prev_ckpt" != "None" ] && echo "--file_path $prev_ckpt" )
    
    prev_ckpt="logs/${exp_name}/checkpoints/ckpt_99.npz"
done
