# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_S_test \
#     --file_path dataset/S.png \
#     --use_trick

CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
    --exp_name difflfm_bunny_full \
    --file_path dataset/bunny.png 

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_G_test \
#     --file_path dataset/G.png \
#     --use_trick

# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_X_test \
#     --file_path dataset/X.png \
#     --use_trick


# CUDA_VISIBLE_DEVICES=0 python main_pfm.py \
#     --exp_name difflfm_character_approx \
#     --use_trick