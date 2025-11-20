import numpy as np

file1 = "debug_final_loss_grad1.npz"
file2 = "debug_final_loss_grad0.npz"

# 读取两个 npz 文件
data1 = np.load(file1)
data2 = np.load(file2)

diff_dict = {}

# 遍历 data1 的所有 key（你保证两个文件的 key 一样）
for key in data1.files:
    diff_dict[key] = data1[key] - data2[key]

    error_norm = np.linalg.norm(diff_dict[key])

    norm1 = np.linalg.norm(data1[key])
    norm2 = np.linalg.norm(data2[key])
    print(f"Norm for {key} in {file1}: {norm1}, in {file2}: {norm2}")
    print(f"Difference norm for {key}: {error_norm}")
