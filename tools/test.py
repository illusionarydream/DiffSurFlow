import matplotlib.pyplot as plt
import numpy as np

# 提供的 vort_loss 数据
vort_losses = [
    55655.4805,
    56703.8359,
    56405.5000,
    56112.5000,
    54770.0312,
    55572.9375,
    57128.5820,
    59582.8867,
    59487.9180,
    60266.8945,
    60129.2109,
    61103.9844,
    60984.2305,
    62132.8750,
    61990.9414,
    60382.1406,
    61375.2109,
    61174.3164,
    60986.5156,
    61424.7148,
]

# 创建迭代次数（x轴）
epochs = list(np.linspace(0.95, 1.05, 20))

# 绘制折线图
plt.figure(figsize=(10, 6))
plt.plot(epochs, vort_losses, marker="o", linestyle="-", color="b", label="vort_loss")

# 添加标签和标题
plt.xlabel("Param K", fontsize=12)
plt.ylabel("Loss Value", fontsize=12)
plt.title("Training Vorticity Loss Over Param K", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.6)

# 标记关键点（最高和最低损失）
max_loss = max(vort_losses)
min_loss = min(vort_losses)
max_idx = vort_losses.index(max_loss)
min_idx = vort_losses.index(min_loss)

plt.scatter(epochs[max_idx], max_loss, color="r", s=100, label=f"Max Loss: {max_loss:.1f}")
plt.scatter(epochs[min_idx], min_loss, color="g", s=100, label=f"Min Loss: {min_loss:.1f}")

# 添加图例
plt.legend(fontsize=10)

# 优化显示
plt.tight_layout()
plt.savefig("vorticity_loss_plot.png", dpi=300)
