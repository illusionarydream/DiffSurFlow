import numpy as np
import matplotlib.pyplot as plt


# 三次 B-spline，中心在 0，支持 [-2,2]
def B3(x):
    abs_x = np.abs(x)
    y = np.zeros_like(x)
    mask1 = abs_x < 1.0
    y[mask1] = 0.5 * abs_x[mask1] ** 3 - abs_x[mask1] ** 2 + 2.0 / 3.0

    mask2 = (abs_x >= 1.0) & (abs_x < 2.0)
    y[mask2] = 1.0 / 6.0 * (2.0 - abs_x[mask2]) ** 3
    return y


# 五次 B-spline，中心在 0，支持 [-3,3]


def B5(x):
    x = abs(x)
    y = np.zeros_like(x)
    mask1 = x < 1

    y[mask1] = (1 / 120.0) * ((3 - x[mask1]) ** 5 - 6 * (2 - x[mask1]) ** 5 + 15 * (1 - x[mask1]) ** 5)

    mask2 = (x >= 1) & (x < 2)
    y[mask2] = (1 / 120.0) * ((3 - x[mask2]) ** 5 - 6 * (2 - x[mask2]) ** 5)

    mask3 = (x >= 2) & (x < 3)
    y[mask3] = (1 / 120.0) * (3 - x[mask3]) ** 5

    return y


# 横轴
x3 = np.linspace(-2, 2, 1000)
y3 = B3(x3)

x5 = np.linspace(-3, 3, 1000)
y5 = B5(x5)

# 绘图
plt.figure(figsize=(10, 5))
plt.plot(x3, y3, label="Cubic B-spline (B3)", linewidth=2)
plt.plot(x5, y5, label="Quintic B-spline (B5)", linewidth=2)
plt.title("Center-symmetric B-spline Basis Functions")
plt.xlabel("x")
plt.ylabel("B(x)")
plt.grid(True)
plt.legend()
plt.show()
