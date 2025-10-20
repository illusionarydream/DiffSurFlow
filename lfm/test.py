import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

# 初始化参数
N = 5
u = np.zeros(N)
a = np.zeros(N)

# 初始化 a
A = 2.9
for i in range(N):
    a[i] = max(0, min(1.0, A - i))

# 初始化 u
# for i in range(N):
#     u[i] = i**2
# u = np.array([0.5, 1.0, 1.1, 2.0, 0.0])
u = np.array([0.7, 1.2, 1.3, 2.0, 0.0])

x = np.arange(N)

# 只保留权重大于 0 的点
mask = a > 0
x_valid = x[mask]
u_valid = u[mask]
a_valid = a[mask]


# -------------------------------
# MLS 拟合函数
# -------------------------------
def mls_fit(x_query, x_data, u_data, a_data, h=4.0, poly_order=1):
    x_query = np.atleast_1d(x_query)
    u_pred = np.zeros_like(x_query, dtype=float)

    # 多项式基 [1, x, x^2, ...]
    def basis(x, order):
        return np.array([x**i for i in range(order + 1)]).T  # shape: [n, order+1]

    for idx, xq in enumerate(x_query):
        # 权重
        w = a_data**1 * np.exp(-((x_data - xq) ** 2) / (2 * h**2))
        W = np.diag(w)

        # 局部多项式基
        P = basis(x_data, poly_order)
        PtW = P.T @ W
        try:
            coeff = np.linalg.solve(PtW @ P, PtW @ u_data)
        except np.linalg.LinAlgError:
            coeff = np.linalg.lstsq(PtW @ P, PtW @ u_data, rcond=None)[0]
        u_pred[idx] = basis(xq, poly_order) @ coeff

    return u_pred


# -------------------------------
# 拟合与绘图
# -------------------------------
x_dense = np.linspace(0, N - 1, 200)
u_dense = mls_fit(x_dense, x_valid, u_valid, a_valid)

plt.figure(figsize=(7, 4))
plt.plot(x_dense, u_dense, label="MLS smooth fit", color="blue")
plt.scatter(x_valid, u_valid, s=60, c=a_valid, cmap="coolwarm", edgecolor="k", label="data (weighted)")
plt.colorbar(label="a weight")
plt.xlabel("x")
plt.ylabel("u")
plt.legend()
plt.grid(alpha=0.3)
plt.title("Moving Least Squares (weighted smooth interpolation)")
plt.show()
