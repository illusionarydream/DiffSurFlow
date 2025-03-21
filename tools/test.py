import taichi as ti

ti.init(arch=ti.cpu)

x = ti.field(dtype=ti.f32, shape=(), needs_grad=True)


@ti.kernel
def my_func():
    if ti.static(not ti.ad.use_ad):  # 仅在 forward 运行
        print("This will only run in forward pass")


@ti.kernel
def compute():
    x[None] = 2.0  # 计算 forward
    my_func()  # 仅在 forward 运行


# 进行自动微分
with ti.ad.Tape(x):
    compute()
