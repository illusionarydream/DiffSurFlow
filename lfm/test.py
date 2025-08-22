import taichi as ti

ti.init(arch=ti.cpu)

A = ti.field(float, shape=(2, 2, 2))
B = ti.field(float, shape=(2, 2))


@ti.kernel
def set_value():
    for I in ti.grouped(B):
        print(A[0, *I])


set_value()
