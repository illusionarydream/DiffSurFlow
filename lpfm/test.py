import taichi as ti

ti.init(arch=ti.cpu)


@ti.kernel
def test():
    m = ti.Matrix.identity(ti.f32, 2)
    print(m[1, :])

    x = ti.Vector([1.0, 2.0], dt=ti.f32)
    y = ti.Vector([3.0, 4.0], dt=ti.f32)
    z = x.outer_product(y)
    print(z)


test()
