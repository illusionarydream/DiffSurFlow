import taichi as ti
from io_utils import *
from mac_field import MacField


ti.init(arch=ti.gpu)


@ti.kernel
def test():
    a = ti.Vector([1, 2])
    b = ti.Vector([3, 4])
    print(a * b)


test()
