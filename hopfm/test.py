import taichi as ti
import numpy as np


ti.init(arch=ti.gpu)


@ti.kernel
def test(u: bool):
    print(u)


test(True)
