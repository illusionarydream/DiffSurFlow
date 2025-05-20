import taichi as ti
import numpy as np


ti.init(arch=ti.gpu)


m = ti.Vector([2, 3])
n = ti.Vector([4, 5])


print(m.dot(n))
print(m.norm(), n.norm())
print(m.dot(m) / m.norm() ** 2)
