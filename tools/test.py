import numpy as np
import taichi as ti

ti.init(arch=ti.gpu)

A = ti.field(float, shape=(2, 2))


class C:
    def __init__(self, A):
        self.A = A


c = C(A)

A[0, 0] = 1

print(c.A[0, 0])  # Should print 1.0
