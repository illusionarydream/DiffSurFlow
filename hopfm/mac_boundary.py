import taichi as ti
import numpy as np


# TODO: only support 2D case now
@ti.data_oriented
class MacBC:
    def __init__(self, dim, res, real, _type, needs_grad=False):
        self.dim = dim
        self.res = res
        self.real = real
        self._type = _type
        self.needs_grad = needs_grad
        self.reset()

    def reset(self):
        if self.dim == 2:
            self.data = [
                ti.field(self.real, shape=(2, self.res[1]), needs_grad=self.needs_grad),  # horizontal
                ti.field(self.real, shape=(self.res[0], 2), needs_grad=self.needs_grad),  # vertical
            ]
        elif self.dim == 3:
            self.data = [
                ti.field(self.real, shape=(2, self.res[1], self.res[2]), needs_grad=self.needs_grad),  # horizontal
                ti.field(self.real, shape=(self.res[0], 2, self.res[2]), needs_grad=self.needs_grad),  # vertical
                ti.field(self.real, shape=(self.res[0], self.res[1], 2), needs_grad=self.needs_grad),  # depth
            ]

    @ti.kernel
    def init_boundary(self):
        """
        The boundary condition is initialized with constant values
        """
        if ti.static(self.dim == 2):
            for i, j in self.data[0]:
                if i == 0:
                    self.data[0][i, j] = 0.2
                if i == 1:
                    self.data[0][i, j] = 0.0
            for i, j in self.data[1]:
                if j == 0:
                    self.data[1][i, j] = 0.0
                if j == 1:
                    self.data[1][i, j] = 0.0

        elif ti.static(self.dim == 3):
            for i, j, k in self.data[0]:
                if i == 0:
                    self.data[0][i, j, k] = 0.2
                if i == 1:
                    self.data[0][i, j, k] = 0.0
            for i, j, k in self.data[1]:
                if j == 0:
                    self.data[1][i, j, k] = 0.0
                if j == 1:
                    self.data[1][i, j, k] = 0.0
            for i, j, k in self.data[2]:
                if k == 0:
                    self.data[2][i, j, k] = 0.0
                if k == 1:
                    self.data[2][i, j, k] = 0.0

    def clear_grad(self):
        for d in range(3):
            self.data[0].grad.fill(0)
