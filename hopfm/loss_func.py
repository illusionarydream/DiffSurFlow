import taichi as ti
import numpy as np


@ti.data_oriented
class LossFunc:
    def __init__(self):
        self.loss = ti.field(float, shape=(), needs_grad=True)

    def reset(self):
        self.loss[None] = 0.0

    @ti.kernel
    def compute(self, grid_ux: ti.template(), grid_uy: ti.template()):
        for i, j in grid_ux:
            self.loss[None] += grid_ux[i, j] ** 2
            # self.loss[None] += (grid_ux[i, j] - 5) ** 2
        for i, j in grid_uy:
            self.loss[None] += grid_uy[i, j] ** 2
            # self.loss[None] += (grid_uy[i, j] - 5) ** 2
