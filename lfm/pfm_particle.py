import taichi as ti
import numpy as np


@ti.data_oriented
class PfmParticle:
    def __init__(self, dim, num, steps_shape, needs_grad=False):
        self.dim = dim
        self.num = num
        self.steps_shape = steps_shape

        print("PfmParticle:", self.dim, self.num, self.steps_shape)

        # particle velocity and velocity gradient storage
        self.m = ti.Vector.field(self.dim, float, shape=(2, self.num), needs_grad=needs_grad)
        self.grad_m = ti.Matrix.field(self.dim, self.dim, float, shape=(2, self.num), needs_grad=needs_grad)

        # back flow map
        self.x = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
        self.T = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)

        # ? debug
        # self.x_viz = ti.Vector.field(self.dim, float, shape=(2, 1))
        # self.x_viz[0, 0] = ti.Vector([0.5, 0.25])
