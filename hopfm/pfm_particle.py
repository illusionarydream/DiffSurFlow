import taichi as ti
import numpy as np


@ti.data_oriented
class PfmParticle:
    def __init__(self, dim, num, steps_shape, needs_grad=False):
        self.dim = dim
        self.num = num
        self.steps_shape = steps_shape

        print("PfmParticle:", self.dim, self.num, self.steps_shape)

        # particle position and velocity
        self.x0 = ti.Vector.field(self.dim, float, shape=(1, self.num))
        self.x_c = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
        self.m_c = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
        self.m_a = ti.Vector.field(self.dim, float, shape=(self.steps_shape[2], self.num), needs_grad=needs_grad)

        # back flow map
        self.T_ac = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)  # T_ac, t variable
        self.T_ab = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[1], self.num), needs_grad=needs_grad)  # T_ab, ts variable
        self.T_bc0 = ti.Matrix.field(self.dim, self.dim, float, shape=(1, self.num))  # T_bc, constant
        self.T_bc = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)  # T_bc, t variable

        # APIC
        self.grad_m_c = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
        self.grad_m_b = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[1], self.num), needs_grad=needs_grad)

        # checkpoint
        self.x_ckpt = ti.Vector.field(self.dim, float, shape=(self.steps_shape[3], self.num), needs_grad=needs_grad)
        self.T_ckpt = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[3], self.num), needs_grad=needs_grad)
        self.m_ckpt = ti.Vector.field(self.dim, float, shape=(self.steps_shape[3], self.num), needs_grad=needs_grad)
        self.grad_m_ckpt = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[3], self.num), needs_grad=needs_grad)

        # for visualize
        self.x_viz = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
        self.m_viz = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
        self.T_viz = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
        self.grad_m_viz = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)
