import taichi as ti
import numpy as np

from tensor import *


@ti.data_oriented
class PfmParticle:
    def __init__(self, dim, num, resident_num, steps_shape, needs_grad=False):
        self.dim = dim
        self.num = num
        self.resident_num = resident_num
        self.steps_shape = steps_shape

        self.x0 = ti.Vector.field(self.dim, float, shape=self.num)  # x0, constant
        self.x = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)  # x, t variable
        self.m = ti.Vector.field(self.dim, float, shape=self.num, needs_grad=needs_grad)  # m, temporal
        self.m_a = ti.Vector.field(self.dim, float, shape=(self.steps_shape[2], self.num), needs_grad=needs_grad)  # m_a, tL

        # back flow map
        self.T_ac = ti.Matrix.field(self.dim, self.dim, float, shape=self.num, needs_grad=needs_grad)  # T_ac, temporal
        self.T_ab = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[1], self.num), needs_grad=needs_grad)  # T_ab, ts variable
        self.T_bc0 = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_bc, constant
        self.T_bc = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=needs_grad)  # T_bc, t variable

        # APIC
        self.grad_m = ti.Matrix.field(self.dim, self.dim, float, shape=self.num, needs_grad=needs_grad)  # grad_m, temporal
        self.grad_m_b = ti.Matrix.field(
            self.dim, self.dim, float, shape=(self.steps_shape[1], self.num), needs_grad=needs_grad
        )  # grad_m_b, ts variable

        # resident particles.
        self.x0_resident = ti.Vector.field(self.dim, float, shape=self.resident_num)  # resident x0, constant
        self.x_resident = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.resident_num), needs_grad=needs_grad)  # resident x, t
        self.m_resident = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.resident_num), needs_grad=needs_grad)  # resident m, t
        self.grad_m_resident = ti.Matrix.field(
            self.dim, self.dim, float, shape=(self.steps_shape[0], self.resident_num), needs_grad=needs_grad
        )  # resident grad_m, t
