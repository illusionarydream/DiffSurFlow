import taichi as ti
import numpy as np

from tensor import *


@ti.data_oriented
class PfmParticle:
    def __init__(self, dim, num, steps_shape, need_grad=False):
        self.dim = dim
        self.num = num
        self.steps_shape = steps_shape

        self.x0 = ti.Vector.field(self.dim, float, shape=self.num)  # x0, constant
        self.x = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=need_grad)  # x, t variable
        self.m = ti.Vector.field(self.dim, float, shape=self.num, needs_grad=need_grad)  # m, temporal
        self.m_a = ti.Vector.field(self.dim, float, shape=(self.steps_shape[2], self.num), needs_grad=need_grad)  # m_a, tL

        # back flow map
        self.T_ac = ti.Matrix.field(self.dim, self.dim, float, shape=self.num, needs_grad=need_grad)  # T_ac, temporal
        self.T_ab = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[1], self.num), needs_grad=need_grad)  # T_ab, ts variable
        self.T_bc0 = ti.Matrix.field(self.dim, self.dim, float, shape=(self.num), needs_grad=need_grad)  # T_bc, constant
        self.T_bc = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num), needs_grad=need_grad)  # T_bc, t variable

        # APIC
        self.grad_m = ti.Matrix.field(self.dim, self.dim, float, shape=self.num, needs_grad=need_grad)  # grad_m, temporal
        self.grad_m_b = ti.Matrix.field(
            self.dim, self.dim, float, shape=(self.steps_shape[1], self.num), needs_grad=need_grad
        )  # grad_m_b, ts variable
