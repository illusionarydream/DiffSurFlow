import taichi as ti
import numpy as np

from tensor import *

@ti.data_oriented
class PfmParticle:
    def __init__(self, dim, num, steps_shape):
        self.dim=dim
        self.num=num
        self.steps_shape=steps_shape

        self.x = ti.Vector.field(self.dim, float, shape=(self.steps_shape[0], self.num)) # x
        self.m = ti.Vector.field(self.dim, float, shape=self.num) # m
        self.m_a = ti.Vector.field(self.dim, float, shape=(self.steps_shape[2], self.num)) # m_a, tL

        # back flow map
        self.T_ac = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_ac
        self.T_ab = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[1], self.num))  # T_ab, ts
        self.T_bc = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[0], self.num))  # T_bc, t
        
        # APIC
        self.grad_m = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)
        self.grad_m_b = ti.Matrix.field(self.dim, self.dim, float, shape=(self.steps_shape[1], self.num))
