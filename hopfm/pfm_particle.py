import taichi as ti
import numpy as np

from tensor import *

@ti.data_oriented
class PfmParticle:
    def __init__(self, dim, num, steps):
        self.dim=dim
        self.num=num
        self.steps=steps

        self.x = ti.Vector.field(self.dim, float, shape=(self.steps, self.num)) # x
        self.m = ti.Vector.field(self.dim, float, shape=self.num) # m
        self.m_a = ti.Vector.field(self.dim, float, shape=self.num) # m_a

        # back flow map
        self.T_ac = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_ac
        self.T_ab = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_ab
        self.T_bc = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_bc
        
        # APIC
        self.grad_m = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)
        self.grad_m_b = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)