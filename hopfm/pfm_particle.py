import taichi as ti
import numpy as np

from tensor import *

@ti.data_oriented
class PfmParticle:
    def __init__(self, dim, num):
        self.dim=dim
        self.num=num

        self.x = ti.Vector.field(self.dim, float, shape=self.num) # x
        self.x_tmp = ti.Vector.field(self.dim, float, shape=self.num) 
        self.m = ti.Vector.field(self.dim, float, shape=self.num) # m
        self.m_a = ti.Vector.field(self.dim, float, shape=self.num) # m_a
        self.m_b = ti.Vector.field(self.dim, float, shape=self.num)

        # back flow map
        self.T_ac = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_ac
        self.T_ab = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_ab
        self.T_bc = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_bc
        self.psi = ti.Vector.field(self.dim, float, shape=self.num)  # x coordinate
        
        # APIC
        self.grad_m = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)
        self.grad_m_b = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)

        self.grad=ti.Struct.field({'gt':Tensor2}, shape=self.num)
