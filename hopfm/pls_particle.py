import taichi as ti
import numpy as np

from tensor import *

@ti.data_oriented
class PlsParticle:
    def __init__(self, dim, num):
        self.dim=dim
        self.cur_num=ti.field(int,shape=())
        self.cur_num[None] = 0
        self.num=num

        self.x = ti.Vector.field(self.dim, float, shape=self.num) # x
        self.x_tmp = ti.Vector.field(self.dim, float, shape=self.num) 
        self.phi = ti.field(dtype=real, shape=self.num)
        self.radius = ti.field(dtype=real, shape=self.num)
        
        self.grad_phi0 = ti.Vector.field(self.dim, float, shape=self.num)
        self.grad_phi = ti.Vector.field(self.dim, float, shape=self.num)
        
        self.hessian_phi0 = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)
        self.hessian_phi = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)

        self.trad_n = ti.Vector.field(self.dim, float, shape=self.num)
        self.our_n = ti.Vector.field(self.dim, float, shape=self.num)
        self.hessian_n = ti.Vector.field(self.dim, float, shape=self.num)

        self.v = ti.Vector.field(self.dim, float, shape=self.num) # velocities
        # self.p_cp = [ti.Vector.field(self.dim, dtype=real) for _ in range(self.dim)] # affine-velocities
        # for d in range(self.dim):
        #     ti.root.dense(ti.i, self.num).place(self.p_cp[d])

        # back flow map
        self.T_ac = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_ac
        self.T_ab = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_ab
        self.T_bc = ti.Matrix.field(self.dim, self.dim, float, shape=self.num)  # T_bc
        self.psi = ti.Vector.field(self.dim, float, shape=self.num)  # x coordinate

        self.grad=ti.Struct.field({'gt':Tensor2}, shape=self.num)


