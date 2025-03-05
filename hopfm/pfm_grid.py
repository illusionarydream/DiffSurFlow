import taichi as ti
import numpy as np

from mac_field import MacField
from tensor import *

@ti.data_oriented
class PfmGrid:
    def __init__(self, dim, res):
        self.dim=dim
        self.res=res
        self.mac_res=[
            [res[0]+1,res[1]],
            [res[0],res[1]+1]]
        self.dx = 1. / res[1]

        vecr = ti.math.vec2
        matr = ti.math.mat2
        if self.dim==3:
            vecr = ti.math.vec3
            matr = ti.math.mat3

        # undeformed coordinates (cell center and faces)
        self.X=ti.Vector.field(dim, float, shape=res)
        self.mac_X=MacField(dim, res, vecr, float)
        # center_coords_func(X, dx)
        # horizontal_coords_func(mac_X.data[0], dx)
        # vertical_coords_func(mac_X.data[1], dx)

        # grid back flow map
        self.mac_T=MacField(dim, res, vecr, float) # backward deformation gradient
        self.mac_psi=MacField(dim, res, vecr, float) # backward deformation map

        # P2G weight storage
        self.mac_p2g_weight=MacField(dim, res, float, float)

        # velocity storage
        self.mac_u=MacField(dim, res, float, float)
        self.mac_grad_u=MacField(dim, res, matr, float) 
        self.mac_u_tmp=MacField(dim, res, float, float)
