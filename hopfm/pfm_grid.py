import taichi as ti
import numpy as np

from mac_field import MacField
from mac_boundary import MacBC
from tensor import *


@ti.data_oriented
class PfmGrid:
    def __init__(self, dim, res, need_grad=False):
        self.dim = dim
        self.res = res
        self.need_grad = need_grad
        self.mac_res = [[res[0] + 1, res[1]], [res[0], res[1] + 1]]
        self.dx = 1.0 / res[1]

        vecr = ti.math.vec2
        matr = ti.math.mat2
        if self.dim == 3:
            vecr = ti.math.vec3
            matr = ti.math.mat3

        # undeformed coordinates (cell center and faces)
        self.ctr_X = ti.Vector.field(dim, float, shape=res)
        self.mac_X0 = MacField(dim, res, vecr, float)
        self.mac_T0 = MacField(dim, res, vecr, float)
        # center_coords_func(X, dx)
        # horizontal_coords_func(mac_X.data[0], dx)
        # vertical_coords_func(mac_X.data[1], dx)

        # grid back flow map
        self.mac_T = MacField(dim, res, vecr, float, need_grad=need_grad)  # backward deformation gradient
        self.mac_psi = MacField(dim, res, vecr, float, need_grad=need_grad)  # backward deformation map, used for mid-point advection
        self.mac_psi_full = MacField(dim, res, vecr, float, need_grad=need_grad)  # backward deformation map, used for full advection
        # self.mac_T = MacField(dim, res, vecr, float)
        # self.mac_psi = MacField(dim, res, vecr, float)

        # P2G weight storage
        self.mac_p2g_weight = MacField(dim, res, float, float)

        # velocity storage
        self.mac_ugoal = MacField(dim, res, float, float, need_grad=need_grad)  # ! target velocity
        self.mac_umask = MacField(dim, res, float, float)  # ! velocity mask
        self.mac_u = MacField(dim, res, float, float, need_grad=need_grad)  # velocity
        self.mac_uafterforce = MacField(dim, res, float, float, need_grad=need_grad)  # ! velocity after force
        self.mac_uprime = MacField(dim, res, float, float, need_grad=need_grad)  # velocity after solving Poisson
        self.mac_umid = MacField(dim, res, float, float, need_grad=need_grad)  # velocity after midpoint advection
        self.mac_umidprime = MacField(dim, res, float, float, need_grad=need_grad)  # velocity after midpoint advection and solving Poisson

        # boundary conditions
        self.mac_bc = MacBC(dim, res, float, float, need_grad=need_grad)
