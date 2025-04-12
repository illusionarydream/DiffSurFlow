import taichi as ti
import numpy as np
import init_func
from taichi_utils import *


# TODO: only support 2D case now
@ti.data_oriented
class Smoke:
    def __init__(self, dim, res, steps_shape, needs_grad=False):
        self.dim = dim
        self.res = res
        self.steps_shape = steps_shape
        self.needs_grad = needs_grad
        self.reset()

    def reset(self):
        # initial smoke density
        self.init_smoke = ti.Vector.field(
            3,
            float,
            shape=self.res,
            needs_grad=self.needs_grad,
        )
        # target smoke density
        self.target_smoke = ti.Vector.field(
            3,
            float,
            shape=self.res,
        )
        # smoke density
        self.smoke = ti.Vector.field(
            3,
            float,
            shape=(self.steps_shape[0], self.res[0], self.res[1]),
            needs_grad=self.needs_grad,
        )
        # self.tmp_smoke = ti.Vector.field(3, float, shape=self.res)
        # self.err_smoke = ti.Vector.field(3, float, shape=self.res)

    # * init smoke shape

    def init(self, ctr_X):
        init_func.two_sphere_func(
            self.init_smoke,
            ctr_X,
            center1=ti.Vector([0.4, 0.3]),
            center2=ti.Vector([0.4, 0.7]),
            radius=0.05,
        )  # set as a sphere
        # init_func.ellipse_func(
        #     self.init_smoke,
        #     ctr_X,
        #     center=ti.Vector([0.5, 0.5]),
        #     radius_x=0.14,
        #     radius_y=0.3,
        # )
        # set the target smoke field
        # init_func.sphere_func(
        #     self.target_smoke,
        #     ctr_X,
        #     center=ti.Vector([0.55, 0.5]),
        #     radius=0.2,
        # )  # set as a sphere
        # init_func.ellipse_func(
        #     self.target_smoke,
        #     ctr_X,
        #     center=ti.Vector([0.5, 0.5]),
        #     radius_x=0.1,
        #     radius_y=0.4,
        # )
        # init_func.square_func(
        #     self.target_smoke,
        #     ctr_X,
        #     center=ti.Vector([0.5, 0.5]),
        #     size_x=0.5,
        #     size_y=0.3,
        # )
        init_func.two_sphere_func(
            self.target_smoke,
            ctr_X,
            center1=ti.Vector([0.6, 0.3]),
            center2=ti.Vector([0.6, 0.7]),
            radius=0.06,
        )

    @ti.kernel
    def clear_grad(self):
        for I in ti.grouped(self.init_smoke):
            self.init_smoke.grad[I] = ti.Vector.zero(float, 3)
