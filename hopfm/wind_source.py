import taichi as ti
import numpy as np
import init_func
from taichi_utils import *
from mac_field import MacField
from controller import MLP, Cosine_Controller


# TODO: only support 2D case now
@ti.data_oriented
class Wind:
    def __init__(self, dim, res, need_grad=False):
        self.dim = dim
        self.res = tuple(res)
        self.needs_grad = need_grad
        self.pos_code_len = 24
        self.reset()

        # MLP
        np.random.seed(0)
        self.controller = MLP(
            dim_list=[self.pos_code_len, 48, 32, 16, 1],
            batch_shape=(self.res[0], self.res[1]),
        )
        # self.controller = Cosine_Controller(
        #     dim=self.dim,
        #     DOFs=10,
        # )

    def reset(self):
        self.mac_ugoal = MacField(self.dim, self.res, float, float, need_grad=self.needs_grad)
        self.wind_mask = ti.Vector.field(self.dim, float, shape=self.res)
        self.mac_umask = MacField(self.dim, self.res, float, float)

        # position code
        self.pos_code = ti.field(float, shape=self.res + (self.pos_code_len,))

        # potential_u
        self.potential_u = ti.field(float, shape=self.res + (1,), needs_grad=self.needs_grad)

    def clear_grad(self):
        self.potential_u.grad.fill(0.0)
        self.mac_ugoal.data[0].grad.fill(0.0)
        self.mac_ugoal.data[1].grad.fill(0.0)

    # * initialize control parameters
    def init_control_params(self, ckpt_path=None):
        if ckpt_path is not None:
            self.controller.load_ckpt(ckpt_path)
        self.position_embedding()
        self.controller.init_weights()

    @ti.kernel
    def position_embedding(self):
        for x, y in ti.ndrange(self.res[0], self.res[1]):
            for i in ti.static(range(self.pos_code_len // 4)):
                I0 = x + 0.5 - 0.5 * self.res[0]
                I1 = y + 0.5 - 0.5 * self.res[1]
                self.pos_code[x, y, 4 * i] = ti.sin(I0 * np.pi * (2**i) / self.res[0])
                self.pos_code[x, y, 4 * i + 1] = ti.sin(I1 * np.pi * (2**i) / self.res[1])
                self.pos_code[x, y, 4 * i + 2] = ti.cos(I0 * np.pi * (2**i) / self.res[0])
                self.pos_code[x, y, 4 * i + 3] = ti.cos(I1 * np.pi * (2**i) / self.res[1])
            # self.pos_code[I, 0] = (I[0] + 0.5) / self.res[0]
            # self.pos_code[I, 1] = (I[1] + 0.5) / self.res[1]

    # * initialize goal wind
    @ti.kernel
    def init_goal_mask_square(
        self,
        ctr_X: ti.template(),
        center: ti.template(),
        size_x: ti.template(),
        size_y: ti.template(),
    ):
        for I in ti.grouped(self.wind_mask):
            mask_x = ti.abs(ctr_X[I].x - center[0]) / size_x
            mask_y = ti.abs(ctr_X[I].y - center[1]) / size_y
            if mask_x < 1.0 and mask_y < 1.0:
                self.wind_mask[I] += ti.Vector([(1.0 - mask_x) * (1.0 - mask_y), 0.0])

    @ti.kernel
    def init_mac_ugoal(
        self,
        potential: ti.template(),
        mac_ux: ti.template(),
        mac_uy: ti.template(),
        ux_bc: ti.template(),
        uy_bc: ti.template(),
    ):
        # horizontal wind
        for i, j in mac_ux:
            pr = sample3D(potential, i, j, 0)
            pl = sample3D(potential, i - 1, j, 0)
            grad_p = pr - pl
            if i < 1:
                grad_p = ux_bc[0, j]
            if i >= mac_ux.shape[0] - 1:
                grad_p = ux_bc[1, j]
            mac_ux[i, j] = grad_p

        # vertical wind
        for i, j in mac_uy:
            pt = sample3D(potential, i, j, 0)
            pb = sample3D(potential, i, j - 1, 0)
            grad_p = pt - pb
            if j < 1:
                grad_p = uy_bc[0, i]
            if j >= mac_uy.shape[1] - 1:
                grad_p = uy_bc[1, i]
            mac_uy[i, j] = grad_p

    def init_goal_wind(self, ctr_X, u_bc):
        # * set the target potential_u field, whose gradient is the mac_goal_u field
        # MLP: ctr_X -> potential_u
        self.controller.forward(self.pos_code, self.potential_u)

        # potential_u -> mac_ugoal
        self.init_mac_ugoal(
            self.potential_u,
            self.mac_ugoal.data[0],
            self.mac_ugoal.data[1],
            u_bc.data[0],
            u_bc.data[1],
        )

        # * use the mask to set the wind source domain.
        # set the target wind_mask field
        self.wind_mask.fill(0.0)
        # self.init_goal_mask_square(
        #     ctr_X,
        #     center=ti.Vector([0.15, 0.5]),
        #     size_x=0.1,
        #     size_y=0.3,
        # )
        # self.init_goal_mask_square(
        #     ctr_X,
        #     center=ti.Vector([0.85, 0.5]),
        #     size_x=0.1,
        #     size_y=0.3,
        # )
        self.init_goal_mask_square(
            ctr_X,
            center=ti.Vector([0.3, 0.5]),
            size_x=0.2,
            size_y=0.4,
        )
        self.init_goal_mask_square(
            ctr_X,
            center=ti.Vector([0.7, 0.5]),
            size_x=0.2,
            size_y=0.4,
        )
        split_central_vector(
            self.wind_mask,
            self.mac_umask.data[0],
            self.mac_umask.data[1],
        )

    def init_goal_wind_grad(self, u_bc):
        # potential_u -> mac_ugoal
        self.init_mac_ugoal.grad(
            self.potential_u,
            self.mac_ugoal.data[0],
            self.mac_ugoal.data[1],
            u_bc.data[0],
            u_bc.data[1],
        )

        # MLP: ctr_X -> potential_u
        self.controller.backward(self.pos_code, self.potential_u)

    # * load and save control parameters
    def load_ckpts(self, ckpt_path):
        self.controller.load_ckpt(ckpt_path)

    def save_ckpts(self, ckpt_path):
        self.controller.save_ckpt(ckpt_path)
