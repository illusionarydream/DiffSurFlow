import taichi as ti
import numpy as np
import init_func
from taichi_utils import *
from mac_field import MacField
from controller import MLP, Cosine_Controller


# TODO: only support 2D case now
@ti.data_oriented
class Wind:
    def __init__(self, dim, res, boundary_types, needs_grad=False):
        self.dim = dim
        self.res = tuple(res)
        self.needs_grad = needs_grad
        self.pos_code_len = 16
        self.boundary_types = boundary_types

        # batch_shape
        self.batch_shape = (self.res[0] + 1, self.res[1] + 1)
        self.reset()

        # MLP
        np.random.seed(0)
        self.controller = MLP(
            dim_list=[self.pos_code_len, 32, 48, 32, 16, 1],
            batch_shape=self.batch_shape,
        )
        # self.controller = Cosine_Controller(
        #     dim=self.dim,
        #     DOFs=10,
        # )

    # * auxiliary functions
    def reset(self):
        self.mac_ugoal = MacField(self.dim, self.res, float, float, needs_grad=self.needs_grad)
        self.wind_mask = ti.Vector.field(self.dim, float, shape=self.res)
        self.mac_umask = MacField(self.dim, self.res, float, float)

        # vortcity control
        self.vorticity_control = ti.field(float, shape=(16,), needs_grad=self.needs_grad)

        # position code
        self.pos_code = ti.field(float, shape=self.batch_shape + (self.pos_code_len,))

        # potential_u
        self.potential_u = ti.field(float, shape=self.batch_shape + (1,), needs_grad=self.needs_grad)

    def clear_grad(self):
        self.potential_u.grad.fill(0.0)
        self.mac_ugoal.data[0].grad.fill(0.0)
        self.mac_ugoal.data[1].grad.fill(0.0)
        self.vorticity_control.grad.fill(0.0)

    def get_shape(self):
        # if apply controller
        # return self.controller.get_shape()

        # if apply mac_ugoal
        # return [self.mac_ugoal.data[0].shape, self.mac_ugoal.data[1].shape]

        # if apply vorticity control
        return [self.vorticity_control.shape]

    def get_parameter(self):
        # if apply controller
        # return self.controller.get_parameter()

        # if apply mac_ugoal
        # return [self.mac_ugoal.data[0], self.mac_ugoal.data[1]]

        # if apply vorticity control
        return [self.vorticity_control]

    # * initialize control parameters
    def init_control_params(self, ckpt_path=None):
        # if ckpt_path is not None:
        #     self.controller.load_ckpt(ckpt_path)
        # else:
        #     self.controller.init_weights()
        # self.position_embedding()

        # if directly apply mac_ugoal
        # if ckpt_path is not None:
        #     self.load_ckpts(ckpt_path)
        # else:
        #     self.mac_ugoal.data[0].fill(0.0)
        #     self.mac_ugoal.data[1].fill(0.0)

        # if apply vorticity control
        if ckpt_path is not None:
            self.load_ckpts(ckpt_path)
        else:
            self.vorticity_control[0] = 0.25  # c1
            self.vorticity_control[1] = 0.25
            self.vorticity_control[2] = 0.25  # c2
            self.vorticity_control[3] = 0.75
            self.vorticity_control[4] = 0.75  # c3
            self.vorticity_control[5] = 0.25
            self.vorticity_control[6] = 0.75  # c4
            self.vorticity_control[7] = 0.75
            self.vorticity_control[8] = 0.5  # w1
            self.vorticity_control[9] = -0.5  # w2
            self.vorticity_control[10] = 0.5  # w3
            self.vorticity_control[11] = -0.5  # w4
            self.vorticity_control[12] = -3.22
            self.vorticity_control[13] = -3.22
            self.vorticity_control[14] = -3.22
            self.vorticity_control[15] = -3.22

    @ti.kernel
    def position_embedding(self):
        for x, y in ti.ndrange(self.batch_shape[0], self.batch_shape[1]):
            I0 = 2 * x / self.batch_shape[0] - 1.0
            I1 = 2 * y / self.batch_shape[1] - 1.0
            for i in ti.static(range(self.pos_code_len // 4)):
                self.pos_code[x, y, 4 * i] = ti.sin(I0 * np.pi * (2**i))
                self.pos_code[x, y, 4 * i + 1] = ti.sin(I1 * np.pi * (2**i))
                self.pos_code[x, y, 4 * i + 2] = ti.cos(I0 * np.pi * (2**i))
                self.pos_code[x, y, 4 * i + 3] = ti.cos(I1 * np.pi * (2**i))
            # self.pos_code[I, 0] = I[0]
            # self.pos_code[I, 1] = I[1]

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
        """
        potential: stream function
        mac_ux: \partial_y potential
        mac_uy: -\partial_x potential
        """
        # horizontal wind
        for i, j in mac_ux:
            pt = sample3D(potential, i, j + 1, 0)
            pb = sample3D(potential, i, j, 0)
            grad_u = pt - pb
            # Neumann BC
            if i < 1 and self.boundary_types[0, 0] == 2:
                grad_u = ux_bc[0, j]
            elif i > self.res[0] - 1 and self.boundary_types[0, 1] == 2:
                grad_u = ux_bc[1, j]
            mac_ux[i, j] = grad_u

        # vertical wind
        for i, j in mac_uy:
            pr = sample3D(potential, i + 1, j, 0)
            pl = sample3D(potential, i, j, 0)
            grad_u = pr - pl
            # Neumann BC
            if j < 1 and self.boundary_types[1, 0] == 2:
                grad_u = uy_bc[i, 0]
            elif j > self.res[1] - 1 and self.boundary_types[1, 1] == 2:
                grad_u = uy_bc[i, 1]
            mac_uy[i, j] = -grad_u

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
        # self.wind_mask.fill(0.0)
        # self.init_goal_mask_square(
        #     ctr_X,
        #     center=ti.Vector([0.3, 0.5]),
        #     size_x=0.2,
        #     size_y=0.4,
        # )
        # self.init_goal_mask_square(
        #     ctr_X,
        #     center=ti.Vector([0.7, 0.5]),
        #     size_x=0.2,
        #     size_y=0.4,
        # )
        # self.init_goal_mask_square(
        #     ctr_X,
        #     center=ti.Vector([0.5, 0.5]),
        #     size_x=0.4,
        #     size_y=0.4,
        # )
        # split_central_vector(
        #     self.wind_mask,
        #     self.mac_umask.data[0],
        #     self.mac_umask.data[1],
        # )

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
        # if apply controller
        # self.controller.load_ckpt(ckpt_path)

        # if apply mac_ugoal
        # ckpt = np.load(ckpt_path)
        # self.mac_ugoal.data[0].from_numpy(ckpt["mac_ugoal_0"])
        # self.mac_ugoal.data[1].from_numpy(ckpt["mac_ugoal_1"])

        # if apply vorticity control
        ckpt = np.load(ckpt_path)
        self.vorticity_control.from_numpy(ckpt["vorticity_control"])
        print("Wind source loaded from ", ckpt_path)

    def save_ckpts(self, ckpt_path):
        # if apply controller
        # self.controller.save_ckpt(ckpt_path)

        # if apply mac_ugoal
        # ckpt = {
        #     "mac_ugoal_0": self.mac_ugoal.data[0].to_numpy(),
        #     "mac_ugoal_1": self.mac_ugoal.data[1].to_numpy(),
        # }
        # np.savez(ckpt_path, **ckpt)
        # print("Wind source saved to ", ckpt_path)

        # if apply vorticity control
        ckpt = {
            "vorticity_control": self.vorticity_control.to_numpy(),
        }
        np.savez(ckpt_path, **ckpt)
        print("Wind source saved to ", ckpt_path)
