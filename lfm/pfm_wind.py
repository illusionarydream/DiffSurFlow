import taichi as ti
import numpy as np
import init_func
from mac_field import MacField
from taichi_utils import *
from write_vtk import write_grid_vtk


@ti.data_oriented
class PfmWind:
    def __init__(self, dim, res, coarse_scale=4, needs_grad=False):
        self.dim = dim
        self.res = tuple(res)
        self.needs_grad = needs_grad

        self.reset()

        # * controller
        self.vorticity_control = ti.field(float, shape=(16,), needs_grad=self.needs_grad)
        self.vorticity_control0 = ti.field(float, shape=(16,))
        self.constant_velocity_control = ti.field(float, shape=(dim,), needs_grad=self.needs_grad)

        # * Delta velocity control
        self.delta_u_num = 4
        self.grid_delta_u = [ti.Vector.field(self.dim, float, shape=self.res, needs_grad=self.needs_grad) for _ in range(self.delta_u_num)]

        # * Coarse grid control
        self.coarse_scale = coarse_scale
        self.coarse_res = [r // self.coarse_scale + 1 for r in res]

        self.coarse_grid_control = ti.Vector.field(self.dim, float, shape=self.coarse_res, needs_grad=self.needs_grad)
        self.coarse_grid_delta_control = [
            ti.Vector.field(self.dim, float, shape=self.coarse_res, needs_grad=self.needs_grad) for _ in range(self.delta_u_num)
        ]

    # * reset
    def reset(self):
        self.grid_init_u = ti.Vector.field(self.dim, float, shape=self.res, needs_grad=self.needs_grad)
        self.mac_init_u = MacField(self.dim, self.res, 1, float, float, needs_grad=self.needs_grad)
        self.grid_goal_u = ti.Vector.field(self.dim, float, shape=self.res)
        self.mac_goal_u = MacField(self.dim, self.res, 1, float, float)

    # * initialization
    def init_control_params(self, ctr_X0):
        # * Control parameters
        # vorticity control
        # fmt: off
        np_data = np.array(
            [
                0.4, 0.62, -0.5, -3.912,  # control 1
                0.4, 0.38, 0.5, -3.912,  # control 2
                0.4, 0.74, -0.5, -3.912,  # control 3
                0.4, 0.26, 0.5, -3.912,   # control 4
            ],
            dtype=np.float32,
        )
        # fmt: on
        self.vorticity_control.from_numpy(np_data)
        self.vorticity_control0.from_numpy(np_data)

        # TODO: Need to be set each time
        # constant velocity control
        self.constant_velocity_control.from_numpy(np.array([0.2, 0.0], dtype=np.float32))

        # * Goal velocity field
        # fmt: off
        # ? debug: two imverse vortices
        # np_data = np.array(
        #     [
        #         0.5, 0.4, -0.5, -3.22,  # control 1
        #         0.5, 0.6, -0.5, -3.22,  # control 2
        #     ],
        #     dtype=np.float32,
        # )
        # vorticity_control_goal = ti.field(float, shape=(8,))
        # vorticity_control_goal.from_numpy(np_data)
        # ? debug: four imverse vortices
        np_data = np.array(
            [
                0.25, 0.25, -0.5, -3.22,  # control 1
                0.25, 0.75, 0.5, -3.22,  # control 2
                0.75, 0.25, -0.5, -3.22,  # control 3
                0.75, 0.75, 0.5, -3.22,   # control 4
            ],
            dtype=np.float32,
        )
        # ? debug: four leapfrog vortices
        # np_data = np.array(
        #     [
        #         0.6, 0.62, -0.5, -3.912,  # control 1
        #         0.6, 0.38, 0.5, -3.912,  # control 2
        #         0.6, 0.74, -0.5, -3.912,  # control 3
        #         0.6, 0.26, 0.5, -3.912,   # control 4
        #     ],
        #     dtype=np.float32,
        # )
        vorticity_control_goal = ti.field(float, shape=(16,))
        vorticity_control_goal.from_numpy(np_data)

        # ? debug: multiple vortices
        # vorticity_control_goal = ti.field(float, shape=(64,))
        # vorticity_control_goal.from_numpy(
        #     init_func.generate_random_vortices_list(
        #         num_vortices=vorticity_control_goal.shape[0] // 4,
        #         pos_range=(0.1, 0.9),
        #         strength_abs_range=(0.2, 0.6),
        #         radius_range=(-4.0, -2.0),
        #         seed=2026,
        #     )
        # )

        # ? debug: 8*8 letter G
        # np_data = init_func.generate_8x8_vortex_lattice()
        # vorticity_control_goal = ti.field(float, shape=(64,))
        # vorticity_control_goal.from_numpy(np_data)

        # fmt: on
        init_func.leapfrog_vel_func(
            self.grid_goal_u,
            # self.grid_init_u,
            ctr_X0,
            control=vorticity_control_goal,
            control_num=vorticity_control_goal.shape[0] // 4,
        )
        split_central_vector2D_with_time(
            self.grid_goal_u,
            *self.mac_goal_u.data,
            # self.grid_init_u,
            # *self.mac_init_u.data,
            t=0,
        )

    # * Main functions:
    def init_initial_velocity(self, ctr_X0):
        # TODO: Need to be set each time
        # * initial wind
        # 2D leapfrog velocity initialization
        # init_func.leapfrog_vel_func_modified(
        #     self.grid_init_u,
        #     ctr_X0,
        #     control=self.vorticity_control,
        #     constant_control=self.vorticity_control0,
        #     control_num=self.vorticity_control.shape[0] // 4,
        # )

        # 3D Leapfrog vortex rings
        # radius = 0.21
        # x_gap = 0.625 * radius
        # x_start = 0.40
        # delta = 0.08 * radius
        # w = radius * 0.1
        # init_func.add_vortex_ring(
        #     vf=self.grid_init_u,
        #     pf=ctr_X0,
        #     w=w,
        #     rad=radius,
        #     delta=delta,
        #     c=ti.Vector([x_start, 0.5, 0.5]),
        #     unit_x=ti.Vector([0.0, 0.0, -1.0]),
        #     unit_y=ti.Vector([0.0, 1, 0.0]),
        #     num_samples=1000,
        # )
        # init_func.add_vortex_ring(
        #     vf=self.grid_init_u,
        #     pf=ctr_X0,
        #     w=w,
        #     rad=radius,
        #     delta=delta,
        #     c=ti.Vector([x_start + x_gap, 0.5, 0.5]),
        #     unit_x=ti.Vector([0.0, 0.0, -1.0]),
        #     unit_y=ti.Vector([0.0, 1, 0.0]),
        #     num_samples=1000,
        # )

        # constant velocity initialization
        if self.dim == 2:
            init_func.constant_vel_func2D(self.grid_init_u, self.constant_velocity_control)
        elif self.dim == 3:
            init_func.constant_vel_func3D(self.grid_init_u, self.constant_velocity_control)

        # * coarse grid control initialization
        # init_func.init_grid_u_from_coarse2D_cubic(
        #     self.grid_init_u,
        #     self.coarse_grid_control,
        #     1 / self.res[-1],  # NOTE: dx = 1 / res[-1] as default
        #     self.coarse_scale / self.res[-1],
        # )
        # for i in range(self.delta_u_num):
        #     init_func.init_grid_u_from_coarse2D(
        #         self.grid_delta_u[i],
        #         self.coarse_grid_delta_control[i],
        #         1 / self.res[-1],
        #         self.coarse_scale / self.res[-1],
        #     )

        pass

    def init_initial_velocity_grad(self, ctr_X0):
        # TODO: Need to be set each time
        # leapfrog velocity initialization with gradient
        # init_func.leapfrog_vel_func_modified.grad(
        #     self.grid_init_u,
        #     ctr_X0,
        #     control=self.vorticity_control,
        #     constant_control=self.vorticity_control0,
        #     control_num=self.vorticity_control.shape[0] // 4,
        # )

        # constant velocity initialization with gradient
        # init_func.constant_vel_func.grad(self.grid_init_u, self.constant_velocity_control)

        # * coarse grid control initialization
        # for i in range(self.delta_u_num):
        #     init_func.init_grid_u_from_coarse2D.grad(
        #         self.grid_delta_u[i],
        #         self.coarse_grid_delta_control[i],
        #         1 / self.res[-1],
        #         self.coarse_scale / self.res[-1],
        #     )
        init_func.init_grid_u_from_coarse2D_cubic.grad(
            self.grid_init_u,
            self.coarse_grid_control,
            1 / self.res[-1],
            self.coarse_scale / self.res[-1],
        )

        pass

    # * gradient
    def clear_grad(self):
        # field
        self.grid_init_u.grad.fill(0.0)
        for i in range(self.dim):
            self.mac_init_u.data[i].grad.fill(0.0)
        for i in range(self.delta_u_num):
            self.grid_delta_u[i].grad.fill(0.0)

        # controller
        self.vorticity_control.grad.fill(0.0)
        self.constant_velocity_control.grad.fill(0.0)
        self.coarse_grid_control.grad.fill(0.0)
        for i in range(self.delta_u_num):
            self.coarse_grid_delta_control[i].grad.fill(0.0)

    def get_shape(self):
        # TODO: Need to be set each time
        # return [self.constant_velocity_control.shape]
        # return [self.grid_init_u.shape]
        # return [self.mac_init_u.data[i].shape for i in range(self.dim)]
        return [self.coarse_grid_control.shape]
        # return [self.grid_init_u.shape, *[self.grid_delta_u[i].shape for i in range(self.delta_u_num)]]
        # return [self.coarse_grid_control.shape, *[self.coarse_grid_delta_control[i].shape for i in range(self.delta_u_num)]]
        # return [self.vorticity_control.shape]

    def get_parameter(self):
        # TODO: Need to be set each time
        # return [self.constant_velocity_control]
        # return [self.grid_init_u]
        # return [self.mac_init_u.data[i] for i in range(self.dim)]
        return [self.coarse_grid_control]
        # return [self.grid_init_u, *[self.grid_delta_u[i] for i in range(self.delta_u_num)]]
        # return [self.coarse_grid_control, *[self.coarse_grid_delta_control[i] for i in range(self.delta_u_num)]]
        # return [self.vorticity_control]

    # * load and save control parameters
    def load_ckpts(self, ckpt_path):
        # TODO: Need to be set each time
        ckpt = np.load(ckpt_path)
        # self.vorticity_control.from_numpy(ckpt["vorticity_control"])

        # self.grid_init_u.from_numpy(ckpt["grid_init_u"])
        # for i in range(self.dim):
        #     self.mac_init_u.data[i].from_numpy(ckpt[f"mac_init_u_{i}"])
        # for i in range(self.delta_u_num):
        #     self.grid_delta_u[i].from_numpy(ckpt[f"grid_delta_u_{i}"])

        self.coarse_grid_control.from_numpy(ckpt["coarse_grid_control"])
        # for i in range(self.delta_u_num):
        #     self.coarse_grid_delta_control[i].from_numpy(ckpt[f"coarse_grid_delta_control_{i}"])

        # self.constant_velocity_control.from_numpy(ckpt["constant_velocity_control"])
        print("PfmWind control parameters loaded from", ckpt_path)

    def load_ckpts_low_res(self, ckpt_path):
        # TODO: Need to be set each time
        ckpt = np.load(ckpt_path)

        print("PfmWind low resolution control parameters loaded from", ckpt_path)

        # ! interpolate to high resolution
        # field_low_res = ckpt["grid_init_u"]
        # field_high_res = init_func.resample_field(field_low_res, self.grid_init_u.shape)
        # self.grid_init_u.from_numpy(field_high_res)

        # for i in range(self.delta_u_num):
        #     filed_low_res = ckpt[f"grid_delta_u_{i}"]
        #     field_high_res = init_func.resample_field(filed_low_res, self.grid_delta_u[i].shape)
        #     self.grid_delta_u[i].from_numpy(field_high_res)

        field_low_res = ckpt["coarse_grid_control"]
        field_high_res = init_func.resample_field(field_low_res, self.coarse_grid_control.shape, order=3)
        self.coarse_grid_control.from_numpy(field_high_res)

        # for i in range(self.delta_u_num):
        #     field_low_res = ckpt[f"coarse_grid_delta_control_{i}"]
        #     field_high_res = init_func.resample_field(field_low_res, self.coarse_grid_delta_control[i].shape)
        #     self.coarse_grid_delta_control[i].from_numpy(field_high_res)

        print("PfmWind control parameters resampled to high resolution")

    def save_ckpts(self, ckpt_path):
        # TODO: Need to be set each time
        ckpt = {
            # "vorticity_control": self.vorticity_control.to_numpy(),
            # "grid_init_u": self.grid_init_u.to_numpy(),
            # **{f"mac_init_u_{i}": self.mac_init_u.data[i].to_numpy() for i in range(self.dim)},
            "coarse_grid_control": self.coarse_grid_control.to_numpy(),
            # "constant_velocity_control": self.constant_velocity_control.to_numpy(),
        }
        # for i in range(self.delta_u_num):
        #     ckpt[f"grid_delta_u_{i}"] = self.grid_delta_u[i].to_numpy()
        # for i in range(self.delta_u_num):
        #     ckpt[f"coarse_grid_delta_control_{i}"] = self.coarse_grid_delta_control[i].to_numpy()
        np.savez(ckpt_path, **ckpt)
        print("PfmWind control parameters saved to", ckpt_path)
