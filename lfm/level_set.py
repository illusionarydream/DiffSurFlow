import taichi as ti

import level_set_utils
import taichi_utils
from mac_field import MacField
from controller import Polar_Controller, Section_Controller3D

from write_vtk import write_grid_vtk, write_mac_grid_vtk
from functools import reduce
import numpy as np
import math


@ti.data_oriented
class NeuralLevelSet2D:
    # TODO: Now is a very simple one. It should be more appropriate to optimization geometry.
    def __init__(self, dim, res, dx, boundary_types, real=float, base_level=3, needs_grad=False):
        # ! the obstacle should be totally inside the grid
        self.dim = dim
        self.res = res
        self.dx = dx
        self.real = real
        self.boundary_types = boundary_types
        self.needs_grad = needs_grad

        # Multi-layer Grid support
        self.n_mg_levels = int(math.log2(min(res))) - base_level + 1
        print("LevelSet: ", self.dim, self.res, self.boundary_types, self.n_mg_levels)

        self.reset()

        # * Controll
        # ellipse parameters
        self.center = ti.field(dtype=real, shape=(2))
        self.radius = ti.field(dtype=real, shape=(1), needs_grad=needs_grad)
        self.k = ti.field(dtype=real, shape=(1), needs_grad=needs_grad)

        # polar controller
        self.polar_num = 1
        self.polar_centers = ti.field(dtype=real, shape=(2 * self.polar_num), needs_grad=needs_grad)
        self.polar_controllers = [Polar_Controller(DOFs=16, target_radius=0.08, needs_grad=needs_grad) for _ in range(self.polar_num)]

        # amplifier parameters
        self.amplifier_p1_p2_p3y = ti.field(dtype=real, shape=(5), needs_grad=needs_grad)  # p1, p2, p3y

        # plate
        self.plate_num = 4
        self.plate_params = ti.field(dtype=real, shape=(5 * self.plate_num), needs_grad=needs_grad)
        self.constant_plate_params = ti.field(dtype=real, shape=(5 * self.plate_num), needs_grad=False)

    # * Reset
    def reset(self):
        """
        Basic structure:
        phi(i, j) ----- mac_ay(i, j) ----- phi(i+1, j)
        |               |                  |
        mac_ax(i, j) -- cell_type(i, j) -- mac_ax(i+1, j)
        |               |                  |
        phi(i, j+1) --- mac_ay(i, j+1) --- phi(i+1, j+1)
        """
        self.phi = ti.field(
            dtype=self.real,
            shape=tuple(_ + 1 for _ in self.res),
            needs_grad=self.needs_grad,
        )  # (res_x+1, res_y+1)
        self.mac_usolid = MacField(
            self.dim,
            self.res,
            None,
            self.real,
            self.real,
        )

        # multi-layer grid support
        self.cell_type = []
        self.mac_alpha = []
        self.mac_types = []
        for i in range(self.n_mg_levels):
            res = tuple(_ // (2**i) for _ in self.res)
            self.cell_type.append(ti.field(dtype=ti.i32, shape=res))
            self.mac_alpha.append(
                MacField(
                    self.dim,
                    res,
                    None,
                    self.real,
                    self.real,
                    needs_grad=self.needs_grad if i == 0 else False,
                )
            )  # only level 0 needs grad
            self.mac_types.append(
                MacField(
                    self.dim,
                    res,
                    None,
                    ti.i32,
                    ti.i32,
                )
            )

    # * Initialization
    @ti.kernel
    def init_constant_phi(self, value: ti.template()):
        for I in ti.grouped(self.phi):
            self.phi[I] = value

    @ti.kernel
    def init_ellipse_phi(self, center: ti.template(), radius: ti.template(), k: ti.template()):
        """
        create a ellipse level set, ellipse is solid
        radius: x-axis,
        k: y-axis / x-axis
        """
        for I in ti.grouped(self.phi):
            x = I[0] * self.dx - center[0]
            y = I[1] * self.dx - center[1]
            r0 = radius[0] / k[0]
            r1 = radius[0] * k[0]
            self.phi[I] = (x / r0) ** 2 + (y / r1) ** 2 - 1

    @ti.kernel
    def init_amplifier_phi(self, control: ti.template()):
        for I in ti.grouped(self.phi):
            x = I[0] * self.dx  # max 1
            y = I[1] * self.dx

            c_b = ti.Vector([0, 0, control[0], control[1], control[2], control[3], 1, control[4]])
            c_t = ti.Vector([0, 1, control[0], 1 - control[1], control[2], 1 - control[3], 1, 1 - control[4]])

            d2b = y - taichi_utils.interp_cubic_bezier(c_b, x)[1]
            d2t = taichi_utils.interp_cubic_bezier(c_t, x)[1] - y

            self.phi[I] = ti.min(d2b, d2t)

    @ti.kernel
    def init_phi(self, center: ti.template()):
        for I in ti.grouped(self.phi):
            min_sdf = 1e12
            for i in ti.static(range(self.polar_num)):
                x, y = I[0] * self.dx - center[2 * i], I[1] * self.dx - center[2 * i + 1]
                theta = ti.atan2(y, x)
                radius = ti.sqrt(x**2 + y**2)
                min_sdf = ti.min(
                    min_sdf,
                    self.polar_controllers[i].get_phi(theta, radius),
                )

            self.phi[I] = min_sdf

    @ti.kernel
    def init_plate_phi(self, control: ti.template()):
        """
        Initialize a single plate level set; phi < 0 means solid.
        control: [cx, cy, k, l, d]
            cx, cy:       center of the plate
            k:           slope of the plate
            l:           plate length
            d:        plate thickness
        """
        for I in ti.grouped(self.phi):
            for i in ti.static(range(self.plate_num)):
                # ? debug
                cx = self.constant_plate_params[5 * i]
                cy = self.constant_plate_params[5 * i + 1]
                l = self.constant_plate_params[5 * i + 3]
                d = self.constant_plate_params[5 * i + 4]

                # cx = control[5 * i]
                # cy = control[5 * i + 1]
                k = control[5 * i + 2]
                # l = control[5 * i + 3]
                # d = control[5 * i + 4]

                ax, ay = cx - 0.5 * l / ti.sqrt(1 + k * k), cy - 0.5 * k * l / ti.sqrt(1 + k * k)
                bx, by = cx + 0.5 * l / ti.sqrt(1 + k * k), cy + 0.5 * k * l / ti.sqrt(1 + k * k)

                # Convert grid index to physical coordinates (cell center)
                x = (I[0] + 0.5) * self.dx
                y = (I[1] + 0.5) * self.dx

                # Distance from the current point to the segment
                dist = level_set_utils.dist_to_seg(ax, ay, bx, by, x, y)

                # Update level set: negative value means inside the plate
                self.phi[I] = dist - d * 0.5

    # * Initialization from SDF
    @ti.kernel
    def init_mac_type(self):
        """
        mac_types denotes the type of edge.
        Fluid - Fluid: FLUID
        One is Solid: SOLID
        One is Empty: AIR
        """
        for I in ti.grouped(self.mac_types[0].data[0]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 1)]
            if x > 0 or y > 0:  # any of point is in fluid
                self.mac_types[0].data[0][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[0][I] = level_set_utils.SOLID

            # boundary condition
            if I[0] < 1:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 0]
            if I[0] > self.res[0] - 1:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 1]

        for I in ti.grouped(self.mac_types[0].data[1]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 0)]
            if x > 0 or y > 0:
                self.mac_types[0].data[1][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[1][I] = level_set_utils.SOLID

            # boundary condition
            if I[1] < 1:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 0]
            if I[1] > self.res[1] - 1:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 1]

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_types[l].data[0]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2, I[1] * 2 + 1])
                if self.mac_types[l - 1].data[0][son0] == level_set_utils.FLUID or self.mac_types[l - 1].data[0][son1] == level_set_utils.FLUID:
                    self.mac_types[l].data[0][I] = level_set_utils.FLUID
                elif self.mac_types[l - 1].data[0][son0] == level_set_utils.SOLID or self.mac_types[l - 1].data[0][son1] == level_set_utils.SOLID:
                    self.mac_types[l].data[0][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[0][I] = level_set_utils.AIR

            for I in ti.grouped(self.mac_types[l].data[1]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2 + 1, I[1] * 2])
                if self.mac_types[l - 1].data[1][son0] == level_set_utils.FLUID or self.mac_types[l - 1].data[1][son1] == level_set_utils.FLUID:
                    self.mac_types[l].data[1][I] = level_set_utils.FLUID
                elif self.mac_types[l - 1].data[1][son0] == level_set_utils.SOLID or self.mac_types[l - 1].data[1][son1] == level_set_utils.SOLID:
                    self.mac_types[l].data[1][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[1][I] = level_set_utils.AIR

    @ti.kernel
    def init_cell_type(self):
        """
        cell_type denotes the type of the cell.
        cell_type = FLUID: 4/8 mac edges has one fluid
        cell_type = SOLID: 4/8 mac edges has one solid
        cell type = AIR: no air cell now
        """
        for l in ti.static(range(0, self.n_mg_levels)):
            for I in ti.grouped(self.cell_type[l]):
                if (
                    self.mac_types[l].data[0][I] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][I] == level_set_utils.FLUID
                    or self.mac_types[l].data[0][I[0] + 1, I[1]] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][I[0], I[1] + 1] == level_set_utils.FLUID
                ):
                    self.cell_type[l][I] = level_set_utils.FLUID
                else:
                    self.cell_type[l][I] = level_set_utils.SOLID

    @ti.kernel
    def init_mac_alpha(self):
        """
        mac_alpha denotes the fluid permeability of the edge.
        mac_alpha = fluid / (fluid + solid)
        """
        for I in ti.grouped(self.mac_alpha[0].data[0]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 1)]

            if self.mac_types[0].data[0][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[0][I] = 0
            elif x >= 0 and y >= 0:
                self.mac_alpha[0].data[0][I] = 1
            elif x >= 0 and y < 0:
                self.mac_alpha[0].data[0][I] = x / (x - y)
            elif x < 0 and y >= 0:
                self.mac_alpha[0].data[0][I] = y / (y - x)
            else:
                self.mac_alpha[0].data[0][I] = 0

        for I in ti.grouped(self.mac_alpha[0].data[1]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 0)]

            if self.mac_types[0].data[1][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[1][I] = 0
            elif x >= 0 and y >= 0:
                self.mac_alpha[0].data[1][I] = 1
            elif x >= 0 and y < 0:
                self.mac_alpha[0].data[1][I] = x / (x - y)
            elif x < 0 and y >= 0:
                self.mac_alpha[0].data[1][I] = y / (y - x)
            else:
                self.mac_alpha[0].data[1][I] = 0

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_alpha[l].data[0]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2, I[1] * 2 + 1])
                self.mac_alpha[l].data[0][I] = 0.5 * (self.mac_alpha[l - 1].data[0][son0] + self.mac_alpha[l - 1].data[0][son1])

            for I in ti.grouped(self.mac_alpha[l].data[1]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2 + 1, I[1] * 2])
                self.mac_alpha[l].data[1][I] = 0.5 * (self.mac_alpha[l - 1].data[1][son0] + self.mac_alpha[l - 1].data[1][son1])

    @ti.kernel
    def init_mac_usolid(self):
        """
        mac_usolid denotes the velocity of the solid boundary.
        """
        for I in ti.grouped(self.mac_usolid.data[0]):
            if I[0] < 1 and self.boundary_types[0, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0.2  # TODO: Need to be set each time
            elif I[0] > self.res[0] - 1 and self.boundary_types[0, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0
            else:
                self.mac_usolid.data[0][I] = 0

        for I in ti.grouped(self.mac_usolid.data[1]):
            if I[1] < 1 and self.boundary_types[1, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0
            elif I[1] > self.res[1] - 1 and self.boundary_types[1, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0
            else:
                self.mac_usolid.data[1][I] = 0

    ############################
    ############################

    def init_control_params(self, diy1=0.08):
        # ellipse parameters
        self.radius.fill(diy1)
        self.k.fill(1.0)
        self.center.from_numpy(np.array([0.5, 0.5]).astype(np.float32))

        # polar controller
        for i in range(self.polar_num):
            self.polar_controllers[i].init_weights()
        self.polar_centers.from_numpy(np.array([0.25, 0.5]).astype(np.float32))

        # amplifier parameters
        self.amplifier_p1_p2_p3y.from_numpy(np.array([0.3, 0.1, 0.7, 0.1, 0.2]))

        # plate parameters
        # fmt: off
        np_params = np.array(
            [
                0.5, 0.25, 1, 0.4, 0.04,  # plate 1 
                0.5, 0.75, -1, 0.4, 0.04,  # plate 2 
                1.0, 0.25, 1, 0.4, 0.04,  # plate 1 
                1.0, 0.75, -1, 0.4, 0.04,  # plate 2 
            ]
        ).astype(np.float32)
        # fmt: on
        self.plate_params.from_numpy(np_params)
        self.constant_plate_params.from_numpy(np_params)

    # * Main function
    def init_levelset(self):
        self.init_constant_phi(1e12)

        # TODO: Need to be set each time
        # polar controller init: phi -> polar_controller
        # for i in ti.static(range(self.polar_num)):
        #     self.polar_controllers[i].calculate_area()
        #     self.polar_controllers[i].calculate_ratio()
        # print("Polar controller area: ", [self.polar_controllers[i].area[None] for i in range(self.polar_num)])
        # self.init_phi(self.polar_centers)

        # amplifier init: phi -> amplifier
        self.init_amplifier_phi(self.amplifier_p1_p2_p3y)

        # ellipse init: phi -> ellipse
        # self.init_ellipse_phi(
        #     center=ti.Vector([0.25, 0.5]),
        #     radius=self.radius,
        #     k=self.k,
        # )

        # plate init: phi -> plate
        # self.init_plate_phi(self.plate_params)

        # mac type init: phi -> mac_type
        self.init_mac_type()

        # mac_alpha init: phi -> mac_alpha
        self.init_mac_alpha()

        # cell type init: mac_type -> cell_type
        self.init_cell_type()

        # mac_usolid init
        self.init_mac_usolid()

    def init_levelset_grad(self):
        # mac_alpha.grad -> phi.grad
        self.init_mac_alpha.grad()

        # TODO: Need to be set each time
        # phi.grad -> radius.grad
        # self.init_phi.grad(self.polar_centers)
        # for i in ti.static(range(self.polar_num)):
        #     self.polar_controllers[i].calculate_ratio.grad()
        #     self.polar_controllers[i].calculate_area.grad()

        self.init_amplifier_phi.grad(self.amplifier_p1_p2_p3y)

        # self.init_ellipse_phi.grad(
        #     center=ti.Vector([0.25, 0.5]),
        #     radius=self.radius,
        #     k=self.k,
        # )

        # self.init_plate_phi.grad(self.plate_params)

    # * Gradient
    def clear_grad(self):
        for i in ti.static(range(self.dim)):
            self.mac_alpha[0].data[i].grad.fill(0)

        self.phi.grad.fill(0)
        for i in ti.static(range(self.polar_num)):
            self.polar_controllers[i].clear_grad()

        self.plate_params.grad.fill(0)
        self.amplifier_p1_p2_p3y.grad.fill(0)

    def get_shape(self):
        # TODO: Need to be set each time
        # return [self.radius.shape]
        # return [self.k.shape]
        # return sum([self.polar_controllers[i].get_shape() for i in range(self.polar_num)], [])
        # return sum(
        # [self.polar_controllers[i].get_shape() for i in range(self.polar_num)],
        # [self.polar_centers.shape],
        # )
        return [self.amplifier_p1_p2_p3y.shape]
        # return [self.plate_params.shape]

    def get_parameter(self):
        # TODO: Need to be set each time
        # return [self.radius]
        # return [self.k]
        # return sum([self.polar_controllers[i].get_parameter() for i in range(self.polar_num)], [])
        # return sum(
        # [self.polar_controllers[i] for i in range(self.polar_num)],
        # [self.polar_centers],
        # )
        return [self.amplifier_p1_p2_p3y]
        # return [self.plate_params]

    # * load and save control parameters
    def load_ckpts(self, ckpt_path):
        # TODO: Need to be set each time
        ckpt = np.load(ckpt_path)
        # self.radius.from_numpy(ckpt["radius"])
        # self.k.from_numpy(ckpt["k"])
        # self.polar_centers.from_numpy(ckpt["polar_centers"])
        # self.plate_params.from_numpy(ckpt["plate_params"])
        self.amplifier_p1_p2_p3y.from_numpy(ckpt["amplifier_p1_p2_p3y"])
        print("Neural level set loaded from ", ckpt_path)

        # for i in range(self.polar_num):
        #     self.polar_controllers[i].load_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_ckpts(self, ckpt_path):
        # TODO: Need to be set each time
        ckpt = {
            # "radius": self.radius.to_numpy(),
            # "k": self.k.to_numpy(),
            # "polar_centers": self.polar_centers.to_numpy(),
            # "plate_params": self.plate_params.to_numpy(),
            "amplifier_p1_p2_p3y": self.amplifier_p1_p2_p3y.to_numpy(),
        }
        np.savez(ckpt_path, **ckpt)
        print("Neural level set saved to ", ckpt_path)

        # for i in range(self.polar_num):
        #     self.polar_controllers[i].save_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_levelset(self, base_dir, idx=0):
        # write phi
        write_grid_vtk(
            [self.res[0] + 1, self.res[1] + 1],
            self.dx,
            {
                "phi": self.phi,
            },
            base_dir + "/phi_" + str(idx),
        )

        # write cell_type
        write_grid_vtk(
            self.res,
            self.dx,
            {
                "cell_type0": self.cell_type[0],
            },
            base_dir + "/cell_" + str(idx),
        )

        # write mac_type, mac_alpha, mac_usolid
        write_mac_grid_vtk(
            self.res,
            self.dx,
            [
                {
                    "mac_alpha": self.mac_alpha[0].data[d],
                    "mac_type": self.mac_types[0].data[d],
                    "mac_usolid": self.mac_usolid.data[d],
                }
                for d in range(2)
            ],
            [base_dir + f"/_mac{d}_" + str(idx) for d in range(2)],
        )


@ti.data_oriented
class NeuralLevelSet3D:
    # TODO: Now is a very simple one. It should be more appropriate to optimization geometry.
    def __init__(self, dim, res, dx, boundary_types, real=float, base_level=3, needs_grad=False):
        # ! the obstacle should be totally inside the grid
        self.dim = dim
        self.res = res
        self.dx = dx
        self.real = real
        self.boundary_types = boundary_types
        self.needs_grad = needs_grad

        # super sample phi
        self.super_sample_rate = 1  # NOTE: At least 1

        # Multi-layer Grid support
        self.n_mg_levels = int(math.log2(min(res))) - base_level + 1
        print("LevelSet: ", self.dim, self.res, self.boundary_types, self.n_mg_levels)

        self.reset()

        # * Controll
        # Sphere parameters
        self.center = ti.field(dtype=self.real, shape=(3))
        self.radius = ti.field(dtype=self.real, shape=(1), needs_grad=self.needs_grad)

        # Section controller
        self.controller_num = 3
        # self.section_controllers = [Section_Controller3D(needs_grad=needs_grad) for _ in range(self.controller_num)]
        self.section_controllers = [
            Section_Controller3D(DOFs_section=16, use_mode=1, needs_grad=needs_grad),  # plane body
            Section_Controller3D(DOFs_section=2, use_mode=2, needs_grad=needs_grad),  # left wing
            Section_Controller3D(DOFs_section=2, use_mode=2, needs_grad=needs_grad),  # right wing
        ]

        # Orientation parameters
        self.object_num = 8
        self.obj_centers = ti.field(dtype=self.real, shape=(3 * self.object_num))
        self.obj_scales = ti.field(dtype=self.real, shape=(3 * self.object_num))
        self.obj_offset = ti.field(dtype=self.real, shape=(2 * self.object_num), needs_grad=self.needs_grad)
        self.obj_thetas = ti.field(dtype=self.real, shape=(self.object_num), needs_grad=self.needs_grad)

    # * Reset
    def reset(self):
        # Geometry related fields
        self.phi0 = ti.field(dtype=self.real, shape=(257, 257, 257))
        # (res_x + 1, res_y + 1, res_z + 1)
        self.phi_constant = ti.field(dtype=self.real, shape=tuple(self.super_sample_rate * _ + 1 for _ in self.res))
        self.phi = ti.field(dtype=self.real, shape=tuple(self.super_sample_rate * _ + 1 for _ in self.res), needs_grad=self.needs_grad)
        # (res_x + 1, res_y, res_z), (res_x, res_y + 1, res_z), (res_x, res_y, res_z + 1)
        self.mac_usolid = MacField(self.dim, self.res, None, self.real, self.real)
        # (res_x, res_y, res_z)
        self.cell_index = ti.field(dtype=ti.i32, shape=self.res)
        # (res_x, res_y, res_z)
        self.cell_normal = ti.Vector.field(self.dim, dtype=self.real, shape=self.res, needs_grad=self.needs_grad)

        # multi-layer grid support
        self.cell_type = []
        self.mac_alpha = []
        self.mac_types = []
        for i in range(self.n_mg_levels):
            res = tuple(_ // (2**i) for _ in self.res)
            self.cell_type.append(ti.field(dtype=ti.i32, shape=res))
            self.mac_alpha.append(
                MacField(
                    self.dim,
                    res,
                    None,
                    self.real,
                    self.real,
                    needs_grad=self.needs_grad if i == 0 else False,
                )
            )  # only level 0 needs grad
            self.mac_types.append(MacField(self.dim, res, None, ti.i32, ti.i32))

    # * Initialization
    @ti.func
    def query_phi(self, pos, id, phi0):
        """
        Query level set value at position pos (physical coordinate)
        """
        x, y, z = pos[0], pos[1], pos[2]
        min_sdf = 1e12

        # * section controller case: airplane or airfoil
        # for i in ti.static(range(self.controller_num)):
        #     min_sdf = ti.min(
        #         min_sdf,
        #         self.section_controllers[i].get_phi(ti.Vector([x, y, z])),
        #     )

        # * airplane case
        # min_sdf = ti.min(
        #     min_sdf,
        #     self.section_controllers[0].get_phi(ti.Vector([y, x, z])),
        # )  # plane body

        # min_sdf = ti.min(
        #     min_sdf,
        #     self.section_controllers[1].get_phi(ti.Vector([x, y, z])),
        # )  # left wing

        # min_sdf = ti.min(
        #     min_sdf,
        #     self.section_controllers[2].get_phi(ti.Vector([1.0 - x, y, z])),
        # )  # right wing

        # * cylinder sdf
        # min_sdf = ti.sqrt((y - 0.5) * (y - 0.5) + (z - 0.5) * (z - 0.5)) - self.radius[0]

        # * sphere sdf
        # x0, y0, z0 = self.center[0], self.center[1], self.center[2]
        # min_sdf = ti.Vector([x - x0, y - y0, z - z0]).norm() - self.radius[0]

        # * init phi from phi
        # map to offset space
        offset = ti.Vector(
            [
                0.1 * (level_set_utils.sigmoid(self.obj_offset[2 * id]) - 0.5),
                0.1 * (level_set_utils.sigmoid(self.obj_offset[2 * id + 1]) - 0.5),
                0,
            ]
        )
        # map to physical space
        x1_2_c = ti.Vector(
            [
                x - self.obj_centers[3 * id] + offset[0],
                y - self.obj_centers[3 * id + 1] + offset[1],
                z - self.obj_centers[3 * id + 2] + offset[2],
            ]
        )
        # rotation around z
        c_, s_ = ti.cos(-self.obj_thetas[id]), ti.sin(-self.obj_thetas[id])
        xx = x1_2_c[0] * c_ - x1_2_c[1] * s_
        yy = x1_2_c[0] * s_ + x1_2_c[1] * c_
        zz = x1_2_c[2]

        # scale
        x0_2_c = ti.Vector(
            [
                xx / self.obj_scales[3 * id],
                yy / self.obj_scales[3 * id + 1],
                zz / self.obj_scales[3 * id + 2],
            ]
        )

        # map back to phi0 grid index
        shape0 = phi0.shape
        J = ti.Vector([x0_2_c[0] + 0.5, x0_2_c[1] + 0.5, x0_2_c[2] + 0.5]) * (shape0[2] - 1)

        # interpolation (trilinear)
        if 0 <= J[0] < shape0[0] and 0 <= J[1] < shape0[1] and 0 <= J[2] < shape0[2]:
            max_scale = ti.max(
                self.obj_scales[3 * id],
                ti.max(
                    self.obj_scales[3 * id + 1],
                    self.obj_scales[3 * id + 2],
                ),
            )
            min_sdf = ti.min(
                min_sdf,
                level_set_utils.sample_bspline_quintic(phi0, J) * max_scale,  # scale the sdf
                # level_set_utils.sample_bspline(phi0, J) / max_scale,
                # level_set_utils.sample_trilinear(phi0, J) / max_scale,
            )

        return min_sdf

    @ti.kernel
    def init_phi_constant(self, id: int, phi0: ti.template()):
        for I in ti.grouped(self.phi):
            x, y, z = I[0] * self.dx, I[1] * self.dx, I[2] * self.dx

            # super sample
            x = x / self.super_sample_rate
            y = y / self.super_sample_rate
            z = z / self.super_sample_rate

            min_sdf = self.query_phi(ti.Vector([x, y, z]), id, phi0)
            self.phi_constant[I] = ti.min(self.phi_constant[I], min_sdf)

    @ti.kernel
    def init_phi(self, id: int, phi0: ti.template()):
        for I in ti.grouped(self.phi):
            x, y, z = I[0] * self.dx, I[1] * self.dx, I[2] * self.dx

            # super sample
            x = x / self.super_sample_rate
            y = y / self.super_sample_rate
            z = z / self.super_sample_rate

            # min_sdf = 1e12

            # * uniform
            # for id in ti.static(range(self.object_num)):
            #     min_sdf = ti.min(
            #         min_sdf,
            #         self.query_phi(ti.Vector([x, y, z]), id, self.phi0),
            #     )

            # * small city1
            # for id in ti.static(range(7)):
            #     min_sdf = ti.min(
            #         min_sdf,
            #         self.query_phi(ti.Vector([x, y, z]), id, self.phi0),
            #     )self.phi[I]

            # min_sdf = ti.min(min_sdf, self.query_phi(ti.Vector([x, y, z]), 7, self.phi1))
            # min_sdf = ti.min(min_sdf, self.query_phi(ti.Vector([x, y, z]), 8, self.phi2))
            # min_sdf = ti.min(min_sdf, self.query_phi(ti.Vector([x, y, z]), 9, self.phi3))

            # ! WARNING: NO OVERLAP!!!
            min_sdf = self.query_phi(ti.Vector([x, y, z]), id, phi0)
            if min_sdf < 4 * self.dx:
                self.phi[I] = ti.min(self.phi_constant[I], min_sdf)

        for I in ti.grouped(self.cell_index):
            D = self.super_sample_rate
            for i, j, k in ti.ndrange(D + 1, D + 1, D + 1):
                idx = I * D + ti.Vector([i, j, k])
                # ! WARNING: NO OVERLAP!!!
                if self.cell_index[I] == -1 and self.phi[idx] < ti.min(0.0, self.phi_constant[idx]):
                    self.cell_index[I] = id

    @ti.kernel
    def init_cell_normal(self):
        for I in ti.grouped(self.cell_normal):
            D = self.super_sample_rate
            normal = ti.Vector([0.0, 0.0, 0.0])
            for i, j, k in ti.ndrange(D, D, D):
                idx = I * D + ti.Vector([i, j, k])
                phi000, phi001 = self.phi[idx], self.phi[idx + ti.Vector([0, 0, 1])]
                phi010, phi011 = self.phi[idx + ti.Vector([0, 1, 0])], self.phi[idx + ti.Vector([0, 1, 1])]
                phi100, phi101 = self.phi[idx + ti.Vector([1, 0, 0])], self.phi[idx + ti.Vector([1, 0, 1])]
                phi110, phi111 = self.phi[idx + ti.Vector([1, 1, 0])], self.phi[idx + ti.Vector([1, 1, 1])]
                # get grad phi
                dphi_dx = 0.25 * ((phi100 - phi000) + (phi101 - phi001) + (phi110 - phi010) + (phi111 - phi011))
                dphi_dy = 0.25 * ((phi010 - phi000) + (phi011 - phi001) + (phi110 - phi100) + (phi111 - phi101))
                dphi_dz = 0.25 * ((phi001 - phi000) + (phi011 - phi010) + (phi101 - phi100) + (phi111 - phi110))
                grad = ti.Vector([dphi_dx, dphi_dy, dphi_dz])

                normal += grad / (grad.norm() + 1e-6)

            self.cell_normal[I] = normal / (normal.norm() + 1e-6)

    @ti.kernel
    def init_mac_type(self):
        """
        mac_types denotes the type of face.
        1. FLUID: 4 points of the face has one fluid
        2. SOLID: 4 points of the face has one solid
        3. Apply boundary condition
        """

        # horizontal face
        for I in ti.grouped(self.mac_types[0].data[0]):
            flag = False
            I0 = I * self.super_sample_rate
            for j, k in ti.ndrange(self.super_sample_rate + 1, self.super_sample_rate + 1):
                if self.phi[I0[0], I0[1] + j, I0[2] + k] > 0:
                    flag = True
            if flag:
                self.mac_types[0].data[0][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[0][I] = level_set_utils.SOLID

            # boundary condition
            if I[0] < 1 and self.mac_types[0].data[0][I] == level_set_utils.FLUID:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 0]
            if I[0] > self.res[0] - 1 and self.mac_types[0].data[0][I] == level_set_utils.FLUID:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 1]

        # vertical face
        for I in ti.grouped(self.mac_types[0].data[1]):
            flag = False
            I0 = I * self.super_sample_rate
            for i, k in ti.ndrange(self.super_sample_rate + 1, self.super_sample_rate + 1):
                if self.phi[I0[0] + i, I0[1], I0[2] + k] > 0:
                    flag = True
            if flag:
                self.mac_types[0].data[1][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[1][I] = level_set_utils.SOLID

            # boundary condition
            if I[1] < 1 and self.mac_types[0].data[1][I] == level_set_utils.FLUID:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 0]
            if I[1] > self.res[1] - 1 and self.mac_types[0].data[1][I] == level_set_utils.FLUID:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 1]

        # depth face
        for I in ti.grouped(self.mac_types[0].data[2]):
            flag = False
            I0 = I * self.super_sample_rate
            for i, j in ti.ndrange(self.super_sample_rate + 1, self.super_sample_rate + 1):
                if self.phi[I0[0] + i, I0[1] + j, I0[2]] > 0:
                    flag = True
            if flag:
                self.mac_types[0].data[2][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[2][I] = level_set_utils.SOLID
            # boundary condition
            if I[2] < 1 and self.mac_types[0].data[2][I] == level_set_utils.FLUID:
                self.mac_types[0].data[2][I] = self.boundary_types[2, 0]
            if I[2] > self.res[2] - 1 and self.mac_types[0].data[2][I] == level_set_utils.FLUID:
                self.mac_types[0].data[2][I] = self.boundary_types[2, 1]

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_types[l].data[0]):
                type00, type01, type10, type11 = (
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2 + 1],
                )
                if (
                    type00 == level_set_utils.FLUID
                    or type01 == level_set_utils.FLUID
                    or type10 == level_set_utils.FLUID
                    or type11 == level_set_utils.FLUID
                ):
                    self.mac_types[l].data[0][I] = level_set_utils.FLUID
                elif (
                    type00 == level_set_utils.SOLID
                    or type01 == level_set_utils.SOLID
                    or type10 == level_set_utils.SOLID
                    or type11 == level_set_utils.SOLID
                ):
                    self.mac_types[l].data[0][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[0][I] = level_set_utils.AIR

            for I in ti.grouped(self.mac_types[l].data[1]):
                type00, type01, type10, type11 = (
                    self.mac_types[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_types[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2 + 1],
                )
                if (
                    type00 == level_set_utils.FLUID
                    or type01 == level_set_utils.FLUID
                    or type10 == level_set_utils.FLUID
                    or type11 == level_set_utils.FLUID
                ):
                    self.mac_types[l].data[1][I] = level_set_utils.FLUID
                elif (
                    type00 == level_set_utils.SOLID
                    or type01 == level_set_utils.SOLID
                    or type10 == level_set_utils.SOLID
                    or type11 == level_set_utils.SOLID
                ):
                    self.mac_types[l].data[1][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[1][I] = level_set_utils.AIR

            for I in ti.grouped(self.mac_types[l].data[2]):
                type00, type01, type10, type11 = (
                    self.mac_types[l - 1].data[2][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[2][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[2][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_types[l - 1].data[2][I[0] * 2 + 1, I[1] * 2 + 1, I[2] * 2],
                )
                if (
                    type00 == level_set_utils.FLUID
                    or type01 == level_set_utils.FLUID
                    or type10 == level_set_utils.FLUID
                    or type11 == level_set_utils.FLUID
                ):
                    self.mac_types[l].data[2][I] = level_set_utils.FLUID
                elif (
                    type00 == level_set_utils.SOLID
                    or type01 == level_set_utils.SOLID
                    or type10 == level_set_utils.SOLID
                    or type11 == level_set_utils.SOLID
                ):
                    self.mac_types[l].data[2][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[2][I] = level_set_utils.AIR

    @ti.kernel
    def init_mac_alpha(self):
        """
        mac_alpha denotes the fluid permeability of the edge.
        mac_alpha = 1 - solid coverage
        """
        for I in ti.grouped(self.mac_alpha[0].data[0]):
            if self.mac_types[0].data[0][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[0][I] = 0
            else:
                I0 = I * self.super_sample_rate
                cell_coverage = 0.0
                for j, k in ti.static(ti.ndrange(self.super_sample_rate, self.super_sample_rate)):
                    phi00, phi01, phi10, phi11 = (
                        self.phi[I0[0], I0[1] + j, I0[2] + k],
                        self.phi[I0[0], I0[1] + j, I0[2] + k + 1],
                        self.phi[I0[0], I0[1] + j + 1, I0[2] + k],
                        self.phi[I0[0], I0[1] + j + 1, I0[2] + k + 1],
                    )
                    cell_coverage += level_set_utils.estimate_cell_coverage(phi00, phi01, phi10, phi11)
                self.mac_alpha[0].data[0][I] = 1.0 - cell_coverage / self.super_sample_rate**2

        for I in ti.grouped(self.mac_alpha[0].data[1]):
            if self.mac_types[0].data[1][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[1][I] = 0
            else:
                I0 = I * self.super_sample_rate
                cell_coverage = 0.0
                for i, k in ti.static(ti.ndrange(self.super_sample_rate, self.super_sample_rate)):
                    phi00, phi01, phi10, phi11 = (
                        self.phi[I0[0] + i, I0[1], I0[2] + k],
                        self.phi[I0[0] + i + 1, I0[1], I0[2] + k],
                        self.phi[I0[0] + i, I0[1], I0[2] + k + 1],
                        self.phi[I0[0] + i + 1, I0[1], I0[2] + k + 1],
                    )
                    cell_coverage += level_set_utils.estimate_cell_coverage(phi00, phi01, phi10, phi11)
                self.mac_alpha[0].data[1][I] = 1.0 - cell_coverage / self.super_sample_rate**2

        for I in ti.grouped(self.mac_alpha[0].data[2]):
            if self.mac_types[0].data[2][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[2][I] = 0
            else:
                I0 = I * self.super_sample_rate
                cell_coverage = 0.0
                for i, j in ti.static(ti.ndrange(self.super_sample_rate, self.super_sample_rate)):
                    phi00, phi01, phi10, phi11 = (
                        self.phi[I0[0] + i, I0[1] + j, I0[2]],
                        self.phi[I0[0] + i, I0[1] + j + 1, I0[2]],
                        self.phi[I0[0] + i + 1, I0[1] + j, I0[2]],
                        self.phi[I0[0] + i + 1, I0[1] + j + 1, I0[2]],
                    )
                    cell_coverage += level_set_utils.estimate_cell_coverage(phi00, phi01, phi10, phi11)
                self.mac_alpha[0].data[2][I] = 1.0 - cell_coverage / self.super_sample_rate**2

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_alpha[l].data[0]):
                alpha00, alpha01, alpha10, alpha11 = (
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2 + 1],
                )
                self.mac_alpha[l].data[0][I] = 0.25 * (alpha00 + alpha01 + alpha10 + alpha11)

            for I in ti.grouped(self.mac_alpha[l].data[1]):
                alpha00, alpha01, alpha10, alpha11 = (
                    self.mac_alpha[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_alpha[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2 + 1],
                )
                self.mac_alpha[l].data[1][I] = 0.25 * (alpha00 + alpha01 + alpha10 + alpha11)

            for I in ti.grouped(self.mac_alpha[l].data[2]):
                alpha00, alpha01, alpha10, alpha11 = (
                    self.mac_alpha[l - 1].data[2][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[2][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[2][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_alpha[l - 1].data[2][I[0] * 2 + 1, I[1] * 2 + 1, I[2] * 2],
                )
                self.mac_alpha[l].data[2][I] = 0.25 * (alpha00 + alpha01 + alpha10 + alpha11)

    @ti.kernel
    def init_cell_type(self):
        """
        cell_type denotes the type of the cell.
        1. FLUID: 6 mac faces has one fluid
        2. SOLID: 6 mac faces has one solid
        3. AIR: no air cell now
        """
        for l in ti.static(range(0, self.n_mg_levels)):
            for i, j, k in self.cell_type[l]:
                if (
                    self.mac_types[l].data[0][i, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[0][i + 1, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][i, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][i, j + 1, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[2][i, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[2][i, j, k + 1] == level_set_utils.FLUID
                ) and (
                    self.mac_alpha[l].data[0][i, j, k] > 0
                    or self.mac_alpha[l].data[0][i + 1, j, k] > 0
                    or self.mac_alpha[l].data[1][i, j, k] > 0
                    or self.mac_alpha[l].data[1][i, j + 1, k] > 0
                    or self.mac_alpha[l].data[2][i, j, k] > 0
                    or self.mac_alpha[l].data[2][i, j, k + 1] > 0
                ):
                    self.cell_type[l][i, j, k] = level_set_utils.FLUID

                else:
                    self.cell_type[l][i, j, k] = level_set_utils.SOLID

    @ti.kernel
    def init_mac_usolid(self):
        """
        mac_usolid denotes the velocity of the solid boundary.
        mac_usolid = 0
        """
        for I in ti.grouped(self.mac_usolid.data[0]):
            if I[0] < 1 and self.boundary_types[0, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0
            elif I[0] > self.res[0] - 1 and self.boundary_types[0, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0
            else:
                self.mac_usolid.data[0][I] = 0

        for I in ti.grouped(self.mac_usolid.data[1]):
            if I[1] < 1 and self.boundary_types[1, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0  # TODO: Need to be set each time
            elif I[1] > self.res[1] - 1 and self.boundary_types[1, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0
            else:
                self.mac_usolid.data[1][I] = 0

        for I in ti.grouped(self.mac_usolid.data[2]):
            if I[2] < 1 and self.boundary_types[2, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[2][I] = 0
            elif I[2] > self.res[2] - 1 and self.boundary_types[2, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[2][I] = 0
            else:
                self.mac_usolid.data[2][I] = 0

    ############################
    ############################

    def init_control_params(self, params_list=None):

        # sphere parameters
        self.radius.from_numpy(np.array([self.dx * 10]).astype(np.float32))
        self.center.from_numpy(np.array([1.0, 1.0, 0.4]).astype(np.float32))

        # section controller
        # for i in range(self.controller_num):
        #     self.section_controllers[i].init_weights()

        self.section_controllers[0].init_weights(0.1, 1.00)
        self.section_controllers[1].init_weights(0.5, 0.95)
        self.section_controllers[2].init_weights(0.5, 0.95)

        # orientation parameters
        # self.obj_offset.fill(0.0)

        # * constant theta for all objects
        # self.obj_thetas.fill(params_list[0])
        # * random theta for all objects
        # random_seed = int(params_list[0])
        # np.random.seed(random_seed)
        # for i in range(self.object_num):
        #     self.obj_thetas[i] = np.random.uniform(-np.pi, np.pi)
        # * load params
        # self.obj_thetas.from_numpy(params_list[0])

    # * Main function
    def init_levelset(self):
        # TODO: Need to be set each time
        # phi init
        # NOTE: phi cannot be overlayed due to the autograd limitation
        # for i in ti.static(range(self.controller_num)):
        #     self.section_controllers[i].clamp_weights()
        #     self.section_controllers[i].calculate_volume(self.section_controllers[i].volume)
        self.phi.fill(1e12)
        # self.phi_constant.fill(1e12)
        # self.cell_index.fill(-1)  # empty cell
        # self.init_phi()

        # cell normal inti: phi -> cell_normal
        self.init_cell_normal()

        # mac type init: phi -> mac_type
        self.init_mac_type()

        # mac_alpha init: phi -> mac_alpha
        self.init_mac_alpha()

        # cell type init: mac_type -> cell_type
        self.init_cell_type()

        # mac_usolid init
        self.init_mac_usolid()

    def init_levelset_grad(self):
        # mac_alpha.grad -> phi.grad
        self.init_mac_alpha.grad()

        # cell normal.grad -> phi.grad
        self.init_cell_normal.grad()

        # TODO: Need to be set each time
        # phi.grad -> controller.grad
        # self.init_phi.grad()
        # for i in ti.static(range(self.controller_num)):
        #     self.section_controllers[i].calculate_volume.grad(self.section_controllers[i].volume)

    # * Gradient
    def clear_grad(self):
        for d in ti.static(range(self.dim)):
            self.mac_alpha[0].data[d].grad.fill(0)
        self.phi.grad.fill(0)
        self.cell_normal.grad.fill(0)

        # Sphere parameters
        self.radius.grad.fill(0)

        # Polar controller
        for i in ti.static(range(self.controller_num)):
            self.section_controllers[i].clear_grad()

        # Orientation parameters
        self.obj_offset.grad.fill(0)
        self.obj_thetas.grad.fill(0)

    def get_shape(self):
        # TODO: Need to be set each time
        # return [self.radius.shape]
        # return sum([self.section_controllers[i].get_shape() for i in range(self.controller_num)], [])
        # return [self.obj_thetas.shape, self.obj_offset.shape]
        return [self.obj_thetas.shape]

    def get_parameter(self):
        # TODO: Need to be set each time
        # return [self.radius]
        # return sum([self.section_controllers[i].get_parameter() for i in range(self.controller_num)], [])
        # return [self.obj_thetas, self.obj_offset]
        return [self.obj_thetas]

    # * load and save control parameters
    def load_levelset(self, phi, levelset_path):
        levelset = np.load(levelset_path)
        phi.from_numpy(levelset)
        print("Level set loaded from ", levelset_path)

    def load_ckpts(self, ckpt_path):
        # TODO: Need to be set each time
        ckpt = np.load(ckpt_path)
        self.radius.from_numpy(ckpt["radius"])
        self.center.from_numpy(ckpt["center"])
        self.obj_thetas.from_numpy(ckpt["obj_thetas"])
        self.obj_offset.from_numpy(ckpt["obj_offset"])
        print("Neural level set loaded from ", ckpt_path)

        # for i in range(self.controller_num):
        #     self.section_controllers[i].load_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_ckpts(self, ckpt_path):
        # TODO: Need to be set each time
        ckpt = {
            "radius": self.radius.to_numpy(),
            "center": self.center.to_numpy(),
            "obj_thetas": self.obj_thetas.to_numpy(),
            "obj_offset": self.obj_offset.to_numpy(),
        }
        np.savez(ckpt_path, **ckpt)
        print("Neural level set saved to ", ckpt_path)
        # for i in range(self.controller_num):
        #     self.section_controllers[i].save_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_levelset(self, base_dir, idx=0):
        # write phi
        write_grid_vtk(
            [self.phi.shape[0], self.phi.shape[1], self.phi.shape[2]],
            self.dx,
            {
                "phi": self.phi,
            },
            base_dir + "/phi_" + str(idx),
        )
