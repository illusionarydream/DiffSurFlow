import taichi as ti

import time
import level_set_utils
from level_set_utils import *
from tensor import *
from mac_field import MacField

@ti.data_oriented
class ParticleSurfaceTension:
    def __init__(self, simulator, sigma):
        self.dim = simulator.dim
        self.res = simulator.res
        self.mac_res = simulator.mac_res
        self.dx = simulator.dx
        self.real = simulator.real

        self.sigma = sigma # surface tension coefficient

        self.simulator = simulator
        self.level_set = simulator.level_set
        self.dv_buffer=MacField(self.dim, self.res, self.real, self.real)

    
    @ti.kernel
    def compute_explicit_surface_tension(self, dt: float):

        for d in ti.static(range(0,self.dim)):
            self.dv_buffer.data[d].fill(0)



        # explicit part
        for i in self.simulator.pls_particle.x:
            if i < self.simulator.pls_particle.cur_num[None]:
                # 1. compute surface tension on particle
                phi=self.simulator.pls_particle.phi[i]
                grad_phi=self.simulator.pls_particle.grad_phi[i]
                hessian_phi=self.simulator.pls_particle.hessian_phi[i]
                n=grad_phi.normalized()
                
                delta=self.level_set.delta(phi)/self.simulator.particles_per_cell

                f_st=-self.sigma*grad_phi*(hessian_phi@(ti.Matrix.diag(self.dim,1)-n.outer_product(n))).trace()

                # 2. P2G
                pos = self.simulator.pls_particle.x[i]/self.simulator.dx
                base_face_id = int(pos - 0.5 * ti.Vector.unit(self.dim, 1))
                for offset in ti.static(ti.grouped(ti.ndrange(*((self.simulator.grid_intp.shape_min, self.simulator.grid_intp.shape_max),) * self.dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] <= self.mac_res[0][0] and 0 <= face_id[1] < self.mac_res[0][1]:
                        weight = self.simulator.grid_intp.shape_N(pos[0] - face_id[0]) * self.simulator.grid_intp.shape_N(pos[1] - face_id[1] - 0.5)
                        # dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
                        # p2g_weight_x[face_id] += weight
                        # delta = grad_m[i][0,:].dot(dpos)
                        self.dv_buffer.data[0][face_id] += (f_st[0] * dt) * weight
                        # psi_x_grid[face_id] += psi[i] * weight

                base_face_id = int(pos - 0.5 * ti.Vector.unit(self.dim, 0))
                for offset in ti.static(ti.grouped(ti.ndrange(*((self.simulator.grid_intp.shape_min, self.simulator.grid_intp.shape_max),) * self.dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] < self.mac_res[1][0] and 0 <= face_id[1] <= self.mac_res[1][1]:
                        weight = self.simulator.grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * self.simulator.grid_intp.shape_N(pos[1] - face_id[1])
                        # dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
                        # p2g_weight_y[face_id] += weight
                        # delta = grad_m[i][1,:].dot(dpos)
                        self.dv_buffer.data[1][face_id] += (f_st[1] * dt) * weight
                        # psi_y_grid[face_id] += psi[i] * weight

        # # d(f_st)/dt
        # for i in self.simulator.pls_particle.x:
        #     if i < self.simulator.pls_particle.cur_num[None]:

        #         # 1. compute surface tension derivative on particle
        #         x = self.simulator.pls_particle.x[i]
        #         # n=self.simulator.pls_particle.our_n[i]
        #         phi=self.simulator.pls_particle.phi[i]
        #         grad_phi=self.simulator.pls_particle.grad_phi[i]
        #         hessian_phi=self.simulator.pls_particle.hessian_phi[i]
        #         n=grad_phi.normalized()
                
        #         delta=self.level_set.delta(phi)/self.simulator.particles_per_cell
                
        #         u, grad_u, hessian_u = self.simulator.grid_intp.interp_u_MAC_grad_hessian(self.simulator.mac_grid_u.data[0], self.simulator.mac_grid_u.data[1], x, self.simulator.dx)

        #         hessian_u = self.simulator.grid_intp.interp_dT_MAC(self.simulator.mac_grid_hessian_u.data[0], self.simulator.mac_grid_hessian_u.data[1], x, self.simulator.dx)

        #         m=grad_phi
        #         grad_m=hessian_phi
        #         grad_m=(grad_m+grad_m)*0.5

        #         P=(ti.Matrix.diag(self.dim,1)-n.outer_product(n))

        #         grad_n=P@hessian_phi/grad_phi.norm()
        #         div_n=grad_n.trace()

        #         # d(div m)*n
        #         dfdt=-(grad_m@P@grad_u@P + grad_m@P@grad_u.transpose()@P).trace()*n
        #         dfdt+=-(mul_tv(transpose_t(hessian_u),m)@P).trace()*n ## TODO: this term is wrong
        #         # div m*d(n)
        #         dfdt+=-(grad_m@P).trace()*grad_u.transpose()@n

        #         # 2. P2G
        #         pos = self.simulator.pls_particle.x[i]/self.simulator.dx
        #         base_face_id = int(pos - 0.5 * ti.Vector.unit(self.dim, 1))
        #         for offset in ti.static(ti.grouped(ti.ndrange(*((self.simulator.grid_intp.shape_min, self.simulator.grid_intp.shape_max),) * self.dim))):
        #             face_id = base_face_id + offset
        #             if 0 <= face_id[0] <= self.mac_res[0][0] and 0 <= face_id[1] < self.mac_res[0][1]:
        #                 weight = self.simulator.grid_intp.shape_N(pos[0] - face_id[0]) * self.simulator.grid_intp.shape_N(pos[1] - face_id[1] - 0.5)
        #                 # dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
        #                 # p2g_weight_x[face_id] += weight
        #                 # delta = grad_m[i][0,:].dot(dpos)
        #                 self.dv_buffer.data[0][face_id] += (dfdt[0] * dt * dt * 0.5) * weight
        #                 # psi_x_grid[face_id] += psi[i] * weight

        #         base_face_id = int(pos - 0.5 * ti.Vector.unit(self.dim, 0))
        #         for offset in ti.static(ti.grouped(ti.ndrange(*((self.simulator.grid_intp.shape_min, self.simulator.grid_intp.shape_max),) * self.dim))):
        #             face_id = base_face_id + offset
        #             if 0 <= face_id[0] < self.mac_res[1][0] and 0 <= face_id[1] <= self.mac_res[1][1]:
        #                 weight = self.simulator.grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * self.simulator.grid_intp.shape_N(pos[1] - face_id[1])
        #                 # dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
        #                 # p2g_weight_y[face_id] += weight
        #                 # delta = grad_m[i][1,:].dot(dpos)
        #                 self.dv_buffer.data[1][face_id] += (dfdt[1] * dt * dt * 0.5) * weight
        #                 # psi_y_grid[face_id] += psi[i] * weight

            
        # add to velocity
        for d in ti.static(range(0,self.dim)):
            for I in ti.grouped(self.dv_buffer.data[d]):
                self.simulator.mac_grid_u.data[d][I]+=self.dv_buffer.data[d][I]


    def solve_surface_tension(self, dt):
        self.compute_explicit_surface_tension(dt)