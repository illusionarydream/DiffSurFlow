import taichi as ti
import numpy as np

from mac_field import MacField
from tensor import *
from taichi_utils import *
from mgpcg import *
from io_utils import *

from pfm_particle import PfmParticle
from pfm_grid import PfmGrid
from intp import GridInterpolator

from hyperparameters import *

@ti.data_oriented
class PfmDynamics:
    def __init__(self, dim, res):
        self.dim=dim
        self.res=res
        self.pfm_grid=PfmGrid(dim=dim,res=res)
        self.dx=self.pfm_grid.dx

        center_coords_func(self.pfm_grid.X, self.dx)
        horizontal_coords_func(self.pfm_grid.mac_X.data[0], self.dx)
        vertical_coords_func(self.pfm_grid.mac_X.data[1], self.dx)

        # particle storage
        initial_particle_num = res[0] * res[1] * particles_per_cell
        self.particle_num = initial_particle_num * total_particles_num_ratio

        # paticles in each cell
        self.cell_max_particle_num = int(cell_max_particle_num_ratio * particles_per_cell) # the max number of particles in each cell
        self.cell_particle_num = ti.field(int, shape=res)
        self.cell_particles_id = ti.field(int, shape=(res[0], res[1], self.cell_max_particle_num))

        self.pfm_particle=PfmParticle(dim,self.particle_num)

        self.grid_intp=GridInterpolator(dim=dim, intp_order=2)
        # use_grad_T_add_E=True

        # uniform distribute particles
        # self.particles_per_cell_axis = int(ti.sqrt(particles_per_cell))
        self.dist_between_neighbor = self.dx / particles_per_cell_axis

        # solver
        boundary_types = ti.Matrix([[2, 2], [2, 2]], ti.i32)  # boundaries: 1 means Dirichlet, 2 means Neumann
        if dim==2:
            self.solver=MGPCG_2(boundary_types=boundary_types, N=[res[0], res[1]], base_level=3)
        elif dim==3:
            self.solver=MGPCG_3(boundary_types=boundary_types, N=[res[0], res[1], res_z], base_level=3)


        # velocity storage
        self.grid_u = ti.Vector.field(dim, float, shape=res) # velocity for visualization
        self.grid_w = ti.field(float, shape=res) # vorticity for visualization


        # CFL related
        self.max_speed = ti.field(float, shape=())


        # smoke
        self.init_smoke = ti.Vector.field(3, float, shape=res)
        self.smoke = ti.Vector.field(3, float, shape=res)
        self.tmp_smoke = ti.Vector.field(3, float, shape=res)
        self.err_smoke = ti.Vector.field(3, float, shape=res)
    
    @ti.kernel
    def init_particles_pos_uniform(self, particles_pos: ti.template(), X: ti.template(),
                        res_x: int, particles_per_cell: int, dx: float, particles_per_cell_axis: int, dist_between_neighbor: float):
        particles_x_num = particles_per_cell_axis * res_x

        for i in particles_pos:
            id_x = i % particles_x_num
            id_y = i // particles_x_num
            particles_pos[i] = (ti.Vector([id_x, id_y]) + 0.5) * dist_between_neighbor
                
    @ti.kernel
    def init_particles_imp(self, particles_imp: ti.template(), particles_init_imp: ti.template(), particles_pos: ti.template(), # type: ignore
                        u_x: ti.template(), u_y: ti.template(), dx: float):
        
        for i in particles_imp:
            particles_imp[i], new_C = self.grid_intp.interp_u_MAC_grad(u_x, u_y, particles_pos[i], dx)
            particles_init_imp[i] = particles_imp[i]

    @ti.kernel
    def init_particles_imp_grad_m(self, particles_imp: ti.template(), particles_pos: ti.template(),
                                    u_x: ti.template(), u_y: ti.template(),
                                    C: ti.template(), dx: float):
        for i in particles_imp:
            particles_imp[i], new_C = self.grid_intp.interp_u_MAC_grad(u_x, u_y, particles_pos[i], dx) # value, gradient
            C[i] = new_C


    @ti.kernel
    def calc_max_speed(self, ):
        self.max_speed[None] = 1.e-3 # avoid dividing by zero
        if ti.static(dim==2):
            for i, j in ti.ndrange(self.res[0], self.res[1]):
                u = 0.5 * (self.pfm_grid.mac_u.data[0][i, j] + self.pfm_grid.mac_u.data[0][i + 1, j])
                v = 0.5 * (self.pfm_grid.mac_u.data[1][i, j] + self.pfm_grid.mac_u.data[1][i, j + 1])
                speed = ti.sqrt(u ** 2 + v ** 2)
                ti.atomic_max(self.max_speed[None], speed)
        elif ti.static(dim==3):
            for i, j, k in ti.ndrange(self.res[0], self.res[1], self.res[2]):
                u = 0.5 * (self.pfm_grid.mac_u.data[0][i, j, k] + self.pfm_grid.mac_u.data[0][i+1, j, k])
                v = 0.5 * (self.pfm_grid.mac_u.data[1][i, j, k] + self.pfm_grid.mac_u.data[1][i, j+1, k])
                w = 0.5 * (self.pfm_grid.mac_u.data[2][i, j, k] + self.pfm_grid.mac_u.data[2][i, j, k+1])
                speed = ti.sqrt(u ** 2 + v ** 2 + w ** 2)
                ti.atomic_max(self.max_speed[None], speed)

    @ti.kernel
    def reset_to_identity_grid(self, ):
        # reset the grid psi and T to identity. (dim, res)
        for I in ti.grouped(self.pfm_grid.mac_psi.data[0]):
            self.pfm_grid.mac_psi.data[0][I]=self.pfm_grid.mac_X.data[0][I]
        for I in ti.grouped(self.pfm_grid.mac_psi.data[1]):
            self.pfm_grid.mac_psi.data[1][I]=self.pfm_grid.mac_X.data[1][I]
        
        for I in ti.grouped(self.pfm_grid.mac_T.data[0]):
            self.pfm_grid.mac_T.data[0][I]=ti.Vector.unit(dim, 0)
        for I in ti.grouped(self.pfm_grid.mac_T.data[1]):
            self.pfm_grid.mac_T.data[1][I]=ti.Vector.unit(dim, 1)

    @ti.kernel
    def reset_to_identity(self, psi:ti.template(), T:ti.template()): # type: ignore
        # reset the particles psi and T to identity. (particle_idx)
        for i in psi: 
            psi[i] = self.pfm_particle.x[i]
            T[i] = ti.Matrix.diag(dim,1)


    @ti.kernel
    def RK4_grid(self, psi_x: ti.template(), T_x: ti.template(), # type: ignore
                u_x0: ti.template(), u_y0: ti.template(), dt: float, dx: float):
        # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
        neg_dt = -1 * dt  # travel back in time
        for i, j in psi_x:
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x[i, j], dx)
            dT_x_dt1 = grad_u_at_psi @ T_x[i, j]  # time derivative of T
            # prepare second
            psi_x1 = psi_x[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x[i, j] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, dx)
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x[i, j] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x[i, j] + 1.0 * neg_dt * u3
            T_x3 = T_x[i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T
            # final advance
            psi_x[i, j] = psi_x[i, j] + neg_dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x[i, j] = T_x[i, j] + neg_dt * 1. / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

    @ti.kernel
    def RK4_T_forward(self, psi: ti.template(), T: ti.template(),
                    u_x0: ti.template(), u_y0: ti.template(), dt: float, dx: float, advect_psi: int):
        # advance the particles psi and T using RK4 method.
        for i in psi:
            # if particles_active[i] == 1:
                # first
                u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi[i], dx)
                dTdt1 = T[i] @ grad_u_at_psi
                # prepare second
                psi1 = psi[i] + 0.5 * dt * u1  # advance 0.5 steps
                T1=T[i] - 0.5 * dt * dTdt1
                # second
                u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi1, dx)
                dTdt2 = T1 @ grad_u_at_psi
                # prepare third
                psi_x2 = psi[i] + 0.5 * dt * u2  # advance 0.5 again
                T2=T[i] - 0.5 * dt * dTdt2
                # third
                u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
                dTdt3 = T2 @ grad_u_at_psi
                # prepare fourth
                psi_x3 = psi[i] + 1.0 * dt * u3
                T3 = T[i] - 1.0 * dt * dTdt3  # advance 1.0
                # fourth
                u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
                dTdt4 = T3 @ grad_u_at_psi
                # final advance
                if advect_psi:
                    psi[i] = psi[i] + dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
                T[i] = T[i] - dt * 1. / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def update_grid_grad_u(self, grad_u_x:ti.template(),grad_u_y:ti.template(),
                            u_x0: ti.template(), u_y0: ti.template(), dx: float):
        for i,j in grad_u_x:
            x=ti.Vector([i, j + 0.5]) * dx # same position as u_x
            u, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, x, dx)
            grad_u_x[i,j] = grad_u
        
        for i,j in grad_u_y:
            x=ti.Vector([i + 0.5, j]) * dx # same position as u_y
            u, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, x, dx)
            grad_u_y[i,j] = grad_u

    @ti.kernel
    def P2G_T(self, T: ti.template(), x: ti.template(), T_x: ti.template(), T_y: ti.template(),
            p2g_weight_x: ti.template(), p2g_weight_y: ti.template(), dx: float):
        
        # transfer the particles' T to the grid MAC_T.
        
        T_x.fill(0.0)
        T_y.fill(0.0)
        p2g_weight_x.fill(0.0)
        p2g_weight_y.fill(0.0)

        for i in T:
            pos = x[i] / dx
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1))
            for offset in ti.static(ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))):
                face_id = base_face_id + offset
                if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y:
                    weight = self.grid_intp.shape_N(pos[0] - face_id[0]) * self.grid_intp.shape_N(pos[1] - face_id[1] - 0.5)
                    dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
                    p2g_weight_x[face_id] += weight
                    T_x[face_id] += (T[i]) * weight


            # vertical impulse
            # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1)) + ti.Vector.unit(dim, 1)
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0))
            for offset in ti.static(ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y:
                    weight = self.grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * self.grid_intp.shape_N(pos[1] - face_id[1])
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
                    p2g_weight_y[face_id] += weight
                    T_y[face_id] += (T[i]) * weight

        min_weight_x[None]=1e6
        max_weight_x[None]=0
        for I in ti.grouped(p2g_weight_x):
            if p2g_weight_x[I] > 0:
                scale = 1. / p2g_weight_x[I]
                T_x[I] *= scale

        min_weight_y[None]=1e6
        max_weight_y[None]=0
        for I in ti.grouped(p2g_weight_y):
            if p2g_weight_y[I] > 0:
                scale = 1. / p2g_weight_y[I]
                T_y[I] *= scale

    @ti.kernel
    def G2P_grad_T(self, grad: ti.template(), x: ti.template(), T_x: ti.template(), T_y: ti.template(), dx: float):
        for i in grad.gt:
            grad.gt[i]=self.grid_intp.interp_T_MAC_grad(T_x,T_y,x[i],dx)
        

    # TODO: RK4 for x, gradT and T!!
    @ti.kernel
    def RK4_T_grad_forward(self, psi: ti.template(), T: ti.template(), grad: ti.template(),
                    u_x0: ti.template(), u_y0: ti.template(), grad_u_x0: ti.template(), grad_u_y0: ti.template(), dt: float, dx: float, advect_psi: int):
        # The psi actually is the particle position. x^{t} -> x^{t+1}, x^{t} -> psi^{t+1 to t}
        for i in psi:
            # if particles_active[i] == 1:
                # first
                u1, grad_u_at_psi1, hessian_u_at_psi1 = self.grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi[i], dx)
                dTdt1 = T[i] @ grad_u_at_psi1
                # prepare second
                A=mul_t_imk_m_mj(grad.gt[i],grad_u_at_psi1)
                B=mul_tm(grad.gt[i],grad_u_at_psi1)
                C=mul_mt(T[i],hessian_u_at_psi1)
                dgTdt1=add_tt(C,add_tt(A,B))

                # E1=mul_tm(mul_t_imk_m_mj(grad.gt[i],grad_u_at_psi1),grad_u_at_psi1)
                # dgTdtdt1 = E1

                gT1 = add_tt(grad.gt[i], mul_ts(dgTdt1, -0.5*dt))
                psi1 = psi[i] + 0.5 * dt * u1  # advance 0.5 steps
                T1=T[i] - 0.5 * dt * dTdt1

                # second
                u2, grad_u_at_psi2, hessian_u_at_psi2 = self.grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi1, dx)
                dTdt2 = T1 @ grad_u_at_psi2
                # prepare third
                A=mul_t_imk_m_mj(gT1,grad_u_at_psi2)
                B=mul_tm(gT1,grad_u_at_psi2)
                C=mul_mt(T1,hessian_u_at_psi2)
                dgTdt2=add_tt(C,add_tt(A,B))
                # dgTdt2=add_tt(dgTdt2, mul_ts(dgTdtdt1, -0.5*dt))
                
                # E2=mul_tm(mul_t_imk_m_mj(gT1,grad_u_at_psi2),grad_u_at_psi2)
                # dgTdtdt2 = E2
                
                gT2 = add_tt(grad.gt[i], mul_ts(dgTdt2, -0.5*dt))
                psi_x2 = psi[i] + 0.5 * dt * u2  # advance 0.5 again
                T2=T[i] - 0.5 * dt * dTdt2

                # third
                u3, grad_u_at_psi3, hessian_u_at_psi3 = self.grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi_x2, dx)
                dTdt3 = T2 @ grad_u_at_psi3
                
                # prepare fourth
                A=mul_t_imk_m_mj(gT2,grad_u_at_psi3)
                B=mul_tm(gT2,grad_u_at_psi3)
                C=mul_mt(T2,hessian_u_at_psi3)
                dgTdt3=add_tt(C,add_tt(A,B))
                # dgTdt3=add_tt(dgTdt3, mul_ts(dgTdtdt2, -0.5*dt))

                # E3=mul_tm(mul_t_imk_m_mj(gT2,grad_u_at_psi3),grad_u_at_psi3)
                # dgTdtdt3 = E3

                gT3 = add_tt(grad.gt[i], mul_ts(dgTdt3, -1.0*dt))
                psi_x3 = psi[i] + 1.0 * dt * u3
                T3 = T[i] - 1.0 * dt * dTdt3  # advance 1.0

                # fourth
                u4, grad_u_at_psi4, hessian_u_at_psi4 = self.grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi_x3, dx)
                dTdt4 = T3 @ grad_u_at_psi4

                A=mul_t_imk_m_mj(gT3,grad_u_at_psi4)
                B=mul_tm(gT3,grad_u_at_psi4)
                C=mul_mt(T3,hessian_u_at_psi4)
                dgTdt4=add_tt(C,add_tt(A,B))
                # dgTdt4=add_tt(dgTdt4, mul_ts(dgTdtdt3, -1.0*dt))

                # E4=mul_tm(mul_t_imk_m_mj(gT3,grad_u_at_psi4),grad_u_at_psi4)
                # dgTdtdt4 = E4
                # dgTdtdt = mul_ts(dgTdtdt, -1.0 * dt)
                # # dgTdt4=add_tt(dgTdt4,dgTdtdt)
                
                # final advance
                if advect_psi:
                    psi[i] = psi[i] + dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
                
                # grad_u=(grad_u_at_psi1+grad_u_at_psi2*2+grad_u_at_psi3*2+grad_u_at_psi4)/6.0
                # hessian_u=add_tt(hessian_u_at_psi1,mul_ts(hessian_u_at_psi2, 2))
                # hessian_u=add_tt(hessian_u,mul_ts(hessian_u_at_psi3, 2))
                # hessian_u=add_tt(hessian_u,hessian_u_at_psi4)
                # hessian_u=mul_ts(hessian_u,1. / 6)
                # old_T=T[i]

                T[i] = T[i] - dt * 1. / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)


                grad_T = grad.gt[i]

                # rk4
                dgTdt = add_tt(dgTdt1,mul_ts(dgTdt2, 2))
                dgTdt = add_tt(dgTdt,mul_ts(dgTdt3, 2))
                dgTdt = add_tt(dgTdt,dgTdt4)
                dgTdt = mul_ts(dgTdt, - dt * 1. / 6)
                grad.gt[i] = add_tt(grad.gt[i], dgTdt)

                # # add E
                # if ti.static(use_grad_T_add_E):
                #     Edt = add_tt(E1,mul_ts(E2, 2))
                #     Edt = add_tt(Edt,mul_ts(E3, 2))
                #     Edt = add_tt(Edt,E4)
                #     Edt = mul_ts(Edt, + dt * dt * 1. / 12)
                #     grad.gt[i] = add_tt(grad.gt[i], Edt)

                # rk4 for grad_u and hessian_u, less accuracy
                # A=mul_t_imk_m_mj(grad_T,grad_u_at_psi1)
                # B=mul_tm(grad_T,grad_u_at_psi1)
                # C=mul_mt(old_T,hessian_u_at_psi1)
                # dgT=add_tt(C,add_tt(A,B))
                # dgT=mul_ts(dgT, - dt)
                # grad.gt[i] = add_tt(grad_T,dgT)


    # u_x0, u_y0 are the initial time quantities
    # u_x1, u_y1 are the current time quantities (to be modified)
    @ti.kernel
    def advect_u(self, u_x0: ti.template(), u_y0: ti.template(),
                u_x1: ti.template(), u_y1: ti.template(),
                T_x: ti.template(), T_y: ti.template(),
                psi_x: ti.template(), psi_y: ti.template(), dx: float):
        # the u_xy1 actually is m^{mid}
        # this velocity will be taken to solve Poisson equation to force the velocity to be divergence-free
        # horizontal velocity
        for i, j in u_x1:
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x[i, j], dx)
            u_x1[i, j] = T_x[i, j].dot(u_at_psi)
        # vertical velocity
        for i, j in u_y1:
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_y[i, j], dx)
            u_y1[i, j] = T_y[i, j].dot(u_at_psi)    

    @ti.kernel
    def update_particles_grad_m(self, grad_m: ti.template(), grad_m0: ti.template(), T: ti.template(), m0: ti.template(), grad: ti.template()):
        if ti.static(use_grad_T):
            for i in grad_m:
                grad_m[i] = T[i].transpose() @ (grad_m0[i] @ T[i]) + mul_tv(transpose_t(grad.gt[i]),m0[i])
        else:
            for i in grad_m:
                grad_m[i] = T[i].transpose() @ (grad_m0[i] @ T[i])
            
    @ti.kernel
    def update_T(self, T_ac: ti.template(),T_ab: ti.template(),T_bc: ti.template(),):
        for i in T_ac:
            T_ac[i]=T_ab[i]@T_bc[i]

    @ti.kernel
    def update_particles_imp(self, m: ti.template(), m0: ti.template(),
                            T: ti.template()):
        for i in m:
            m[i] = T[i].transpose() @ m0[i]

    @ti.kernel
    def backup_particles_pos(self, particles_pos: ti.template(), particles_pos_backup: ti.template()):
        for i in particles_pos:
            particles_pos_backup[i] = particles_pos[i]


    # * MAIN FUNCTION: P2G
    @ti.kernel
    def P2G(self, m: ti.template(), grad_m: ti.template(), x: ti.template(), u_x: ti.template(), u_y: ti.template(),
            psi: ti.template(), psi_x_grid: ti.template(), psi_y_grid: ti.template(),
            p2g_weight_x: ti.template(), p2g_weight_y: ti.template(), dx: float):
        """
        m, grad_m: particle impulse and gradient. mp, grad mp.
        x: particle position. xp.
        u_x, u_y: grid velocity (on MAC surface). ui.
        psi: backward mapping of particle position.
        psi_x_grid, psi_y_grid: backward mapping of grid position.
        p2g_weight_x, p2g_weight_y: weight for each grid point.


        Main Process: 
        1. mp, grad mp -> ui (actually mi).
        2. psi_p -> psi_g.
        """

        u_x.fill(0.0)
        u_y.fill(0.0)
        # imp_x.fill(0.0)
        # imp_y.fill(0.0)
        psi_x_grid.fill(0.0)
        psi_y_grid.fill(0.0)
        p2g_weight_x.fill(0.0)
        p2g_weight_y.fill(0.0)

        for i in m:
            # if particles_active[i] == 1:
                # horizontal impulse
                pos = x[i] / dx
                # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0)) + ti.Vector.unit(dim, 0)
                base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1))
                for offset in ti.static(ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y:
                        weight = self.grid_intp.shape_N(pos[0] - face_id[0]) * self.grid_intp.shape_N(pos[1] - face_id[1] - 0.5)
                        dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
                        p2g_weight_x[face_id] += weight
                        delta = grad_m[i][0,:].dot(dpos)
                        # print(m[i][0], weight, delta)
                        if use_APIC:
                            u_x[face_id] += (m[i][0] + delta) * weight
                        else:
                            u_x[face_id] += (m[i][0]) * weight

                        psi_x_grid[face_id] += psi[i] * weight

                # vertical impulse
                # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1)) + ti.Vector.unit(dim, 1)
                base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0))
                for offset in ti.static(ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y:
                        weight = self.grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * self.grid_intp.shape_N(pos[1] - face_id[1])
                        dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
                        p2g_weight_y[face_id] += weight
                        delta = grad_m[i][1,:].dot(dpos)
                        if use_APIC:
                            u_y[face_id] += (m[i][1] + delta) * weight
                        else:
                            u_y[face_id] += (m[i][1]) * weight

                        psi_y_grid[face_id] += psi[i] * weight

        for I in ti.grouped(p2g_weight_x):
            if p2g_weight_x[I] > 0:
                scale = 1. / p2g_weight_x[I]
                u_x[I] *= scale
                psi_x_grid[I] *= scale
                # imp_x[I] = u_x[I]

        for I in ti.grouped(p2g_weight_y):
            if p2g_weight_y[I] > 0:
                scale = 1. / p2g_weight_y[I]
                u_y[I] *= scale
                psi_y_grid[I] *= scale
                # imp_y[I] = u_y[I]
    
##################
##################
##################

    # * MAIN FUNCTION: Reinitalization of the short map
    def reinit_short_map(self):
        """
        Main Process:
        1. Initialize the particle impulse gradient: ui(mi) -> grad mp.
        2. Reset T_bc and T_ac.
        """
        # pfm eq19: u -> grad_m
        self.init_particles_imp_grad_m(self.pfm_particle.m_b, self.pfm_particle.x, self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1], self.pfm_particle.grad_m_b, self.dx)

        # reinit gradT
        self.pfm_particle.grad.fill(0)
        # T_bc=I
        self.pfm_particle.T_bc.fill(ti.Matrix.diag(dim,1))
        # T_ac=T_ab*bc
        copy_to(self.pfm_particle.T_ac, self.pfm_particle.T_ab)

    # * MAIN FUNCTION: Reinitalization of the long map
    def reinit_long_map(self):
        """
        Main Process:
        1. Redistribute the particles(reset the psi). # ! May lead to the gradient blow-up.
        2. Initialize the particle impulse: ui(mi) -> mi.
        3. Reset T_ab and T_ac.
        """
        self.init_particles_pos_uniform(self.pfm_particle.x, self.pfm_grid.X, self.res[0], particles_per_cell, self.dx, particles_per_cell_axis, self.dist_between_neighbor)
        
        self.backup_particles_pos(self.pfm_particle.x, self.pfm_particle.x_tmp)
        self.init_particles_imp(self.pfm_particle.m, self.pfm_particle.m_a, self.pfm_particle.x, self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1], self.dx)
        self.reset_to_identity(self.pfm_particle.psi, self.pfm_particle.T_ac)
        self.pfm_particle.T_ab.fill(ti.Matrix.diag(dim,1))

    # * MAIN FUNCTION: Advection -> P2G -> Poisson -> G2P
    def advance_velocity(self,dt):
        """
        Step1: Advection
        1. Advect the particle position, deformation gradient and deformation Hessian: x, Tp, grad Tp.
        2. Compute the particle impulse and impulse gradient: mp, grad mp.
        =>
        Step2: P2G
        =>
        Step3: Poisson Solver
        """
        if use_midpoint_vel:
            self.reset_to_identity_grid()
            self.RK4_grid(self.pfm_grid.mac_psi.data[0], self.pfm_grid.mac_T.data[0], self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1], 0.5 * dt, self.dx)
            self.RK4_grid(self.pfm_grid.mac_psi.data[1], self.pfm_grid.mac_T.data[1], self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1], 0.5 * dt, self.dx)
            copy_to(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u_tmp.data[0])
            copy_to(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_u_tmp.data[1])
            self.advect_u(self.pfm_grid.mac_u_tmp.data[0], self.pfm_grid.mac_u_tmp.data[1], self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_T.data[0], self.pfm_grid.mac_T.data[1], self.pfm_grid.mac_psi.data[0], self.pfm_grid.mac_psi.data[1], self.dx)
            self.solver.Poisson(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1])
        

        # advect x,m,T,gradT
        self.update_grid_grad_u(self.pfm_grid.mac_grad_u.data[0],self.pfm_grid.mac_grad_u.data[1],self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1], self.dx) # update grad u on grid
        self.RK4_T_grad_forward(self.pfm_particle.x, self.pfm_particle.T_bc, self.pfm_particle.grad, self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1],self.pfm_grid.mac_grad_u.data[0], self.pfm_grid.mac_grad_u.data[1], dt, self.dx,1)

        # update grad m=Tm0T
        self.update_particles_grad_m(self.pfm_particle.grad_m, self.pfm_particle.grad_m_b, self.pfm_particle.T_bc, self.pfm_particle.m_b, self.pfm_particle.grad)

        # T_ac=T_ab@T_bc
        self.update_T(self.pfm_particle.T_ac, self.pfm_particle.T_ab, self.pfm_particle.T_bc)
        # m=T^T@m0
        self.update_particles_imp(self.pfm_particle.m, self.pfm_particle.m_a, self.pfm_particle.T_ac)


        self.P2G(self.pfm_particle.m, self.pfm_particle.grad_m, self.pfm_particle.x, self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1], self.pfm_particle.psi, self.pfm_grid.mac_psi.data[0], self.pfm_grid.mac_psi.data[1], self.pfm_grid.mac_p2g_weight.data[0], self.pfm_grid.mac_p2g_weight.data[1],self.dx)
        self.solver.Poisson(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_u.data[1])
