import taichi as ti
import numpy as np

from mac_field import MacField
from tensor import *
from taichi_utils import *
from io_utils import *

from pls_particle import PlsParticle
from level_set import LevelSet, FastSweepingLevelSet, FastMarchingLevelSet
from intp import GridInterpolator

from pls_hyperparameters import *

import level_set_utils

FAST_MARCHING_METHOD = 2
FAST_SWEEPING_METHOD = 3

@ti.data_oriented
class ParticleLevelSetDynamics:
    def __init__(self, dim, res):
        self.dim=dim
        self.res=res
        
        self.tracer_res = [res_x + 1, res_y + 1]
        self.dx = 1. / (res[1] - 1) ## TODO: ?????
        print(res[1],self.dx)

        self.level_set=LevelSet(dim=dim,res=res,dx=self.dx,real=float)
        
        # Level-Set
        self.loop_order = FAST_MARCHING_METHOD
        if self.loop_order == FAST_SWEEPING_METHOD:
            self.level_set = FastSweepingLevelSet(self.dim, 
                                  self.res, 
                                  self.dx, 
                                  float)
        else:
            self.level_set = FastMarchingLevelSet(self.dim, 
                                  self.res, 
                                  self.dx, 
                                  float)

        # particle storage
        initial_particle_num = res[0] * res[1] * particles_per_cell
        self.particle_num = initial_particle_num * total_particles_num_ratio
        self.pls_particle = PlsParticle(self.dim, self.particle_num)

        self.grid_X=ti.Vector.field(dim, float, shape=res)
        self.grid_u = ti.Vector.field(dim, float, shape=res) # velocity for visualization
        self.mac_grid_u=MacField(dim, res, float, float)
        # self.mac_grid_grad_phi=MacField(dim, res, ti.math.vec2,float)
        self.mac_grid_grad_phi=MacField(dim, res, float,float)
        center_coords_func(self.grid_X, self.dx)

        self.grid_intp=GridInterpolator(dim=dim, intp_order=2)

        # CFL related
        self.max_speed = ti.field(float, shape=())


    @ti.kernel
    def init_particles(self):
        # sample particles
        self.pls_particle.cur_num[None] = 0
        for I in ti.grouped(self.grid_X):
            if ti.abs(self.level_set.phi[I]) < 8.0*self.dx:
                for offset in ti.static(ti.grouped(ti.ndrange(*((0, particles_per_cell_axis), ) * self.dim))):
                    num = ti.atomic_add(self.pls_particle.cur_num[None], 1)
                    self.pls_particle.x[num] = (I + (offset/particles_per_cell_axis) )* self.dx
                    self.pls_particle.phi[num] = (self.pls_particle.x[num] - [0.5, 0.75]).norm() - 0.15
                    self.pls_particle.grad_phi0[num] = (self.pls_particle.x[num] - [0.5, 0.75]).normalized()
                    self.pls_particle.grad_phi[num] = self.pls_particle.grad_phi0[num]
                    
                    self.pls_particle.trad_n[num] = self.pls_particle.grad_phi0[num]
                    self.pls_particle.our_n[num] = self.pls_particle.grad_phi0[num]
                    self.pls_particle.radius[num] = 0.1 * self.dx

        # G2P init
        for i in self.pls_particle.x:
            grad_phi, _, hessian_phi_x, hessian_phi_y = self.grid_intp.interp_u_MAC_grad_imp(self.mac_grid_grad_phi.data[0], self.mac_grid_grad_phi.data[1], self.pls_particle.x[i], self.dx)
            # TODO: check correctness
            self.pls_particle.hessian_phi0[i] =ti.Matrix.rows([hessian_phi_x, hessian_phi_y])
            self.pls_particle.hessian_phi[i]=self.pls_particle.hessian_phi0[i]


    @ti.kernel
    def calc_max_speed(self, ):
        self.max_speed[None] = 1.e-3 # avoid dividing by zero
        if ti.static(dim==2):
            for i, j in ti.ndrange(self.res[0], self.res[1]):
                u = 0.5 * (self.mac_grid_u.data[0][i, j] + self.mac_grid_u.data[0][i + 1, j])
                v = 0.5 * (self.mac_grid_u.data[1][i, j] + self.mac_grid_u.data[1][i, j + 1])
                speed = ti.sqrt(u ** 2 + v ** 2)
                ti.atomic_max(self.max_speed[None], speed)
        elif ti.static(dim==3):
            for i, j, k in ti.ndrange(self.res[0], self.res[1], self.res[2]):
                u = 0.5 * (self.mac_grid_u.data[0][i, j, k] + self.mac_grid_u.data[0][i+1, j, k])
                v = 0.5 * (self.mac_grid_u.data[1][i, j, k] + self.mac_grid_u.data[1][i, j+1, k])
                w = 0.5 * (self.mac_grid_u.data[2][i, j, k] + self.mac_grid_u.data[2][i, j, k+1])
                speed = ti.sqrt(u ** 2 + v ** 2 + w ** 2)
                ti.atomic_max(self.max_speed[None], speed)

    @ti.func
    def advect_midpoint(self, I, dst, src, grad_phi, grad_grad_phi, offset, dt):# TODO: level set position
        pos = (I + offset) * self.dx
        u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(self.mac_grid_u.data[0], self.mac_grid_u.data[1], pos, self.dx)
        midpos = pos - u1 * (0.5 * dt)
        u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(self.mac_grid_u.data[0], self.mac_grid_u.data[1], midpos, self.dx)
        p0 = pos - u2 * dt
        dst[I] = level_set_utils.sample(src, p0 / self.dx - offset)
        # dst[I] = utils.hermite_interp(src, grad_phi, grad_grad_phi, p0 / self.dx - offset)

    @ti.kernel
    def RK4_T_grad_forward(self, psi: ti.template(), T: ti.template(), grad: ti.template(),
                    u_x0: ti.template(), u_y0: ti.template(), dt: float, advect_psi: int):
        for i in psi:
            # if particles_active[i] == 1:
                # first
                u1, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi[i], self.dx)
                dTdt1 = T[i] @ grad_u_at_psi
                # prepare second
                T_one=ti.Matrix.diag(dim,1)-grad_u_at_psi*dt
                left=mul_tm(mul_t_imk_m_mj(grad.gt[i],T_one),T_one)
                right=mul_mt(T[i]*dt,hessian_u_at_psi)
                dgTdt1=minus_tt(minus_tt(left,right),grad.gt[i])
                gT1=add_tt(grad.gt[i],mul_ts(dgTdt1, 0.5))
                psi1 = psi[i] + 0.5 * dt * u1  # advance 0.5 steps
                T1=T[i] - 0.5 * dt * dTdt1

                # second
                u2, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi1, self.dx)
                dTdt2 = T1 @ grad_u_at_psi
                # prepare third
                T_one=ti.Matrix.diag(dim,1)-grad_u_at_psi*dt
                left=mul_tm(mul_t_imk_m_mj(gT1,T_one),T_one)
                right=mul_mt(T1*dt,hessian_u_at_psi)
                dgTdt2=minus_tt(minus_tt(left,right),grad.gt[i])
                gT2=add_tt(grad.gt[i],mul_ts(dgTdt2, 0.5))
                psi_x2 = psi[i] + 0.5 * dt * u2  # advance 0.5 again
                T2=T[i] - 0.5 * dt * dTdt2
                
                # third
                u3, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi_x2, self.dx)
                dTdt3 = T2 @ grad_u_at_psi
                
                # prepare fourth
                T_one=ti.Matrix.diag(dim,1)-grad_u_at_psi*dt
                left=mul_tm(mul_t_imk_m_mj(gT2,T_one),T_one)
                right=mul_mt(T2*dt,hessian_u_at_psi)
                dgTdt3=minus_tt(minus_tt(left,right),grad.gt[i])
                gT3=add_tt(grad.gt[i],mul_ts(dgTdt3, 1.0))
                psi_x3 = psi[i] + 1.0 * dt * u3
                T3 = T[i] - 1.0 * dt * dTdt3  # advance 1.0

                # fourth
                u4, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi_x3, self.dx)
                dTdt4 = T3 @ grad_u_at_psi

                T_one=ti.Matrix.diag(dim,1)-grad_u_at_psi*dt
                left=mul_tm(mul_t_imk_m_mj(gT3,T_one),T_one)
                right=mul_mt(T3*dt,hessian_u_at_psi)
                dgTdt4=minus_tt(minus_tt(left,right),grad.gt[i])
                gT4=add_tt(grad.gt[i],mul_ts(dgTdt4, 1.0))
                
                # final advance
                if advect_psi:
                    psi[i] = psi[i] + dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
                T[i] = T[i] - dt * 1. / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

                # dgT=add_tt(dgTdt1,mul_ts(dgTdt2,2))
                # dgT=add_tt(dgT,mul_ts(dgTdt3,2))
                # dgT=add_tt(dgT,dgTdt4)
                # dgT=mul_ts(dgT, 1. / 6)
                # grad.gt[i] = add_tt(grad.gt[i],dgT) # TODO: this is wrong now
    
    @ti.kernel
    def update_particles_dphi_hphi(self, dphi: ti.template(), dphi0: ti.template(), hphi:ti.template(), hphi0:ti.template(), 
                            T: ti.template(), grad: ti.template()):
        for i in dphi:
            dphi[i] = T[i].transpose() @ dphi0[i]
            hphi[i] = T[i].transpose() @ hphi0[i] @ T[i]# + mul_tv(transpose_t(grad.gt[i]),dphi0[i]) 


    @ti.kernel
    def update_particles_n(self, psi: ti.template(),trad_n: ti.template(),our_n: ti.template(),u_x0: ti.template(), u_y0: ti.template(), dt: float):
        for i in psi:
            u, grad_u, hessian_u = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi[i], self.dx)

            tn=trad_n[i]
            trad_n[i]=tn-grad_u.transpose()@tn*dt
            trad_n[i]=trad_n[i].normalized()

            on=our_n[i]
            our_n[i]=on-(ti.Matrix.diag(dim,1)-on.outer_product(on))@grad_u.transpose()@on*dt
            our_n[i]=our_n[i].normalized()

    @ti.kernel
    def update_particles_hessian_n(self, grad_phi: ti.template(),hessian_phi: ti.template(),hessian_n: ti.template(),n:ti.template()):

        for i in grad_phi:
            hessian_n[i]=grad_phi[i]*(hessian_phi[i]@(ti.Matrix.diag(dim,1)-n[i].outer_product(n[i]))).trace()

    @ti.kernel
    def advect_quantity(self, dt:ti.f32):
        for I in ti.grouped(self.level_set.phi):
            self.advect_midpoint(I, self.level_set.phi_temp, self.level_set.phi, self.level_set.grad_phi, self.level_set.grad_grad_phi, 0.5, dt)


##################
##################
##################

    def reinit_map(self):
        self.pls_particle.T_bc.fill(ti.Matrix.diag(dim,1))
        self.pls_particle.T_ab.fill(ti.Matrix.diag(dim,1))
        self.pls_particle.T_ac.fill(ti.Matrix.diag(dim,1))


    def advance_velocity(self,dt):
        
        # evolve grad m
        # RK4 for T_bc and x
        self.RK4_T_grad_forward(self.pls_particle.x, self.pls_particle.T_bc, self.pls_particle.grad, self.mac_grid_u.data[0], self.mac_grid_u.data[1], dt, 1)
        self.update_particles_dphi_hphi(self.pls_particle.grad_phi, self.pls_particle.grad_phi0, self.pls_particle.hessian_phi, self.pls_particle.hessian_phi0, self.pls_particle.T_bc, self.pls_particle.grad)
        self.update_particles_n(self.pls_particle.x,self.pls_particle.trad_n,self.pls_particle.our_n,self.mac_grid_u.data[0], self.mac_grid_u.data[1],dt)
        self.update_particles_hessian_n(self.pls_particle.grad_phi,self.pls_particle.hessian_phi,self.pls_particle.hessian_n,self.pls_particle.our_n)

        self.advect_quantity(dt)
        self.level_set.phi.copy_from(self.level_set.phi_temp)
        self.level_set.build_from_particles(self.pls_particle.x, self.pls_particle.phi, self.pls_particle.radius, self.pls_particle.cur_num)

        
    
    def reinit_particle(self):
        # TODO:
        pass