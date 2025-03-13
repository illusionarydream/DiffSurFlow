import taichi as ti
import numpy as np

from mac_field import MacField
from tensor import *
from taichi_utils import *
from io_utils import *

from pls_particle import PlsParticle
from level_set import LevelSet, FastSweepingLevelSet, FastMarchingLevelSet
from intp import GridInterpolator

import pls_hyperparameters as param

import level_set_utils

from mgpcg import *
from mgpcg_poisson_solver import *
from pressure_project import PressureProjectStrategy
from volume_control import PressureProjectWithVolumeControlStrategy
from surface_tension import SurfaceTension
from explicit_surface_tension import ExplicitSurfaceTension
from area_surface_tension import AreaSurfaceTension
from particle_surface_tension import ParticleSurfaceTension

# from tracer import Tracer

FAST_MARCHING_METHOD = 2
FAST_SWEEPING_METHOD = 3

@ti.data_oriented
class ParticleLevelSetDynamics:
    def __init__(self, dim, res):
        self.dim=dim
        self.res=res
        self.mac_res=[[res[_]+(d==_) for _ in range(self.dim)] for d in range(self.dim)] # res for mac grid
        self.real = float
        
        self.dx = 1. / res[1]
        self.level_set=LevelSet(dim=dim,res=res,dx=self.dx,real=self.real)
        
        # Level-Set
        self.loop_order = FAST_MARCHING_METHOD
        if self.loop_order == FAST_SWEEPING_METHOD:
            self.level_set = FastSweepingLevelSet(self.dim, 
                                  self.res, 
                                  self.dx, 
                                  self.real)
        else:
            self.level_set = FastMarchingLevelSet(self.dim, 
                                  self.res, 
                                  self.dx, 
                                  self.real)

        # particle storage
        self.particles_per_cell=param.particles_per_cell
        initial_particle_num = res[0] * res[1] * param.particles_per_cell
        self.particle_num = initial_particle_num * param.total_particles_num_ratio
        self.pls_particle = PlsParticle(self.dim, self.particle_num)

        self.grid_X=ti.Vector.field(dim, self.real, shape=res)
        self.grid_u = ti.Vector.field(dim, self.real, shape=res) # velocity for visualization
        self.mac_grid_u=MacField(dim, res, self.real, self.real)
        self.mac_grid_u_backup=MacField(dim, res, self.real, self.real)
        self.mac_grid_hessian_u=MacField(dim, res, ti.math.mat2, self.real)
        
        # self.test_grid_dethu=ti.Vector.field(dim, self.real, shape=res)
        # self.test_grid_trhu=ti.Vector.field(dim, self.real, shape=res)

        # self.mac_grid_grad_phi=MacField(dim, res, ti.math.vec2,self.real)
        self.mac_grid_grad_phi=MacField(dim, res, self.real,self.real) # for init

        self.grid_dfst_our=ti.Vector.field(dim, self.real, shape=res)
        self.grid_dfst_implicit=ti.Vector.field(dim, self.real, shape=res)

        # self.mac_grid_phi=MacField(dim, res, self.real, self.real)
        # self.mac_grid_dphi=MacField(dim, res, ti.math.vec2, self.real)
        # self.mac_p2g_weight=MacField(dim, res, self.real, self.real)

        center_coords_func(self.grid_X, self.dx)

        # for transfer
        self.p2g_weight = ti.field(self.real, shape=res)
        self.phi_valid = ti.field(int, shape=res)

        self.grid_intp=GridInterpolator(dim=dim, intp_order=2)

        # CFL related
        self.max_speed = ti.field(self.real, shape=())

        ##########
        ## Dynamics
        # surface tension
        boundary_types = ti.Matrix([[2, 2], [2, 2]], ti.i32)  # boundaries: 1 means Dirichlet, 2 means Neumann
        self.n_mg_levels = 4
        self.pre_and_post_smoothing = 2
        self.bottom_smoothing = 10
        self.iterations = 500
        self.verbose = False
        self.solver = MGPCGPoissonSolver(self.dim, 
                                         self.res, 
                                         self.n_mg_levels,
                                         self.pre_and_post_smoothing,
                                         self.bottom_smoothing,
                                         self.real)
        self.mac_solver = [MGPCGPoissonSolver(self.dim, 
                                         res, 
                                         self.n_mg_levels,
                                         self.pre_and_post_smoothing,
                                         self.bottom_smoothing,
                                         self.real) for res in self.mac_res]
        # capillary surface tension [Zheng et al. 2006]
        self.surface_tension = SurfaceTension(simulator = self, sigma=param.sigma)
        self.explicit_surface_tension = ExplicitSurfaceTension(simulator = self, sigma=param.sigma)
        self.area_surface_tension = AreaSurfaceTension(simulator = self, sigma=param.sigma)
        self.particle_surface_tension = ParticleSurfaceTension(simulator = self, sigma=param.sigma)

        
        self.p0 = 1e-3 # the standard atmospheric pressure
        self.rho = 1000.0 # density
        self.gravity = [0, -9.8] # body force
        self.total_t = 0.0 # total simulation time
        
        # incompressibility
        self.ghost_fluid_method = False # Gibou et al. [GFCK02]
        self.strategy = PressureProjectStrategy(self.dim,
                                                self.mac_grid_u,
                                                self.ghost_fluid_method, 
                                                self.level_set.phi, 
                                                self.p0)
        self.volume_control_stragtegy = PressureProjectWithVolumeControlStrategy(self.dim,
                                                                                 self.mac_grid_u,
                                                                                 self.ghost_fluid_method, 
                                                                                 self.level_set.phi, 
                                                                                 self.p0,
                                                                                 self.level_set) # [Losasso et al. 2008]
        # cell_type
        self.cell_type = ti.field(dtype=ti.i32, shape=self.res)
        self.pressure = ti.field(dtype=self.real, shape=self.res)
        
        # extrap utils
        self.valid = [ti.field(dtype=ti.i32) for _ in range(self.dim)]
        self.valid_temp = [ti.field(dtype=ti.i32) for _ in range(self.dim)]
        indices = ti.ijk if self.dim == 3 else ti.ij    
        for d in range(self.dim):
            ti.root.dense(indices, [res[_] + (d == _) for _ in range(self.dim)]).place(self.valid[d], self.valid_temp[d])

        # ## Tracer
        # self.tracer=Tracer(res,dim,real) # set tracer
        # x=np.linspace(0,1,res[0]+1)     
        # y=np.linspace(0,1,res[1]+1)        
        # xx,yy=np.meshgrid(x,y)
        # verts=np.concatenate((xx.reshape((-1,1)),yy.reshape((-1,1))),axis=1)
        # self.tracer.reset(verts)


    @ti.kernel
    def init_leveque_particles(self):
        # sample particles
        self.pls_particle.cur_num[None] = 0
        for I in ti.grouped(self.grid_X):
            if ti.abs(self.level_set.phi[I]) < 8.0*self.dx:
                for offset in ti.static(ti.grouped(ti.ndrange(*((0, param.particles_per_cell_axis), ) * self.dim))):
                    num = ti.atomic_add(self.pls_particle.cur_num[None], 1)
                    self.pls_particle.x[num] = (I + (offset/param.particles_per_cell_axis) )* self.dx
                    self.pls_particle.phi[num] = (self.pls_particle.x[num] - [0.5, 0.75]).norm() - 0.15
                    self.pls_particle.grad_phi0[num] = (self.pls_particle.x[num] - [0.5, 0.75]).normalized()
                    self.pls_particle.grad_phi[num] = self.pls_particle.grad_phi0[num]
                    
                    self.pls_particle.trad_n[num] = self.pls_particle.grad_phi0[num]
                    self.pls_particle.our_n[num] = self.pls_particle.grad_phi0[num]
                    self.pls_particle.radius[num] = 0.1 * self.dx

        # G2P init
        for i in self.pls_particle.x:
            grad_phi, hessian_phi = self.grid_intp.interp_u_MAC_grad(self.mac_grid_grad_phi.data[0], self.mac_grid_grad_phi.data[1], self.pls_particle.x[i], self.dx)
            self.pls_particle.hessian_phi0[i]=hessian_phi
            self.pls_particle.hessian_phi[i]=hessian_phi

    @ti.kernel
    def init_particles(self):
        # sample particles
        self.pls_particle.cur_num[None] = 0
        for I in ti.grouped(self.grid_X):
            if ti.abs(self.level_set.phi[I]) < 8.0*self.dx:
                for offset in ti.static(ti.grouped(ti.ndrange(*((0, param.particles_per_cell_axis), ) * self.dim))):
                    num = ti.atomic_add(self.pls_particle.cur_num[None], 1)
                    self.pls_particle.x[num] = (I + (offset/param.particles_per_cell_axis) )* self.dx
                    self.pls_particle.phi[num] = level_set_utils.sample(self.level_set.phi, self.pls_particle.x[num] / self.dx - 0.5)

                    grad_phi, hessian_phi = self.grid_intp.interp_u_MAC_grad(self.mac_grid_grad_phi.data[0],self.mac_grid_grad_phi.data[1],self.pls_particle.x[num],self.dx)
        
                    self.pls_particle.grad_phi0[num] = grad_phi.normalized()
                    self.pls_particle.grad_phi[num] = grad_phi.normalized()
                    self.pls_particle.hessian_phi0[num] = hessian_phi
                    self.pls_particle.hessian_phi[num] = hessian_phi
                    
                    self.pls_particle.trad_n[num] = self.pls_particle.grad_phi0[num]
                    self.pls_particle.our_n[num] = self.pls_particle.grad_phi0[num]
                    self.pls_particle.radius[num] = 0.1 * self.dx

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
                    u_x0: ti.template(), u_y0: ti.template(), hu_x0: ti.template(), hu_y0: ti.template(), dt: float, advect_psi: int):
        for i in psi:
            if i < self.pls_particle.cur_num[None]:
            # if particles_active[i] == 1:
                # first
                u1, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi[i], self.dx)
                hessian_u_at_psi = self.grid_intp.interp_dT_MAC(hu_x0, hu_y0, psi[i], self.dx)
                dTdt1 = T[i] @ grad_u_at_psi
                # prepare second
                A=mul_t_imk_m_mj(grad.gt[i],grad_u_at_psi)
                B=mul_tm(grad.gt[i],grad_u_at_psi)
                C=mul_mt(T[i],hessian_u_at_psi)
                dgTdt1=add_tt(C,add_tt(A,B))

                gT1 = add_tt(grad.gt[i], mul_ts(dgTdt1, -0.5*dt))
                psi1 = psi[i] + 0.5 * dt * u1  # advance 0.5 steps
                T1=T[i] - 0.5 * dt * dTdt1

                # second
                u2, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi1, self.dx)
                hessian_u_at_psi = self.grid_intp.interp_dT_MAC(hu_x0, hu_y0, psi1, self.dx)
                dTdt2 = T1 @ grad_u_at_psi
                # prepare third
                A=mul_t_imk_m_mj(gT1,grad_u_at_psi)
                B=mul_tm(gT1,grad_u_at_psi)
                C=mul_mt(T1,hessian_u_at_psi)
                dgTdt2=add_tt(C,add_tt(A,B))

                gT2 = add_tt(grad.gt[i], mul_ts(dgTdt2, -0.5*dt))
                psi_x2 = psi[i] + 0.5 * dt * u2  # advance 0.5 again
                T2=T[i] - 0.5 * dt * dTdt2
                
                # third
                u3, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi_x2, self.dx)
                hessian_u_at_psi = self.grid_intp.interp_dT_MAC(hu_x0, hu_y0, psi_x2, self.dx)
                dTdt3 = T2 @ grad_u_at_psi
                
                # prepare fourth
                A=mul_t_imk_m_mj(gT2,grad_u_at_psi)
                B=mul_tm(gT2,grad_u_at_psi)
                C=mul_mt(T2,hessian_u_at_psi)
                dgTdt3=add_tt(C,add_tt(A,B))
                gT3 = add_tt(grad.gt[i], mul_ts(dgTdt3, -1.0*dt))
                psi_x3 = psi[i] + 1.0 * dt * u3
                T3 = T[i] - 1.0 * dt * dTdt3  # advance 1.0

                # fourth
                u4, grad_u_at_psi, hessian_u_at_psi = self.grid_intp.interp_u_MAC_grad_hessian(u_x0, u_y0, psi_x3, self.dx)
                hessian_u_at_psi = self.grid_intp.interp_dT_MAC(hu_x0, hu_y0, psi_x3, self.dx)
                dTdt4 = T3 @ grad_u_at_psi

                A=mul_t_imk_m_mj(gT3,grad_u_at_psi)
                B=mul_tm(gT3,grad_u_at_psi)
                C=mul_mt(T3,hessian_u_at_psi)
                dgTdt4=add_tt(C,add_tt(A,B))
                
                # final advance
                if advect_psi:
                    psi[i] = psi[i] + dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
                T[i] = T[i] - dt * 1. / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

                dgTdt = add_tt(dgTdt1,mul_ts(dgTdt2, 2))
                dgTdt = add_tt(dgTdt,mul_ts(dgTdt3, 2))
                dgTdt = add_tt(dgTdt,dgTdt4)
                dgTdt = mul_ts(dgTdt, - dt * 1. / 6)
                grad.gt[i] = add_tt(grad.gt[i], dgTdt)
    
    @ti.kernel
    def update_particles_dphi_hphi(self, dphi: ti.template(), dphi0: ti.template(), hphi:ti.template(), hphi0:ti.template(), 
                            T: ti.template(), grad: ti.template()):
        for i in dphi:
            dphi[i] = T[i].transpose() @ dphi0[i]
            hphi[i] = T[i].transpose() @ hphi0[i] @ T[i] + mul_tv(transpose_t(grad.gt[i]),dphi0[i]) 
            # TODO: without the hphi, the particle laplacian is correct TAT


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
    def advect_level_set(self, dt:ti.f32):
        for I in ti.grouped(self.level_set.phi):
            self.advect_midpoint(I, self.level_set.phi_temp, self.level_set.phi, self.level_set.grad_phi, self.level_set.grad_grad_phi, 0.5, dt)
    
    @ti.kernel
    def advect_velocity(self, dt:ti.f32):
        for k in ti.static(range(self.dim)):
            offset = 0.5 * (1 - ti.Vector.unit(self.dim, k))
            for I in ti.grouped(self.mac_grid_u.data[k]):
                self.advect_midpoint(I, self.mac_grid_u_backup.data[k], self.mac_grid_u.data[k], self.level_set.grad_phi, self.level_set.grad_grad_phi, offset, dt)

    @ti.kernel
    def compute_hessian_velocity(self):
        for d in ti.static(range(self.dim)):
            for I in ti.grouped(self.mac_grid_hessian_u.data[d]):
                D2 = ti.Matrix.zero(self.real, self.dim, self.dim)
                
                for k1 in ti.static(range(self.dim)):
                    for k2 in ti.static(range(self.dim)):
                        unit1 = ti.Vector.unit(self.dim, k1)
                        unit2 = ti.Vector.unit(self.dim, k2)
                        v00 = level_set_utils.sample(self.mac_grid_u.data[d], I - unit1 * 0.5 - unit2 * 0.5)
                        v10 = level_set_utils.sample(self.mac_grid_u.data[d], I + unit1 * 0.5 - unit2 * 0.5)
                        v01 = level_set_utils.sample(self.mac_grid_u.data[d], I - unit1 * 0.5 + unit2 * 0.5)
                        v11 = level_set_utils.sample(self.mac_grid_u.data[d], I + unit1 * 0.5 + unit2 * 0.5)

                        D2[k1, k2] = (v11 + v00 - v10 - v01) / (self.dx ** 2)
                self.mac_grid_hessian_u.data[d][I]=D2
##################
# Particle <-> Grid
##################

    @ti.kernel
    def P2G_phi(self, p_phi: ti.template(), p_grad_phi: ti.template(), p_hessian_phi: ti.template(), p_x: ti.template(), g_phi: ti.template(), phi_valid: ti.template(), 
                        p2g_weight: ti.template()):
        g_phi.fill(0.0)
        # imp_x.fill(0.0)
        # imp_y.fill(0.0)
        p2g_weight.fill(0.0)
        phi_valid.fill(0)


        for i in p_phi:
            if i < self.pls_particle.cur_num[None]:
                # horizontal impulse
                pos = p_x[i] / self.dx
                # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0)) + ti.Vector.unit(dim, 0)
                base_center_id = int(pos)
                for offset in ti.static(ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))):
                    center_id = base_center_id + offset
                    if 0 <= center_id[0] < self.res[0] and 0 <= center_id[1] < self.res[1]:
                        weight = self.grid_intp.shape_N((pos[0] - center_id[0] - 0.5)) * self.grid_intp.shape_N((pos[1] - center_id[1] - 0.5))
                        dpos = ti.Vector([center_id[0] + 0.5 - pos[0] , center_id[1] + 0.5 - pos[1]]) * self.dx
                        if not dpos.norm() > param.search_kernel * self.dx:
                            p2g_weight[center_id] += weight
                            delta2 = p_hessian_phi[i] @ dpos
                            delta = (ti.math.normalize(p_grad_phi[i] + delta2)).dot(dpos)
                            g_phi[center_id] += (p_phi[i] + delta) * weight


        for I in ti.grouped(p2g_weight):
            if p2g_weight[I] > 0:
                scale = 1. / p2g_weight[I]
                g_phi[I] *= scale
                phi_valid[I] = 1

    @ti.kernel
    def G2G_phi(self, g_phi_dst: ti.template(), g_phi_src: ti.template(), phi_valid: ti.template()):
        for I in ti.grouped(phi_valid):
            if phi_valid[I] <= 0:
                g_phi_dst[I] = g_phi_src[I]

    @ti.kernel
    def P2G_mac_phi(self, p_phi: ti.template(), p_grad_phi: ti.template(), p_hessian_phi: ti.template(), p_x: ti.template(), 
                        g_phi_x: ti.template(), g_phi_y: ti.template(), 
                        g_dphi_x: ti.template(), g_dphi_y: ti.template(), 
                        p2g_weight_x: ti.template(), p2g_weight_y: ti.template()):
        g_phi_x.fill(0.0)
        g_phi_y.fill(0.0)
        g_dphi_x.fill(0.0)
        g_dphi_y.fill(0.0)
        
        p2g_weight_x.fill(0.0)
        p2g_weight_y.fill(0.0)

        for i in p_phi:
            if i < self.pls_particle.cur_num[None]:
                # horizontal impulse
                pos = p_x[i] / self.dx
                # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0)) + ti.Vector.unit(dim, 0)
                base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1))
                for offset in ti.static(ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] <= self.res[0] and 0 <= face_id[1] < self.res[1]:
                        weight = self.grid_intp.shape_N(pos[0] - face_id[0]) * self.grid_intp.shape_N(pos[1] - face_id[1] - 0.5)
                        dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
                        p2g_weight_x[face_id] += weight
                        delta2 = p_hessian_phi[i] @ dpos
                        delta = (ti.math.normalize(p_grad_phi[i] + delta2)).dot(dpos)
                        
                        g_phi_x[face_id] += (p_phi[i] + delta) * weight
                        g_dphi_x[face_id] += (p_grad_phi[i] + delta2) * weight
                        
                base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0))
                for offset in ti.static(ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] < self.res[0] and 0 <= face_id[1] <= self.res[1]:
                        weight = self.grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * self.grid_intp.shape_N(pos[1] - face_id[1])
                        dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
                        p2g_weight_y[face_id] += weight
                        delta2 = p_hessian_phi[i] @ dpos
                        delta = (ti.math.normalize(p_grad_phi[i] + delta2)).dot(dpos)
                        
                        g_phi_y[face_id] += (p_phi[i] + delta) * weight
                        g_dphi_y[face_id] += (p_grad_phi[i] + delta2) * weight

        for I in ti.grouped(p2g_weight_x):
            if p2g_weight_x[I] > 0:
                scale = 1. / p2g_weight_x[I]
                g_phi_x[I] *= scale
                g_dphi_x[I] *= scale
        
        for I in ti.grouped(p2g_weight_y):
            if p2g_weight_y[I] > 0:
                scale = 1. / p2g_weight_y[I]
                g_phi_y[I] *= scale
                g_dphi_y[I] *= scale
                

##################
# Cell type, boundary
##################

    @ti.func
    def is_valid(self, I):
        return all(I >= 0) and all(I < self.res)

    @ti.func
    def is_fluid(self, I):
        return self.is_valid(I) and self.cell_type[I] == level_set_utils.FLUID

    @ti.func
    def is_solid(self, I):
        return not self.is_valid(I) or self.cell_type[I] == level_set_utils.SOLID

    @ti.func
    def is_air(self, I):
        return self.is_valid(I) and self.cell_type[I] == level_set_utils.AIR

    @ti.kernel
    def mark_valid(self, k : ti.template()):
        for I in ti.grouped(self.mac_grid_u.data[k]):
            # NOTE that the the air-liquid interface is valid
            I_1 = I - ti.Vector.unit(self.dim, k)
            if self.is_fluid(I_1) or self.is_fluid(I):
                self.valid[k][I] = 1              
            else:
                self.valid[k][I] = 0


    @ti.kernel
    def apply_markers(self):
        for I in ti.grouped(self.cell_type):
            if self.cell_type[I] != level_set_utils.SOLID:
                self.cell_type[I] = level_set_utils.AIR

        for I in ti.grouped(self.cell_type):
            if self.cell_type[I] != level_set_utils.SOLID and self.level_set.phi[I] <= 0:
                self.cell_type[I] = level_set_utils.FLUID

##################
# Boundary, extrapolation
##################

    def clean_cell(self):
        self.cell_type.fill(level_set_utils.AIR)

    @ti.kernel
    def init_boundary_cell(self):
        for I in ti.grouped(self.cell_type):
            if any(I == 0) or any(I + 1 == self.res):
                self.cell_type[I] = level_set_utils.SOLID

    @ti.kernel
    def enforce_boundary(self):
        for I in ti.grouped(self.cell_type):
            if self.cell_type[I] == level_set_utils.SOLID:
                for k in ti.static(range(self.dim)):
                    self.mac_grid_u.data[k][I]=0
                    self.mac_grid_u.data[k][I + ti.Vector.unit(self.dim, k)]=0

    @ti.kernel
    def diffuse_quantity(self, dst : ti.template(), src : ti.template(), valid_dst : ti.template(), valid : ti.template()):
        for I in ti.grouped(dst):
            if valid[I] == 0:
                tot = ti.cast(0, self.real)
                cnt = 0
                for offset in ti.static(ti.grouped(ti.ndrange(*((-1, 2), ) * self.dim))):
                    if valid[I + offset] == 1:
                        tot += src[I + offset]
                        cnt += 1
                if cnt > 0:
                    dst[I] = tot / ti.cast(cnt, self.real)
                    valid_dst[I] = 1

    def extrap_velocity(self):
        for k in range(self.dim):
            self.mark_valid(k)
            for i in range(10):
                self.mac_grid_u_backup.data[k].copy_from(self.mac_grid_u.data[k])
                self.valid_temp[k].copy_from(self.valid[k])
                self.diffuse_quantity(self.mac_grid_u.data[k], self.mac_grid_u_backup.data[k], self.valid[k], self.valid_temp[k])

##################
# Pressure
##################

    def solve_pressure(self, dt, strategy):
        strategy.scale_A = dt / (self.rho * self.dx * self.dx)
        strategy.scale_b = 1 / self.dx

        start1 = time.perf_counter()
        self.solver.reinitialize(self.cell_type, strategy)
        end1 = time.perf_counter()

        start2 = time.perf_counter()
        self.solver.solve(self.iterations, self.verbose)
        end2 = time.perf_counter()

        print(f'\033[33minit cost {end1 - start1}s, solve cost {end2 - start2}s\033[0m')
        self.pressure.copy_from(self.solver.x)

    @ti.kernel
    def apply_pressure(self, dt : ti.f32):
        scale = dt / (self.rho * self.dx)

        for k in ti.static(range(self.dim)):
            for I in ti.grouped(self.cell_type):
                I_1 = I - ti.Vector.unit(self.dim, k)
                if self.is_fluid(I_1) or self.is_fluid(I):
                    if self.is_solid(I_1) or self.is_solid(I): self.mac_grid_u.data[k][I] = 0
                    # FLuid-Air
                    elif self.is_air(I): 
                        if ti.static(self.ghost_fluid_method):
                            c = (self.level_set.phi[I_1] - self.level_set.phi[I]) / self.level_set.phi[I_1]
                            self.mac_grid_u.data[k][I] -= scale * (self.p0 - self.pressure[I_1]) * min(c, 1e3) # # limit the coefficient
                        else: self.mac_grid_u.data[k][I] -= scale * (self.p0 - self.pressure[I_1])
                    # Air-Fluid
                    elif self.is_air(I_1):
                        if ti.static(self.ghost_fluid_method):
                            c = (self.level_set.phi[I] - self.level_set.phi[I_1]) / self.level_set.phi[I]
                            self.mac_grid_u.data[k][I] -= scale * (self.pressure[I] - self.p0) * min(c, 1e3)
                        else: self.mac_grid_u.data[k][I] -= scale * (self.pressure[I] - self.p0)
                    # Fluid-Fluid
                    else: self.mac_grid_u.data[k][I] -= scale * (self.pressure[I] - self.pressure[I_1])


##################
##################

    def reinit_map(self):
        self.pls_particle.T_bc.fill(ti.Matrix.diag(dim,1))
        self.pls_particle.T_ab.fill(ti.Matrix.diag(dim,1))
        self.pls_particle.T_ac.fill(ti.Matrix.diag(dim,1))


    def advance_velocity(self,dt):
        
        # evolve grad m
        # RK4 for T_bc and x
        self.compute_hessian_velocity()
        self.RK4_T_grad_forward(self.pls_particle.x, self.pls_particle.T_bc, self.pls_particle.grad, self.mac_grid_u.data[0], self.mac_grid_u.data[1], self.mac_grid_hessian_u.data[0], self.mac_grid_hessian_u.data[1], dt, 1)
        self.update_particles_dphi_hphi(self.pls_particle.grad_phi, self.pls_particle.grad_phi0, self.pls_particle.hessian_phi, self.pls_particle.hessian_phi0, self.pls_particle.T_bc, self.pls_particle.grad)
        self.update_particles_n(self.pls_particle.x,self.pls_particle.trad_n,self.pls_particle.our_n,self.mac_grid_u.data[0], self.mac_grid_u.data[1],dt)
        self.update_particles_hessian_n(self.pls_particle.grad_phi,self.pls_particle.hessian_phi,self.pls_particle.hessian_n,self.pls_particle.our_n)

        # advect level set
        self.advect_level_set(dt)
        self.level_set.phi.copy_from(self.level_set.phi_temp)

        # advect velocity
        self.advect_velocity(dt)
        self.mac_grid_u.data[0].copy_from(self.mac_grid_u_backup.data[0])
        self.mac_grid_u.data[1].copy_from(self.mac_grid_u_backup.data[1])

        if param.use_level_set_only:
            self.level_set.redistance()
        elif param.use_particle_level_set:
            # self.level_set.build_from_particles(self.pls_particle.x, self.pls_particle.phi, self.pls_particle.radius, self.pls_particle.cur_num)
            
            # Only partial feature of PFM-Levelset
            # P2G for narrowband cells, onto phi_temp
            self.P2G_phi(self.pls_particle.phi, self.pls_particle.grad_phi, self.pls_particle.hessian_phi, self.pls_particle.x, self.level_set.phi_temp, self.phi_valid, self.p2g_weight)
            # G2G for far-space cells, onto phi_temp
            self.G2G_phi(self.level_set.phi_temp, self.level_set.phi, self.phi_valid)
            # phi_temp to phi
            self.level_set.phi.copy_from(self.level_set.phi_temp)
            self.level_set.redistance()

            # self.P2G_mac_phi(self.pls_particle.phi, self.pls_particle.grad_phi, self.pls_particle.hessian_phi, self.pls_particle.x, 
            #     self.mac_grid_phi.data[0], self.mac_grid_phi.data[1],
            #     self.mac_grid_dphi.data[0], self.mac_grid_dphi.data[1],
            #     self.mac_p2g_weight.data[0], self.mac_p2g_weight.data[1])

        self.apply_markers()

        if param.use_grid_surface_tension:
            self.enforce_boundary()
            # dynamics
            # if self.dim == 3:
            #     self.add_gravity(dt)
            self.enforce_boundary()
            self.extrap_velocity()
            self.enforce_boundary()
            self.solve_pressure(dt, self.strategy)
            
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()

            self.surface_tension.solve_surface_tension(dt)
            self.extrap_velocity()
            self.enforce_boundary()
            # print('3v0[]',self.mac_grid_u.data[0][63,63],'v1[]',self.mac_grid_u.data[1][63,63])
            # Apply another projection step to enforce the divergence-free condition for the final state
            self.solve_pressure(dt, self.volume_control_stragtegy) # with a volume correction term
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()
        elif param.use_particle_surface_tension:
            self.enforce_boundary()
            self.extrap_velocity()
            self.enforce_boundary()
            self.solve_pressure(dt, self.strategy)
            
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()

            self.compute_hessian_velocity()
            self.particle_surface_tension.solve_surface_tension(dt)
            self.extrap_velocity()
            self.enforce_boundary()
            # print('3v0[]',self.mac_grid_u.data[0][63,63],'v1[]',self.mac_grid_u.data[1][63,63])
            # Apply another projection step to enforce the divergence-free condition for the final state
            self.solve_pressure(dt, self.volume_control_stragtegy) # with a volume correction term
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()
        elif param.use_area_surface_tension:
            self.enforce_boundary()
            # dynamics
            # if self.dim == 3:
            #     self.add_gravity(dt)
            self.enforce_boundary()
            self.extrap_velocity()
            self.enforce_boundary()
            self.solve_pressure(dt, self.strategy)
            
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()

            self.area_surface_tension.solve_surface_tension(dt)
            self.extrap_velocity()
            self.enforce_boundary()
            # print('3v0[]',self.mac_grid_u.data[0][63,63],'v1[]',self.mac_grid_u.data[1][63,63])
            # Apply another projection step to enforce the divergence-free condition for the final state
            self.solve_pressure(dt, self.volume_control_stragtegy) # with a volume correction term
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()
        elif param.use_explicit_surface_tension:
            self.enforce_boundary()
            # dynamics
            # if self.dim == 3:
            #     self.add_gravity(dt)
            self.enforce_boundary()
            self.extrap_velocity()
            self.enforce_boundary()
            self.solve_pressure(dt, self.strategy)
            
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()

            self.explicit_surface_tension.solve_surface_tension(dt)
            self.extrap_velocity()
            self.enforce_boundary()
            # print('3v0[]',self.mac_grid_u.data[0][63,63],'v1[]',self.mac_grid_u.data[1][63,63])
            # Apply another projection step to enforce the divergence-free condition for the final state
            self.solve_pressure(dt, self.volume_control_stragtegy) # with a volume correction term
            prs = np.max(self.pressure.to_numpy())
            print(f'\033[36mMax pressure: {prs}\033[0m')
            self.apply_pressure(dt)
            self.extrap_velocity()
            self.enforce_boundary()
        # self.test_d2u2(self.test_grid_dethu,self.test_grid_trhu)

    def reinit_particle(self):
        # TODO:
        pass
    
    # a debug function
    def copy_sym_field(self,mac_u,mac_u_backup):
        @ti.kernel
        def _copy_sym_field():
            for k in ti.static(range(self.dim)):
                offset = 0.5 * (1 - ti.Vector.unit(self.dim, k))
                for I in ti.grouped(mac_u.data[k]):
                    mac_u_backup.data[k][I]=mac_u.data[k][I]
                
                for I in ti.grouped(mac_u.data[k]):
                    src_I=I
                    sign=1
                    if I[k]>=(self.res[k]+1)/2:
                        src_I[k]=(self.res[k]+1-1)-I[k]
                        sign=-1
                    if I[1-k]>=(self.res[1-k])/2:
                        src_I[1-k]=(self.res[k]-1)-I[1-k]

                    mac_u_backup.data[k][I]=mac_u.data[k][src_I]*sign
            
            for k in ti.static(range(self.dim)):
                for I in ti.grouped(mac_u.data[k]):
                    mac_u.data[k][I]=mac_u_backup.data[k][I]
        
        _copy_sym_field()
    
    # @ti.kernel
    # def test_d2u2(self,test_grid_dethu: ti.template(),test_grid_trhu: ti.template()):
        
    #     for I in ti.grouped(test_grid_dethu):
    #         n=ti.Vector.zero(self.real, self.dim)
    #         for d in ti.static(range(self.dim)):
    #             unit = ti.Vector.unit(self.dim, d)
    #             n[d] = \
    #                     (level_set_utils.sample(self.level_set.phi, I + unit * 0.5) - \
    #                     level_set_utils.sample(self.level_set.phi, I - unit * 0.5)) / self.dx
    #         norm = n.norm()
    #         if norm > 0: 
    #             n /= norm # conditional normalize for numerical safety

    #         for d in ti.static(range(self.dim)):
    #             offset = 0.5 * (1 - ti.Vector.unit(self.dim, d))
    #             D2 = ti.Matrix.zero(self.real, self.dim, self.dim)

    #             for k1 in ti.static(range(self.dim)):
    #                 for k2 in ti.static(range(self.dim)):
    #                     unit1 = ti.Vector.unit(self.dim, k1)
    #                     unit2 = ti.Vector.unit(self.dim, k2)
    #                     v00 = level_set_utils.sample(self.mac_grid_u.data[d], I + 0.5 - offset - unit1 * 1.0 - unit2 * 1.0)
    #                     v10 = level_set_utils.sample(self.mac_grid_u.data[d], I + 0.5 - offset + unit1 * 1.0 - unit2 * 1.0)
    #                     v01 = level_set_utils.sample(self.mac_grid_u.data[d], I + 0.5 - offset - unit1 * 1.0 + unit2 * 1.0)
    #                     v11 = level_set_utils.sample(self.mac_grid_u.data[d], I + 0.5 - offset + unit1 * 1.0 + unit2 * 1.0)

    #                     D2[k1, k2] = (v11 + v00 - v10 - v01) / (4*self.dx ** 2)

    #             test_grid_dethu[I][d]=D2.determinant()
    #             test_grid_trhu[I][d]=n.dot(D2@n)
    #         # print(test_grid_dethu[I],test_grid_trhu[I])
